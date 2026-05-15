"""
IQA Trainer（简化 Jaffe 模型）：令 βD = βB = β，简化为两参数预测。

简化后 Jaffe 方程：
    I = J * exp(-β * d) + B∞ * (1 - exp(-β * d))
    等价标准去雾模型：I = B∞ + (J - B∞) * exp(-β * d)

反解：
    T  = exp(-β * d)
    Bc = B∞ * (1 - exp(-β * d))
    J  = (I - Bc) / T

架构：
  1. VAE encoder 冻结：水下图像 → 4ch latent
  2. DepthTokenizer：深度图 → 16 个 cross-attention token（4×4 空间网格）
  3. UNet2（全量微调）单步推理：输出 8ch latent（β/B∞ 各占 4ch）
  4. VAE decoder（微调，共享主干）解码 2 次 → 2 张像素空间特征图
  5. JaffeParamHeads（2 个独立轻量头）专门化各自参数并施加物理激活
  6. IQAHead：β/B∞ 各做 pool_stats(144维) + cross-attn 融合，
             拼接 depth_feat(64) + sem_feat(64) → 480维 → 质量分数

通道数：
  inputs=["u"], output=["beta","Binf"]
  in_ch  = 4 × (1 + 2) = 12
  out_ch = 4 × 2       = 8

学习率分层（大 → 小）：
  DepthTokenizer / depth_proj / depth_attn_q / JaffeParamHeads / IQAHead / SemanticQualityBranch : lr
  UNet2                                                                                          : lr × 0.1
  VAE decoder                                                                                    : lr × vae_decoder_lr_ratio（默认 0.1）
"""

import logging
import os
import shutil
from typing import List

import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from slurpp.slurpp_pipeline import SlurppPipeline
from slurpp.diffusers_utils import _replace_unet_conv_in, _replace_unet_conv_out
from src.util.logging_util import tb_logger
from utils import get_PLCC, get_SROCC, get_KROCC, get_RMSE, get_MSE, save_pred_label, regression


# ---------------------------------------------------------------------------
# 模块：DepthTokenizer
# ---------------------------------------------------------------------------

class DepthTokenizer(nn.Module):
    """将逐图归一化的逆深度图编码为 UNet cross-attention 所需的 token 序列。

    结构：
      Conv backbone → 2D 网格池化(√num_tokens × √num_tokens)
      → Linear proj + LayerNorm → 可学习位置嵌入
      → Transformer block（Pre-Norm MHSA + Pre-Norm FFN）

    输入:  [B, 1, H, W]  归一化逆深度 [0, 1]
    输出:  [B, num_tokens, token_dim]
    """

    def __init__(
        self,
        num_tokens: int = 16,
        token_dim: int = 1024,
        num_heads: int = 4,
    ):
        super().__init__()
        assert int(num_tokens ** 0.5) ** 2 == num_tokens, \
            "num_tokens 需为完全平方数（4/9/16/25...）"
        self.num_tokens = num_tokens
        H_t = int(num_tokens ** 0.5)   # 空间网格边长，4×4=16

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((H_t, H_t)),   # 2D 网格池化，保留空间结构
        )
        self.proj = nn.Linear(64, token_dim)
        self.norm = nn.LayerNorm(token_dim)

        # 可学习 2D 位置嵌入（零初始化 + trunc_normal）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, token_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer block（Pre-Norm 风格）
        # MHSA：head_dim = token_dim / num_heads = 1024/4 = 256
        self.attn_norm = nn.LayerNorm(token_dim)
        self.self_attn = nn.MultiheadAttention(
            token_dim, num_heads, batch_first=True
        )
        # FFN：token_dim → token_dim//4 → token_dim（轻量压缩）
        self.ffn_norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim // 4),
            nn.GELU(),
            nn.Linear(token_dim // 4, token_dim),
        )

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        feat = self.conv(depth)                          # [B, 64, H_t, H_t]
        feat = feat.flatten(2).permute(0, 2, 1)         # [B, num_tokens, 64]
        tokens = self.norm(self.proj(feat))              # [B, num_tokens, 1024]
        tokens = tokens + self.pos_embed                 # 加 2D 位置嵌入

        # Pre-Norm MHSA + 残差
        normed = self.attn_norm(tokens)
        attn_out, _ = self.self_attn(normed, normed, normed)
        tokens = tokens + attn_out

        # Pre-Norm FFN + 残差
        tokens = tokens + self.ffn(self.ffn_norm(tokens))

        return tokens   # [B, num_tokens, 1024]


# ---------------------------------------------------------------------------
# 辅助模块：ChannelAttn / BinfCBAM（供 JaffeParamHeads 使用）
# ---------------------------------------------------------------------------

class ChannelAttn(nn.Module):
    """SE-style 通道注意力。

    物理动机（β head）：RGB 三通道在水中衰减速率不同（红 > 绿 > 蓝），
    通道注意力使网络自适应学习各特征通道对 β 估计的相对贡献。
    r=2（bottleneck 32→16→32），捕捉 RGB 衰减差异。
    """

    def __init__(self, C: int, r: int = 2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(C, C // r), nn.ReLU(),
            nn.Linear(C // r, C), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B, C, H, W]
        w = x.mean([2, 3])                                # 全局平均池化 → [B, C]
        return x * self.fc(w).unsqueeze(-1).unsqueeze(-1) # 通道缩放


class BetaCBAM(nn.Module):
    """β 专用 CBAM：SE 通道注意力 + 深度引导空间注意力。

    物理动机（β head）：
      · 通道注意力：RGB 三通道在水中衰减速率不同（红 > 绿 > 蓝），
        通道注意力使网络自适应学习各特征通道对 β 估计的相对贡献。
      · 空间注意力：β 的空间分布与深度强相关（T = exp(-β×(1-depth_r))），
        深度边缘在 β 中是物理上合理的，因此使用深度引导空间注意力。
    """

    def __init__(self, channels: int = 32):
        super().__init__()
        # 通道注意力：SE 风格（与原 ChannelAttn 等效）
        self.ch_pool = nn.AdaptiveAvgPool2d(1)
        self.ch_fc   = nn.Sequential(
            nn.Linear(channels, channels // 2), nn.ReLU(),
            nn.Linear(channels // 2, channels), nn.Sigmoid(),
        )
        # 空间注意力（深度引导，7×7）：avg + max + depth（有深度）/ avg + max（无深度）
        self.sp_conv3 = nn.Conv2d(3, 1, 7, padding=3, bias=False)  # 有深度
        self.sp_conv2 = nn.Conv2d(2, 1, 7, padding=3, bias=False)  # 无深度

    def forward(self, x: torch.Tensor, depth: torch.Tensor = None) -> torch.Tensor:
        # 1. 通道注意力
        w = self.ch_fc(self.ch_pool(x).flatten(1))
        x = x * w.unsqueeze(-1).unsqueeze(-1)
        # 2. 空间注意力
        avg = x.mean(1, keepdim=True)
        mx  = x.max(1, keepdim=True)[0]
        if depth is not None:
            if depth.shape[-2:] != x.shape[-2:]:
                depth = F.interpolate(depth, size=x.shape[-2:], mode='bilinear', align_corners=False)
            depth = depth.to(dtype=x.dtype)
            m = torch.sigmoid(self.sp_conv3(torch.cat([avg, mx, depth], dim=1)))
        else:
            m = torch.sigmoid(self.sp_conv2(torch.cat([avg, mx], dim=1)))
        return x * m


class BinfCBAM(nn.Module):
    """B∞ 专用：仅通道注意力，无空间注意力。

    物理动机（B∞ head）：
      · 通道注意力：调节 RGB 比例（蓝绿水 vs 黄绿水）
      · 移除空间注意力：B∞ 是场景级背景光，应空间均匀（每通道为常数）
        配合 L_tv_Binf 损失，强制 B∞ 空间平滑
    """

    def __init__(self, channels: int = 32):
        super().__init__()
        # 通道注意力：全局平均池化 → FC bottleneck → Sigmoid → 通道缩放
        self.ch_pool = nn.AdaptiveAvgPool2d(1)
        self.ch_fc   = nn.Sequential(
            nn.Linear(channels, channels // 4), nn.ReLU(),
            nn.Linear(channels // 4, channels), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 仅通道注意力（空间注意力已移除）
        w = self.ch_fc(self.ch_pool(x).flatten(1))
        return x * w.unsqueeze(-1).unsqueeze(-1)


# ---------------------------------------------------------------------------
# 模块：JaffeParamHeads（简化版：2 个物理分化的独立头）
# ---------------------------------------------------------------------------

class JaffeParamHeads(nn.Module):
    """2 个物理分化的轻量预测头，实现简化 Jaffe 模型（βD = βB = β）。

    共享主干 = vae.decoder（由 IQATrainer 管理，调用 2 次）
    独立头   = β 和 B∞ 各一个轻量 conv 网络，通过不同注意力机制体现物理差异：
      · β head：BetaCBAM（SE 通道注意力 + 深度引导空间注意力）
        β 与深度负相关，T=exp(-β*(1-d)) 物理约束自稳，深度引导空间注意力合理
      · B∞ head：BinfCBAM（SE 通道注意力 + 纯统计空间注意力，无深度引导）

    v6 修改（条纹修复）：
      · GroupNorm(3,3)→(1,3)：跨通道归一化（≈LayerNorm），抑制 InstanceNorm 放大条纹
      · 每个头新增 2 层残差 conv（感受野 5→9），纠正高频条纹伪影

    输入:  feat_beta / feat_Binf  各 [B, 3, H, W]，2 次 VAE decode 的原始输出
           depth（可选）          [B, 1, H, W]，逆深度图，用于引导 β 空间注意力 + T 计算
    输出:  beta_map [B, 3, H, W]  衰减系数图，值域 (0, 5)，5×sigmoid 激活
           T_map    [B, 3, H, W]  传输率图，T = exp(-β*(1-d))，值域 (0.007, 1.0)
           Binf_map [B, 3, H, W]  背景光图，值域 (0.05, 0.95)
    """

    def __init__(self):
        super().__init__()

        # 输入归一化：num_groups=1 = 跨 3 通道+空间一起归一化（≈LayerNorm），
        # 列间微小差异被总体统计稀释，抑制 InstanceNorm 放大的垂直条纹伪影
        self.norm_beta = nn.GroupNorm(1, 3)
        self.norm_Binf = nn.GroupNorm(1, 3)

        # β head：Conv(3→32,3×3) + 2×残差块(感受野5→9) + BetaCBAM(32) + Conv(32→3,3×3)
        # β 与深度负相关（近景衰减弱，远景衰减强），深度引导空间注意力物理合理
        self.conv1_beta    = nn.Conv2d(3, 32, 3, padding=1)
        # 残差块：扩大感受野以纠正单像素频率的高频条纹
        self.conv_res1_beta = nn.Conv2d(32, 32, 3, padding=1)
        self.gn_res1_beta   = nn.GroupNorm(8, 32)
        self.conv_res2_beta = nn.Conv2d(32, 32, 3, padding=1)
        self.gn_res2_beta   = nn.GroupNorm(8, 32)
        self.beta_cbam     = BetaCBAM(32)
        self.conv2_beta    = nn.Conv2d(32, 3, 3, padding=1)
        # 水下物理先验：红光衰减最快（β_R≈1.2），蓝光最慢（β_B≈0.36）
        # 远景 T = exp(-β)：T_R≈0.30, T_G≈0.50, T_B≈0.70
        # bias 与 β 的关系：β = 5×sigmoid(bias)
        nn.init.constant_(self.conv2_beta.bias[0], -1.15)  # R: 5×sigmoid(-1.15)≈1.20
        nn.init.constant_(self.conv2_beta.bias[1], -1.81)  # G: 5×sigmoid(-1.81)≈0.70
        nn.init.constant_(self.conv2_beta.bias[2], -2.55)  # B: 5×sigmoid(-2.55)≈0.36

        # B∞ head：Conv(3→32,3×3) + 2×残差块(感受野5→9) + BinfCBAM + Conv(32→3,3×3)
        self.conv1_Binf    = nn.Conv2d(3, 32, 3, padding=1)
        self.conv_res1_Binf = nn.Conv2d(32, 32, 3, padding=1)
        self.gn_res1_Binf   = nn.GroupNorm(8, 32)
        self.conv_res2_Binf = nn.Conv2d(32, 32, 3, padding=1)
        self.gn_res2_Binf   = nn.GroupNorm(8, 32)
        self.binf_cbam     = BinfCBAM(32)
        self.conv2_Binf    = nn.Conv2d(32, 3, 3, padding=1)
        # 蓝偏初始化：sigmoid(bias) → R:0.38, G:0.50, B:0.62（水下蓝偏先验）
        nn.init.constant_(self.conv2_Binf.bias[0], -0.5)  # R: 0.38
        nn.init.constant_(self.conv2_Binf.bias[1],  0.0)  # G: 0.50
        nn.init.constant_(self.conv2_Binf.bias[2],  0.5)  # B: 0.62

    def forward(
        self,
        feat_beta: torch.Tensor,        # [B, 3, H, W]（β 通道特征）
        feat_Binf: torch.Tensor,        # [B, 3, H, W]
        depth: torch.Tensor = None,     # [B, 1, H, W]，可选（逆深度）
    ):
        # β head：输入归一化 → conv+SiLU → 2×残差块 → 深度引导 CBAM → conv → 5×sigmoid
        # β ∈ (0, 5)，β_init≈0.595（bias=-2.0），物理公式 T=exp(-β*(1-d)) 保证自稳约束
        x = F.silu(self.conv1_beta(self.norm_beta(feat_beta)))
        x = x + F.silu(self.gn_res1_beta(self.conv_res1_beta(x)))   # 残差块1
        x = x + F.silu(self.gn_res2_beta(self.conv_res2_beta(x)))   # 残差块2
        x = self.beta_cbam(x, depth)
        beta_map = 5.0 * torch.sigmoid(self.conv2_beta(x))   # β ∈ (0, 5)

        # 由 β + depth 推导传输率 T = exp(-β*(1-depth_r))
        # clamp(1-d, 0.05, 1.0)：修复近景（depth_r≈1）处的梯度死区
        if depth is not None:
            d_aligned = F.interpolate(
                depth, size=beta_map.shape[-2:],
                mode='bilinear', align_corners=False,
            ).to(dtype=beta_map.dtype)
        else:
            # 无深度时 depth_r=0 → 全远景，T = exp(-β)
            d_aligned = torch.zeros_like(beta_map[:, :1])
        T_map = torch.exp(-beta_map * (1.0 - d_aligned).clamp(min=0.05))
        # 值域：near-field depth_r=1 → T=exp(-0.05β)≈0.97；far-field depth_r=0 → T=exp(-β)≈0.55

        # B∞ head：输入归一化 → conv+SiLU → 2×残差块 → 颜色感知 CBAM（无深度引导）→ conv → Sigmoid
        x = F.silu(self.conv1_Binf(self.norm_Binf(feat_Binf)))
        x = x + F.silu(self.gn_res1_Binf(self.conv_res1_Binf(x)))   # 残差块1
        x = x + F.silu(self.gn_res2_Binf(self.conv_res2_Binf(x)))   # 残差块2
        x = self.binf_cbam(x)
        Binf_map = 0.05 + 0.90 * torch.sigmoid(self.conv2_Binf(x))   # (0.05, 0.95)，防止后期饱和

        return beta_map, T_map, Binf_map


# ---------------------------------------------------------------------------
# 模块：SemanticQualityBranch
# ---------------------------------------------------------------------------

class SemanticQualityBranch(nn.Module):
    """TAMSA: Timestep-Aware Multi-Scale Aggregation

    三路 UNet up-path 特征 → 投影到 D=128 → 特征驱动的尺度注意力融合
    → dt_align 空间池化 → sem_feat [B, 64]

    路径 A（多尺度融合）：
        f_deep [B, ch_deep, H/32, W/32]  ← up_blocks[0]
        f_mid  [B, ch_mid,  H/16, W/16]  ← up_blocks[1]
        f_shal [B, ch_shal, H/8,  W/8]   ← up_blocks[2]
        三路 1×1 投影到 D=128 → 对齐到 f_mid 分辨率 (H/16)
        → 特征驱动尺度权重 → 加权融合 → dt_align 空间池化 → feat_A [B, 128]

    注：路径 B（param_latent）已移除，消除梯度冲突。
    输出：feat_A [B,128] → Linear(128→64) + GELU + Dropout(0.2)
    """

    def __init__(self, ch_deep: int = 1280, ch_mid: int = 1280,
                 ch_shal: int = 640, K: int = 8, out_dim: int = 64):
        super().__init__()
        D = 128   # 统一投影维度

        # 三路 1×1 投影
        self.proj_deep = nn.Sequential(nn.Conv2d(ch_deep, D, 1), nn.GroupNorm(8, D), nn.GELU())
        self.proj_mid  = nn.Sequential(nn.Conv2d(ch_mid,  D, 1), nn.GroupNorm(8, D), nn.GELU())
        self.proj_shal = nn.Sequential(nn.Conv2d(ch_shal, D, 1), nn.GroupNorm(8, D), nn.GELU())

        # 特征驱动的尺度门控（D=128，3路GAP拼接 → 3个尺度权重）
        self.scale_gate = nn.Sequential(
            nn.Linear(128 * 3, 64), nn.SiLU(), nn.Linear(64, 3)
        )

        # dt_align（保留，与 TAMSA 正交互补）
        self.dt_align = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))

        # 最终融合（仅路径A，D=128→out_dim，Dropout 0.1→0.2 防小数据集过拟合）
        self.fusion = nn.Sequential(
            nn.Linear(D, out_dim), nn.GELU(), nn.Dropout(0.2),
        )

    def forward(
        self,
        f_deep:       torch.Tensor,          # [B, ch_deep, H/32, W/32]
        f_mid:        torch.Tensor,          # [B, ch_mid,  H/16, W/16]
        f_shal:       torch.Tensor,          # [B, ch_shal, H/8,  W/8]
        param_latent: torch.Tensor,          # [B, 8, H', W']（保留签名兼容，不再使用）
        t_val,                               # int, float, 或 Tensor[B]
        T:            int,
        img_w:        torch.Tensor = None,   # [B, K] 虚拟锚点权重（保留签名兼容）
        depth:        torch.Tensor = None,   # [B, 1, H, W] 原始逆深度
    ) -> torch.Tensor:
        # 1. 投影到 D=128
        p_deep = self.proj_deep(f_deep)    # [B, 128, H/32, W/32]
        p_mid  = self.proj_mid(f_mid)      # [B, 128, H/16, W/16]
        p_shal = self.proj_shal(f_shal)    # [B, 128, H/8,  W/8]

        # 2. 统一到 f_mid 分辨率 (H/16)
        target_size = p_mid.shape[-2:]
        p_deep_r = F.interpolate(p_deep, target_size, mode='bilinear', align_corners=False)
        p_shal_r = F.interpolate(p_shal, target_size, mode='bilinear', align_corners=False)

        # 3. 特征驱动的尺度权重（GAP各路特征 → scale_gate → softmax）
        g_d = p_deep_r.mean([-2, -1])  # [B, 128]
        g_m = p_mid.mean([-2, -1])     # [B, 128]
        g_s = p_shal_r.mean([-2, -1])  # [B, 128]
        s_w = F.softmax(
            self.scale_gate(torch.cat([g_d, g_m, g_s], dim=1)), dim=-1
        )  # [B, 3]

        # 加权融合
        f_fused = (s_w[:, 0:1, None, None] * p_deep_r
                 + s_w[:, 1:2, None, None] * p_mid
                 + s_w[:, 2:3, None, None] * p_shal_r)              # [B, 128, S, S]

        # 4. dt_align 空间池化
        if depth is not None:
            d = F.interpolate(depth, f_fused.shape[-2:],
                              mode='bilinear', align_corners=False)
            d = d.to(dtype=f_fused.dtype)
            d_mean = depth.mean(dim=[1, 2, 3])                      # [B]
            d_std  = depth.std(dim=[1, 2, 3])                        # [B]
            dt_in  = torch.stack([d_mean, d_std], dim=1).to(dtype=f_fused.dtype)  # [B, 2]
            alpha = torch.sigmoid(self.dt_align(dt_in))              # [B, 1]
            alpha = alpha.unsqueeze(-1).unsqueeze(-1)                # [B, 1, 1, 1]
            w = alpha * (1.0 - d) + (1.0 - alpha) * d               # [B, 1, H', W']
            w = w / (w.sum(dim=[-2, -1], keepdim=True) + 1e-6)      # 归一化为概率分布
            feat_A = (f_fused * w).sum(dim=[-2, -1])                 # [B, 128]
        else:
            feat_A = f_fused.mean(dim=[-2, -1])                      # fallback: 标准 GAP

        # 5. 融合（仅路径A）
        return self.fusion(feat_A)   # [B, 64]


# ---------------------------------------------------------------------------
# 模块：SceneDegradationDescriptor (SDD)
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """残差块：用于深度 mask encoder"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, channels)
        self.silu = nn.SiLU()

    def forward(self, x):
        residual = x
        x = self.silu(self.gn1(self.conv1(x)))
        x = self.gn2(self.conv2(x))
        return self.silu(x + residual)


class SceneDegradationDescriptor(nn.Module):
    """场景退化描述子：从深度图提取退化特征向量。

    双路径：显式统计量（可解释）+ 轻量 CNN（空间模式）。
    """
    def __init__(self, desc_dim: int = 128):
        super().__init__()
        # 显式统计分支：4 维 → desc_dim//2
        self.stat_proj = nn.Sequential(
            nn.Linear(4, 64), nn.SiLU(),
            nn.Linear(64, desc_dim // 2),
        )
        # CNN 分支：空间退化模式
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.cnn_proj = nn.Linear(64, desc_dim // 2)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """depth: [B,1,H,W] 逆深度 ∈ [0,1] → desc [B, desc_dim]"""
        B = depth.shape[0]
        d_flat = depth.float().view(B, -1)   # .float() 保证 AMP 下统计精度
        mean_d = d_flat.mean(dim=1)
        std_d  = d_flat.std(dim=1)
        near_r = (d_flat > 0.7).float().mean(dim=1)
        far_r  = (d_flat < 0.3).float().mean(dim=1)
        stats  = torch.stack([mean_d, std_d, near_r, far_r], dim=1)  # [B, 4]
        stat_feat = self.stat_proj(stats)                             # [B, D/2]

        cnn_feat = self.cnn(depth).flatten(1)                         # [B, 64]
        cnn_feat = self.cnn_proj(cnn_feat)                            # [B, D/2]

        return torch.cat([stat_feat, cnn_feat], dim=1)                # [B, D]


# ---------------------------------------------------------------------------
# 模块：DATCModule（S-MTEA 主模块）
# ---------------------------------------------------------------------------

class DATCModule(nn.Module):
    """Degradation-Adaptive Timestep Conditioning：
    管理虚拟锚点、SDD、权重网络、FiLM 投影、hook 注册。
    """
    def __init__(self, K_max: int = 8, desc_dim: int = 128,
                 T: int = 1000, temp_init: float = 2.0):
        super().__init__()
        self.K_max = K_max
        self.T = T

        # 可学习虚拟时间步锚点（logit 空间，sigmoid→[0,T-1]）
        self.virtual_t_logits = nn.Parameter(
            torch.linspace(-2.0, 2.0, K_max)     # 初始 ≈ [119,215,358,500,642,785,881,952]
        )

        # 场景退化描述子
        self.sdd = SceneDegradationDescriptor(desc_dim)

        # Image-level 权重网络
        self.image_weight_net = nn.Sequential(
            nn.Linear(desc_dim, 64), nn.SiLU(),
            nn.Linear(64, K_max),
        )

        # Temperature（训练中退火）
        self.register_buffer("temperature", torch.tensor(temp_init))

        # 原始 time_proj / time_embedding 引用（setup_hooks 中赋值）
        self.orig_time_proj = None
        # orig_time_emb 通过 add_module 注册为子模块，确保参数纳入 optimizer
        self.orig_time_emb = None

        self._composite_emb = None      # [B, 1280] image-level composite

    # ---- 初始化：发现 ResBlock、注册 hook、替换 time_embedding ----
    def setup_hooks(self, unet):
        """保存原始 time_embedding 引用，替换为自定义包装。"""
        # 1. 保存原始模块引用
        self.orig_time_proj = unet.time_proj       # 无参数，普通属性即可
        self.orig_time_emb = unet.time_embedding   # 有 Linear 权重 ~3.3M
        self.add_module("orig_time_emb_module", self.orig_time_emb)  # 注册为子模块 → datc.parameters() 包含

        # 2. 替换 time_embedding 为自定义包装
        unet.time_embedding = self._CompositeTimeEmbedding(self)

    class _CompositeTimeEmbedding(nn.Module):
        """替换 UNet 原 time_embedding，返回预计算的 composite emb。"""
        def __init__(self, datc):
            super().__init__()
            # 用 object.__setattr__ 避免 nn.Module 自动注册 datc 为子模块，
            # 否则 unet.parameters() 会通过 time_embedding.datc.* 重复包含 DATCModule 参数。
            object.__setattr__(self, '_datc_ref', datc)
        def forward(self, t_emb, *args, **kwargs):
            return self._datc_ref._composite_emb   # 忽略原始输入，返回 MTEA composite

    # ---- 前向计算（在 UNet forward 之前调用）----
    def prepare(self, depth: torch.Tensor):
        """计算 composite emb（image-level 加权）。

        Args:
            depth: [B, 1, H, W] 逆深度图
        Returns:
            effective_t: [B] per-image 有效时间步
            img_w:       [B, K] image-level 权重
            virtual_t:   [K] 当前虚拟锚点位置
            desc:        [B, 128] 场景退化描述子
        """
        B = depth.shape[0]

        # 1. SDD（双路径：显式统计 + CNN 空间模式）
        desc = self.sdd(depth)                                           # [B, 128]

        # 2. 虚拟锚点嵌入
        virtual_t = torch.sigmoid(self.virtual_t_logits) * (self.T - 1)  # [K]
        embs = []
        for t_k in virtual_t:
            t_tensor = t_k.expand(B)
            t_proj = self.orig_time_proj(t_tensor)
            emb_k  = self.orig_time_emb(t_proj)                           # [B, 1280]
            embs.append(emb_k)
        embs = torch.stack(embs, dim=1)                                  # [B, K, 1280]

        # 3. Image-level composite
        img_w = F.softmax(
            self.image_weight_net(desc) / self.temperature, dim=1
        )                                                                # [B, K]
        self._composite_emb = (embs * img_w.unsqueeze(-1)).sum(dim=1)    # [B, 1280]

        # 4. 返回有效 t（用于 dt_align 和日志）
        effective_t = (img_w * virtual_t.unsqueeze(0)).sum(dim=1)         # [B]
        return effective_t, img_w, virtual_t, desc

    # ---- 锚点分散正则损失 ----
    def anchor_spread_loss(self) -> torch.Tensor:
        """库仑斥力：防止虚拟锚点坍塌到同一位置。"""
        virtual_t = torch.sigmoid(self.virtual_t_logits) * (self.T - 1)
        K = virtual_t.shape[0]
        dists = (virtual_t.unsqueeze(0) - virtual_t.unsqueeze(1)).abs()
        mask  = 1.0 - torch.eye(K, device=virtual_t.device)
        return (mask / (dists + 1e-4)).sum() / (K * (K - 1))


# ---------------------------------------------------------------------------
# 模块：IQAHead
# ---------------------------------------------------------------------------

class IQAHead(nn.Module):
    """v3 版本：β/B∞ 各做 _pool_stats（144维）+ cross Hadamard（64维）
    + depth_feat(64) + sem_feat(64) = 480维 → 质量分数 [0, 1]。

    默认 S=4：3ch × 3(mean+var+max) × 4×4 = 144 维
    cross_feat = normalize(beta_proj) ⊙ normalize(Binf_proj) → 64 维
    总输入：144 + 144 + 64 + 64 + 64 = 480 维
    """

    def __init__(self, spatial_size=4, depth_feat_dim=64, sem_feat_dim=64):
        super().__init__()
        self.S              = spatial_size
        self.depth_feat_dim = depth_feat_dim
        self.sem_feat_dim   = sem_feat_dim

        per_param_dim = 3 * 3 * spatial_size * spatial_size   # 144（S=4）
        cross_dim     = 64

        self.beta_proj = nn.Linear(per_param_dim, cross_dim)   # 144 → 64
        self.Binf_proj = nn.Linear(per_param_dim, cross_dim)   # 144 → 64

        feat_dim = per_param_dim + per_param_dim + cross_dim + depth_feat_dim + sem_feat_dim
        # 144 + 144 + 64 + 64 + 64 = 480
        self.norm = nn.LayerNorm(feat_dim)
        self.fc = nn.Sequential(
            nn.Linear(feat_dim, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64),       nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

        self.depth_norm = nn.LayerNorm(depth_feat_dim)
        self.sem_norm   = nn.LayerNorm(sem_feat_dim)

    def _pool_stats(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] → [B, 3×3×S²]  mean + var + max 三种池化拼接。"""
        S       = self.S
        mean    = F.adaptive_avg_pool2d(x,      S)
        mean_sq = F.adaptive_avg_pool2d(x ** 2, S)
        var     = (mean_sq - mean ** 2).clamp(min=0)
        maximum = F.adaptive_max_pool2d(x,       S)
        return torch.cat([mean.flatten(1), var.flatten(1), maximum.flatten(1)], dim=1)

    def forward(
        self,
        beta_map:   torch.Tensor,            # [B, 3, H, W]
        Binf_map:   torch.Tensor,            # [B, 3, H, W]
        depth_feat: torch.Tensor = None,     # [B, 64]
        sem_feat:   torch.Tensor = None,     # [B, 64]
    ) -> torch.Tensor:
        """返回 mos [B]（不再有 T_quality/Bc_quality 辅助输出）。"""
        B   = beta_map.shape[0]
        dev = beta_map.device
        dt  = beta_map.dtype

        beta_stats = self._pool_stats(beta_map)              # [B, 144]
        Binf_stats = self._pool_stats(Binf_map)              # [B, 144]

        beta_feat  = F.gelu(self.beta_proj(beta_stats))      # [B, 64]
        Binf_feat  = F.gelu(self.Binf_proj(Binf_stats))      # [B, 64]
        cross_feat = F.normalize(beta_feat, dim=-1) * F.normalize(Binf_feat, dim=-1)  # [B, 64]

        if depth_feat is None:
            depth_feat = torch.zeros(B, self.depth_feat_dim, device=dev, dtype=dt)
        if sem_feat is None:
            sem_feat   = torch.zeros(B, self.sem_feat_dim,   device=dev, dtype=dt)
        depth_feat = self.depth_norm(depth_feat)
        sem_feat   = self.sem_norm(sem_feat)

        feat = torch.cat([beta_stats, Binf_stats, cross_feat, depth_feat, sem_feat], dim=1)
        return self.fc(self.norm(feat)).squeeze(1)            # [B]


# ---------------------------------------------------------------------------
# 训练器
# ---------------------------------------------------------------------------

class IQATrainer:
    """端到端微调 UNet2 + VAE decoder + DepthTokenizer + JaffeParamHeads 的 NR-IQA 训练器。

    简化 Jaffe 模型：βD = βB = β，两参数预测（β, B∞）。
    """

    def __init__(
        self,
        cfg: OmegaConf,
        model: SlurppPipeline,
        train_dataloader: DataLoader,
        device,
        out_dir_ckpt: str,
        out_dir_eval: str,
        out_dir_vis: str,
        val_dataloaders: List[DataLoader] = None,
        test_dataloaders: List[DataLoader] = None,
        base_ckpt_dir: str = "",
        slurpp_unet_ckpt: str = None,
        mos_min: float = 0.0,
        mos_max: float = 1.0,
    ):
        self.cfg = cfg
        self.mos_min = mos_min
        self.mos_max = mos_max
        self.model = model
        self.device = device
        self.out_dir_ckpt = out_dir_ckpt
        self.out_dir_eval = out_dir_eval
        self.out_dir_vis  = out_dir_vis
        self.train_loader = train_dataloader
        self.val_loaders = val_dataloaders or []
        self.test_loaders = test_dataloaders or []

        # ------------------------------------------------------------------
        # UNet2 输入/输出通道适配
        # inputs=["u"], output=["beta","Binf"] → in_ch=12, out_ch=8
        # ------------------------------------------------------------------
        input_fields  = list(getattr(cfg.trainer, "inputs", ["u"]))
        output_fields = list(getattr(cfg.trainer, "output", ["beta", "Binf"]))
        n_in, n_out = len(input_fields), len(output_fields)
        expected_in_ch = 4 * (n_in + n_out)   # 12

        if self.model.unet.config["in_channels"] != expected_in_ch:
            self.model.unet = _replace_unet_conv_in(self.model.unet, n_in, n_out)
            self.model.unet = _replace_unet_conv_out(self.model.unet, n_out)

        self.unet_out_channels = self.model.unet.config["out_channels"]   # 8

        # ------------------------------------------------------------------
        # 加载 SLURPP 微调的 unet2 权重（conv_in/out 已重置，strict=False）
        # ------------------------------------------------------------------
        if slurpp_unet_ckpt is not None:
            unet2_bin = os.path.join(
                slurpp_unet_ckpt, "unet2", "diffusion_pytorch_model.bin"
            )
            logging.info(f"Loading SLURPP unet2 weights from: {unet2_bin}")
            self.model.unet.load_state_dict(
                torch.load(unet2_bin, map_location="cpu"), strict=False
            )

        # ------------------------------------------------------------------
        # 文本嵌入（无深度时的条件占位）
        # ------------------------------------------------------------------
        self.model.encode_empty_text()
        self.empty_text_embed = (
            self.model.empty_text_embed.detach().clone().to(device)
        )

        # ------------------------------------------------------------------
        # 冻结策略
        # ------------------------------------------------------------------
        self.model.vae.requires_grad_(False)
        self.model.vae.decoder.requires_grad_(True)
        self.model.text_encoder.requires_grad_(False)
        self.model.unet.requires_grad_(True)
        self.model.to(device)

        try:
            self.model.unet.enable_xformers_memory_efficient_attention()
        except Exception:
            pass

        self.model.unet.enable_gradient_checkpointing()
        self.model.vae.enable_gradient_checkpointing()

        self.scaler = torch.cuda.amp.GradScaler()

        # ------------------------------------------------------------------
        # DepthTokenizer
        # ------------------------------------------------------------------
        self.depth_tokenizer = DepthTokenizer(num_tokens=16, token_dim=1024, num_heads=4).to(device)
        # 注意力池化 query：对 16 个精炼 token 做加权聚合，比 mean 保留更多空间差异信息
        self.depth_attn_q = nn.Parameter(torch.empty(1, 1, 1024, device=device))
        nn.init.trunc_normal_(self.depth_attn_q, std=0.02)
        self.depth_proj = nn.Linear(1024, 64).to(device)

        # ------------------------------------------------------------------
        # JaffeParamHeads（简化版：2 个头）
        # ------------------------------------------------------------------
        self.jaffe_heads = JaffeParamHeads().to(device)

        # ------------------------------------------------------------------
        # SemanticQualityBranch（TAMSA：多尺度 UNet 特征 → 质量分量）
        # ------------------------------------------------------------------
        # 3 个 hook 缓存（up_blocks[0]=deep, [1]=mid, [2]=shallow）
        self._sem_feat_deep = None   # up_blocks[0], 1280ch, H/32
        self._sem_feat_mid  = None   # up_blocks[1], 1280ch, H/16
        self._sem_feat_shal = None   # up_blocks[2], 640ch,  H/8

        def _make_sem_hook(attr_name):
            def hook(module, input, output):
                feat = output[0] if isinstance(output, tuple) else output
                setattr(self, attr_name, feat)
            return hook

        self._sem_hook_handles = [
            self.model.unet.up_blocks[0].register_forward_hook(_make_sem_hook('_sem_feat_deep')),
            self.model.unet.up_blocks[1].register_forward_hook(_make_sem_hook('_sem_feat_mid')),
            self.model.unet.up_blocks[2].register_forward_hook(_make_sem_hook('_sem_feat_shal')),
        ]

        ch_deep = self.model.unet.up_blocks[0].resnets[-1].out_channels  # 1280
        ch_mid  = self.model.unet.up_blocks[1].resnets[-1].out_channels  # 1280
        ch_shal = self.model.unet.up_blocks[2].resnets[-1].out_channels  # 640
        self.K_max = int(getattr(cfg, "K_max", 8))
        self.sem_branch = SemanticQualityBranch(
            ch_deep=ch_deep, ch_mid=ch_mid, ch_shal=ch_shal,
            K=self.K_max, out_dim=64,
        ).to(device)

        # ------------------------------------------------------------------
        # IQAHead（480 维输入：β/B∞ 各 144-dim _pool_stats + cross 64 + depth 64 + sem 64）
        # ------------------------------------------------------------------
        self.iqa_head = IQAHead(
            spatial_size=4, depth_feat_dim=64, sem_feat_dim=64,
        ).to(device)

        # ------------------------------------------------------------------
        # DATCModule（S-MTEA：空间多时间步嵌入聚合）
        # ------------------------------------------------------------------
        self.datc = DATCModule(
            K_max=self.K_max,
            desc_dim=128,
            T=1000,
            temp_init=float(getattr(cfg, "temp_max", 2.0)),
        ).to(device)
        self.datc.setup_hooks(self.model.unet)    # 扫描 ResBlock + 注册 hook + 替换 time_emb
        self.datc.to(device)                         # setup_hooks 中新建的 film_projectors 需要再次移到 GPU

        self.temp_max = float(getattr(cfg, "temp_max", 2.0))
        self.temp_min = float(getattr(cfg, "temp_min", 0.3))

        # ------------------------------------------------------------------
        # 优化器：分层学习率
        # ------------------------------------------------------------------
        self.lr = float(cfg.lr)
        self.max_epoch = int(cfg.max_epoch)
        self.vae_decoder_lr_ratio = float(getattr(cfg, "vae_decoder_lr_ratio", 0.1))
        self.optimizer = Adam([
            {"params": self.model.unet.parameters(),
             "lr": self.lr * 0.1, "name": "UNet"},
            {"params": self.model.vae.decoder.parameters(),
             "lr": self.lr * self.vae_decoder_lr_ratio, "name": "VAE_dec"},
            {"params": self.depth_tokenizer.parameters(),
             "lr": self.lr, "name": "DepthTok"},
            {"params": list(self.depth_proj.parameters()) + [self.depth_attn_q],
             "lr": self.lr, "name": "DepthProj"},
            {"params": self.jaffe_heads.parameters(),
             "lr": self.lr, "name": "JaffeHeads"},
            {"params": self.iqa_head.parameters(),
             "lr": self.lr, "name": "IQAHead"},
            {"params": self.sem_branch.parameters(),
             "lr": self.lr * 0.3, "name": "SemBranch"},
            {"params": self.datc.parameters(),
             "lr": self.lr, "name": "DATC"},
        ])

        # 按参数组独立裁剪阈值：预训练模块紧裁剪，随机初始化模块宽松
        self._clip_max_norms = {
            "UNet": 1.0, "VAE_dec": 1.0,
            "DepthTok": 5.0, "DepthProj": 5.0,
            "JaffeHeads": 5.0, "IQAHead": 5.0,
            "SemBranch": 5.0, "DATC": 5.0,
        }

        warmup_epochs = max(1, self.max_epoch // 10)
        warmup_scheduler = LinearLR(
            self.optimizer, start_factor=0.1, end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=self.max_epoch - warmup_epochs,
            eta_min=self.lr * 0.01,
        )
        self.lr_scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )

        self.loss_fn = nn.MSELoss()

        # 损失权重
        loss_cfg = getattr(cfg, "loss", OmegaConf.create({}))
        self.w_Bc_mos         = float(getattr(loss_cfg, "w_Bc_mos",         0.15))   # Bc-MOS 反相关
        self.Bc_max_target    = float(getattr(loss_cfg, "Bc_max_target",    0.3))
        self.w_T_mos          = float(getattr(loss_cfg, "w_T_mos",          0.05))   # T-MOS 正相关（0.10→0.05，信号噪声较大）
        self.w_anchor_spread  = float(getattr(loss_cfg, "w_anchor_spread",  0.05))   # 锚点分散正则
        self.w_smooth_Binf    = float(getattr(loss_cfg, "w_smooth_Binf",    0.01))   # B∞ TV 空间平滑
        self.w_smooth_beta    = float(getattr(loss_cfg, "w_smooth_beta",    0.01))   # β TV 空间平滑（防止β条纹传导到T）
        self.w_bg_anchor      = float(getattr(loss_cfg, "w_bg_anchor",      0.05))   # B∞ 背景锚定（0.08→0.05）
        self.w_J_prior        = float(getattr(loss_cfg, "w_J_prior",        0.03))   # J 重建先验（0.08→0.03，假设强与真实场景可能冲突）
        self.w_rank           = float(getattr(loss_cfg, "w_rank",           0.5))    # pairwise 排序损失（直接优化 SRCC）
        self.w_beta_order     = float(getattr(loss_cfg, "w_beta_order",     0.05))   # β 通道顺序约束（R>G>B 物理先验）

        self.epoch = 1
        self.effective_iter = 0
        self.best_plcc = -1e8
        self._is_training = False   # 由 _set_train / _set_eval 切换

        self.scheduler_T = 1000
        # x_t 始终为零，不再需要 alphas_cumprod

    # ------------------------------------------------------------------
    # 前向传播
    # ------------------------------------------------------------------

    def _forward(self, image: torch.Tensor, depth: torch.Tensor = None):
        """完整前向流程：图像 + 深度 → 简化 Jaffe 参数图 + 深度特征 + 语义特征。

        有深度时：
          DATC 模块根据深度图生成 K 个虚拟锚点的加权 composite time embedding，
          替代原始随机/固定 t。

        无深度时：
          固定 t=999，DATC 不参与。

        Args:
            image: [B, 3, H, W]，归一化到 [-1, 1]
            depth: [B, 1, H, W]，归一化到 [0, 1]，可为 None
        Returns:
            T_map:      [B, 3, H, W]  传输率图，值域 (0.01, 0.99)，直接预测（第1和第10个返回值相同）
            Binf_map:   [B, 3, H, W]  B∞ 背景光图（保留空间变化），值域 (0.05, 0.95)
            depth_feat: [B, 64]       深度全局特征，无深度时为 None
            J:          [B, 3, H, W]  Jaffe 反解清晰图（clamp 0-1），仅可视化，无深度时为 None
            depth_r:    [B, 1, H, W]  已对齐到参数图尺寸的逆深度图，无深度时为 None
            t_val:      Tensor [B]    per-image 有效时间步（DATC 加权均值）
            sem_feat:   [B, 64]       语义质量特征（SemanticQualityBranch 输出）
            img_w:      Tensor [B,K] | None   image-level 虚拟锚点权重（日志用）
            virtual_t:  Tensor [K]   | None   当前虚拟锚点位置（日志用）
        """
        # 1. VAE encode（冻结）
        with torch.no_grad():
            z_u = self.model.encode_rgb(image)   # [B, 4, H/8, W/8]

        B, _, H, W = z_u.shape

        # 2. 深度 token
        if depth is not None:
            depth_tokens = self.depth_tokenizer(depth)              # [B, 16, 1024]
            # 注意力池化：可学习 query 对 16 个 token 加权聚合，保留空间差异信息
            scale        = depth_tokens.shape[-1] ** -0.5           # 1/sqrt(1024)
            q            = self.depth_attn_q.to(dtype=depth_tokens.dtype)
            q            = q.expand(depth_tokens.shape[0], -1, -1)  # [B, 1, 1024]
            attn_weights = torch.bmm(q, depth_tokens.transpose(1, 2)).mul_(scale).softmax(dim=-1)  # [B, 1, 16]
            pooled       = torch.bmm(attn_weights, depth_tokens).squeeze(1)   # [B, 1024]
            depth_feat   = self.depth_proj(pooled)                  # [B, 64]
        else:
            depth_tokens = None
            depth_feat   = None

        # cross-attention 条件：有深度时用 depth_tokens，否则用空文本嵌入
        if depth_tokens is not None:
            cond = depth_tokens
        else:
            cond = self.empty_text_embed.repeat(B, 1, 1)

        # 3. DATC 准备
        has_valid_depth = depth is not None and depth.sum() > 0

        if has_valid_depth:
            effective_t, img_w, virtual_t, sdd_desc = self.datc.prepare(depth)
            t_val = effective_t
        else:
            # 无深度：退回 t=999
            t_val = torch.full((B,), self.scheduler_T - 1,
                               device=self.device, dtype=torch.float)
            t999 = torch.full((B,), self.scheduler_T - 1,
                              device=self.device, dtype=torch.long)
            self.datc._composite_emb = self.datc.orig_time_emb(
                self.datc.orig_time_proj(t999)
            )
            img_w = None
            virtual_t = None

        # UNet forward（timestep 参数传 dummy 值，被 _CompositeTimeEmbedding 忽略）
        timestep = torch.zeros(B, device=self.device, dtype=torch.long)
        x_t = torch.zeros(
            B, self.unet_out_channels, H, W,
            device=self.device, dtype=z_u.dtype,
        )

        unet_input = torch.cat([z_u, x_t], dim=1).float()   # [B, 12, H/8, W/8]

        # 清空 3 个 hook 缓存，确保捕获到本次推理的多尺度特征
        self._sem_feat_deep = None
        self._sem_feat_mid  = None
        self._sem_feat_shal = None
        param_latent = self.model.unet(
            unet_input, timestep, cond
        ).sample   # [B, 8, H/8, W/8]，hook 在此触发

        # 立即捕获 3 层特征（梯度检查点重算时 hook 会覆盖，已消费值不影响正确性）
        f_deep = self._sem_feat_deep   # [B, 1280, H/32, W/32]
        f_mid  = self._sem_feat_mid    # [B, 1280, H/16, W/16]
        f_shal = self._sem_feat_shal   # [B,  640, H/8,  W/8]

        # 4. 拆分 8ch → 2 组 4ch latent
        beta_lat = param_latent[:, 0:4]    # [B, 4, H/8, W/8]
        Binf_lat = param_latent[:, 4:8]    # [B, 4, H/8, W/8]

        # 5. VAE decoder（分别调用）
        # encode_rgb 输出已乘以 rgb_latent_scale_factor (0.18215)；
        # vae.decode 期望未缩放的 latent，需先还原。
        vae_scale = getattr(self.model, 'rgb_latent_scale_factor', 0.18215)
        feat_beta = self.model.vae.decode(beta_lat / vae_scale).sample      # [B, 3, H, W]
        feat_Binf = self.model.vae.decode(Binf_lat / vae_scale).sample      # [B, 3, H, W]
        # 防御性平滑：截断 VAE decoder 输出中的残余高频伪影
        feat_beta = F.avg_pool2d(feat_beta, kernel_size=5, stride=1, padding=2)
        feat_Binf = F.avg_pool2d(feat_Binf, kernel_size=5, stride=1, padding=2)

        # 6. 独立头专门化 + 物理激活（depth 透传给 β 空间注意力 + T 推导）
        beta_map, T_map, Binf_map = self.jaffe_heads(feat_beta, feat_Binf, depth=depth)

        # 7. Bc 计算 + Jaffe 反解（T 由 β+depth 推导，Bc 不依赖深度）
        J       = None
        depth_r = None
        Bc_map  = Binf_map * (1.0 - T_map)   # 不依赖深度！

        if has_valid_depth:
            depth_r = F.interpolate(
                depth, size=T_map.shape[-2:], mode="bilinear", align_corners=False
            ) if depth.shape[-2:] != T_map.shape[-2:] else depth

            # J 仅供评估可视化；训练时跳过，避免构建无用计算图
            if not self._is_training:
                J = ((image + 1.0) / 2.0 - Bc_map) / T_map.clamp(min=0.01)
                J = J.clamp(0.0, 1.0)

        # 8. 语义质量特征（TAMSA：多尺度 UNet 特征 + 虚拟锚点权重融合）
        if f_deep is not None and f_mid is not None and f_shal is not None:
            sem_feat = self.sem_branch(
                f_deep, f_mid, f_shal,
                param_latent, t_val, self.scheduler_T, img_w=img_w, depth=depth,
            )
        else:
            sem_feat = torch.zeros(B, 64, device=self.device, dtype=z_u.dtype)

        return T_map, Binf_map, depth_feat, J, depth_r, t_val, sem_feat, img_w, virtual_t, T_map, Bc_map, beta_map, param_latent

    # ------------------------------------------------------------------
    # 辅助损失函数
    # ------------------------------------------------------------------

    @staticmethod
    def _loss_tv_Binf(Binf_map: torch.Tensor) -> torch.Tensor:
        """B∞ TV 空间平滑约束。"""
        dh = (Binf_map[:, :, 1:, :] - Binf_map[:, :, :-1, :]).abs().mean()
        dw = (Binf_map[:, :, :, 1:] - Binf_map[:, :, :, :-1]).abs().mean()
        return dh + dw

    @staticmethod
    def _loss_tv_beta(beta_map: torch.Tensor) -> torch.Tensor:
        """β 衰减系数 TV 平滑约束，防止 β 空间条纹传导到 T。"""
        dh = (beta_map[:, :, 1:, :] - beta_map[:, :, :-1, :]).abs().mean()
        dw = (beta_map[:, :, :, 1:] - beta_map[:, :, :, :-1]).abs().mean()
        return dh + dw

    @staticmethod
    def _loss_bg_anchor(
        Binf_map:    torch.Tensor,   # [B, 3, H, W]，空间变化
        image:       torch.Tensor,   # [B, 3, H, W], [-1, 1]
        depth_r:     torch.Tensor,   # [B, 1, H, W]，逆深度（大值=近，小值=远）
        t_val,                       # int, float, 或 Tensor[B]（DATC effective_t）
        T:           int,
        d_threshold: float = 0.30,   # 逆深度阈值：选 depth_r < 0.30 的远景像素
    ) -> torch.Tensor:
        """背景锚定损失（t 加权）。

        物理依据：B∞ 是均匀背景光，不含场景纹理。
        用远景区（逆深度 < d_threshold，即真实距离大）的 I 加权均值作为锚定目标。
        对整个 B∞ 图施加均匀锚定约束（广播 [B,3,1,1]→[B,3,H,W]），
        起到全局正则化效果：推动 B∞ 在空间上趋向均匀并贴近远景观测色。
        TV 损失（L_smooth_Binf）负责空间平滑，两者互补。

        注：depth_r 为 DPT 输出的逆深度（大值=近，小值=远），
        故远景条件为 depth_r < d_threshold，掩码方向与真实深度相反。
        """
        I_01    = (image + 1.0) / 2.0

        # 软背景掩码 [B, 1, H, W]：逆深度越小（越远）→ bg_mask 越大
        bg_mask = torch.sigmoid(20.0 * (d_threshold - depth_r))

        # 远景区 I 的加权均值 → [B, 3, 1, 1]（无场景纹理的全局颜色锚点）
        mask_sum   = bg_mask.sum(dim=[-2, -1], keepdim=True).clamp(min=1.0)
        I_far_mean = (I_01 * bg_mask).sum(dim=[-2, -1], keepdim=True) / mask_sum

        # 大 t → 权重高，始终保留基线
        if isinstance(t_val, torch.Tensor):
            alpha_t = t_val.float() / T
            t_weight = alpha_t * 0.9 + 0.1                              # [B]
            per_img = ((Binf_map - I_far_mean.detach()) ** 2).mean(dim=[1, 2, 3])
            return (t_weight * per_img).mean()
        else:
            alpha_t = t_val / T
            t_weight = alpha_t * 0.9 + 0.1
            return t_weight * ((Binf_map - I_far_mean.detach()) ** 2).mean()

    @staticmethod
    def _loss_Bc_mos(
        Bc_map:        torch.Tensor,   # [B, 3, H, W]，Bc = B∞*(1-T)
        mos:           torch.Tensor,
        Bc_max_target: float = 0.3,
    ) -> torch.Tensor:
        """Bc 均值反相关 MOS：散射重 → 图像质量低。"""
        Bc_mean = Bc_map.mean(dim=[1, 2, 3])                  # [B]
        target  = (1.0 - mos) * Bc_max_target
        return F.mse_loss(Bc_mean, target.detach())

    @staticmethod
    def _loss_T_mos(
        beta_map:     torch.Tensor,   # [B, 3, H, W]
        depth_r:      torch.Tensor,   # [B, 1, H, W]，逆深度归一化到 [0,1]
        mos:          torch.Tensor,
        T_min_target: float = 0.3,
    ) -> torch.Tensor:
        """T 均值正相关 MOS：T=exp(-β*(1-d))，透射率高 → 图像质量高。"""
        T      = torch.exp(-beta_map * (1.0 - depth_r.clamp(0.0, 1.0)))
        T_mean = T.mean(dim=[1, 2, 3])                        # [B]
        target = T_min_target + mos * (1.0 - T_min_target)
        return F.mse_loss(T_mean, target.detach())

    @staticmethod
    def _loss_rank(pred: torch.Tensor, mos: torch.Tensor,
                   margin: float = 0.05) -> torch.Tensor:
        """Batch 内 pairwise 排序损失：直接优化预测的单调顺序。
        对 (i,j) 对，若 mos_i - mos_j > margin，则要求 pred_i > pred_j。
        """
        B = pred.shape[0]
        pred_i = pred.unsqueeze(1).expand(-1, B)   # [B, B]
        pred_j = pred.unsqueeze(0).expand(B, -1)   # [B, B]
        mos_i  = mos.unsqueeze(1).expand(-1, B)
        mos_j  = mos.unsqueeze(0).expand(B, -1)
        mask   = (mos_i - mos_j > margin).float()  # [B, B]
        loss   = F.relu(margin - (pred_i - pred_j)) * mask
        n_pairs = mask.sum().clamp(min=1)
        return loss.sum() / n_pairs

    @staticmethod
    def _loss_beta_channel_order(beta_map: torch.Tensor) -> torch.Tensor:
        """强制 β_R ≥ β_G ≥ β_B 的物理顺序（水中 R>G>B 衰减规律）。
        beta_map: [B, 3, H, W]，通道顺序 0=R, 1=G, 2=B
        """
        b_R = beta_map[:, 0]
        b_G = beta_map[:, 1]
        b_B = beta_map[:, 2]
        l_RG = F.relu(b_G - b_R).mean()   # β_R < β_G 时惩罚
        l_GB = F.relu(b_B - b_G).mean()   # β_G < β_B 时惩罚
        return l_RG + l_GB

    @staticmethod
    def _loss_Binf_uniform(Binf_map: torch.Tensor) -> torch.Tensor:
        """B∞ 空间均匀性约束：背景光是场景级属性，不应有显著空间变化。

        计算每张图每通道的空间方差，取均值。
        梯度推动 B∞ 趋向空间常数 → β 必须承担所有空间退化信息。
        """
        B_mean = Binf_map.mean(dim=[2, 3], keepdim=True)  # [B, 3, 1, 1]
        spatial_var = ((Binf_map - B_mean) ** 2).mean(dim=[2, 3])  # [B, 3]
        return spatial_var.mean()

    @staticmethod
    def _loss_J_prior(
        image:    torch.Tensor,   # [B, 3, H, W], [-1, 1]
        T_map:    torch.Tensor,   # [B, 3, H, W]，直接传输率（T head 输出）
        Binf_map: torch.Tensor,   # [B, 3, H, W]
        depth_r:  torch.Tensor = None,   # [B, 1, H, W]（保留签名兼容，不再用于 T 计算）
    ) -> torch.Tensor:
        """J 重建先验：反解清晰图应颜色自然、无极端伪影。

        先验 1 (color_balance)：J 的 RGB 通道均值方差应小（去除水色偏移）
        先验 2 (boundary)：J 不应超出 [0,1] 太多（soft penalty）

        梯度同时流向 T head 和 B∞，从物理反解端耦合两者。
        T.clamp(min=0.1) 防止远景区梯度爆炸。
        """
        I_01 = (image + 1.0) / 2.0
        T    = T_map.clamp(min=0.01)          # 直接使用 T head 输出，不再 exp()
        Bc   = Binf_map * (1.0 - T)
        J    = (I_01 - Bc) / T.clamp(min=0.1)

        # 先验 1：J 颜色均衡（通道均值的方差应小）
        J_ch_mean = J.mean(dim=[2, 3])                     # [B, 3]
        l_color   = J_ch_mean.var(dim=1).mean()             # scalar

        # 先验 2：J 越界惩罚（soft，允许微小越界）
        l_bound = (F.relu(J - 1.2) ** 2 + F.relu(-J - 0.2) ** 2).mean()

        return l_color + l_bound

    def _set_train(self):
        self._is_training = True
        self.model.unet.train()
        self.model.vae.decoder.train()
        self.depth_tokenizer.train()
        self.depth_proj.train()
        self.jaffe_heads.train()
        self.iqa_head.train()
        self.sem_branch.train()
        self.datc.train()

    def _set_eval(self):
        self._is_training = False
        self.model.unet.eval()
        self.model.vae.decoder.eval()
        self.depth_tokenizer.eval()
        self.depth_proj.eval()
        self.jaffe_heads.eval()
        self.iqa_head.eval()
        self.sem_branch.eval()
        self.datc.eval()

    def _clip_grad_per_group(self):
        """按参数组独立裁剪梯度，返回裁剪前各组范数。"""
        grad_norms = {}
        for group in self.optimizer.param_groups:
            name = group.get("name", "unknown")
            max_norm = self._clip_max_norms.get(name, 5.0)
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                norm = torch.nn.utils.clip_grad_norm_(params, max_norm=max_norm)
                grad_norms[name] = norm.item()
            else:
                grad_norms[name] = 0.0
        return grad_norms

    def train(self):
        logging.info("Start IQA training (simplified Jaffe + S-MTEA: spatial multi-timestep embedding aggregation)")

        # 打印虚拟锚点初始位置（仅第一次）
        if self.epoch == 1:
            vt = torch.sigmoid(self.datc.virtual_t_logits).detach().cpu() * 999
            logging.info(f"Virtual anchors initialized: {vt.numpy().round(1).tolist()}")

        for epoch in range(self.epoch, self.max_epoch + 1):
            self.epoch = epoch
            self._set_train()

            # 温度退火（每 epoch 开头）
            progress = min(1.0, epoch / max(1, self.max_epoch))
            new_temp = self.temp_max * (1 - progress) + self.temp_min * progress
            self.datc.temperature.fill_(new_temp)

            epoch_losses = []
            epoch_loss_detail = {
                "MOS": [], "Bc_mos": [], "T_mos": [], "anchor_spread": [],
                "tv_beta": [], "tv_Binf": [], "bg_anchor": [], "J_prior": [],
                "rank": [], "beta_order": [],
            }
            epoch_effective_t = []   # 累积每个 batch 的 effective_t 均值
            epoch_grad_norms = {name: [] for name in self._clip_max_norms}

            for batch in tqdm(
                self.train_loader,
                desc=f"Epoch {epoch}/{self.max_epoch}",
            ):
                image = batch["imgs"]["u"].to(self.device)
                mos   = batch["mos"].to(self.device)
                depth = batch["depth"].to(self.device) if "depth" in batch else None

                with torch.cuda.amp.autocast():
                    T_map, Binf_map, depth_feat, J, depth_r, t_val, sem_feat, img_w, virtual_t, \
                        _, Bc_map, beta_map, param_latent = self._forward(image, depth)
                    pred_mos = self.iqa_head(
                        beta_map, Binf_map, depth_feat=depth_feat, sem_feat=sem_feat,
                    )

                    l_mos = self.loss_fn(pred_mos, mos)

                    _zero     = torch.tensor(0.0, device=self.device, dtype=T_map.dtype)
                    has_depth = depth_r is not None

                    l_Bc_mos = (
                        self._loss_Bc_mos(Bc_map, mos, Bc_max_target=self.Bc_max_target)
                        if has_depth else _zero
                    )
                    l_T_mos = (
                        self._loss_T_mos(beta_map, depth_r, mos)
                        if has_depth else _zero
                    )
                    l_anchor_spread = self.datc.anchor_spread_loss()

                    # β TV 平滑（恢复 v3，防止 β 空间条纹传导到 T）+ B∞ TV 平滑
                    l_tv_beta = (
                        self._loss_tv_beta(beta_map) if has_depth else _zero
                    )
                    l_tv_Binf = (
                        self._loss_tv_Binf(Binf_map) if has_depth else _zero
                    )
                    l_bg_anchor = (
                        self._loss_bg_anchor(Binf_map, image, depth_r, t_val, self.scheduler_T)
                        if has_depth else _zero
                    )

                    l_J_prior = (
                        self._loss_J_prior(image, T_map, Binf_map)
                        if has_depth else _zero
                    )

                    l_rank = self._loss_rank(pred_mos, mos)

                    l_beta_order = (
                        self._loss_beta_channel_order(beta_map)
                        if has_depth and self.w_beta_order > 0 else _zero
                    )

                    loss = (l_mos
                            + self.w_Bc_mos         * l_Bc_mos
                            + self.w_T_mos          * l_T_mos
                            + self.w_anchor_spread  * l_anchor_spread
                            + self.w_smooth_beta    * l_tv_beta
                            + self.w_smooth_Binf    * l_tv_Binf
                            + self.w_bg_anchor      * l_bg_anchor
                            + self.w_J_prior        * l_J_prior
                            + self.w_rank           * l_rank
                            + self.w_beta_order     * l_beta_order)

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norms = self._clip_grad_per_group()
                for name, norm_val in grad_norms.items():
                    epoch_grad_norms[name].append(norm_val)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                epoch_losses.append(loss.item())
                epoch_loss_detail["MOS"].append(l_mos.item())
                epoch_loss_detail["Bc_mos"].append(l_Bc_mos.item())
                epoch_loss_detail["T_mos"].append(l_T_mos.item())
                epoch_loss_detail["anchor_spread"].append(l_anchor_spread.item())
                epoch_loss_detail["tv_beta"].append(l_tv_beta.item())
                epoch_loss_detail["tv_Binf"].append(l_tv_Binf.item())
                epoch_loss_detail["bg_anchor"].append(l_bg_anchor.item())
                epoch_loss_detail["J_prior"].append(l_J_prior.item())
                epoch_loss_detail["rank"].append(l_rank.item())
                epoch_loss_detail["beta_order"].append(l_beta_order.item())
                if isinstance(t_val, torch.Tensor):
                    epoch_effective_t.append(t_val.detach().mean().item())
                # TensorBoard β 实时监控（每 batch，发现 collapse 趋势无需等到 epoch 结束）
                if tb_logger.is_initialized:
                    step = self.effective_iter
                    tb_logger.writer.add_scalar("train/beta_mean", beta_map.detach().mean().item(), step)
                    tb_logger.writer.add_scalar("train/T_mean_derived", T_map.detach().mean().item(), step)
                    tb_logger.writer.add_scalar("train/beta_spatial_std", beta_map.detach().std().item(), step)

                    # DATC 分析日志
                    if img_w is not None:
                        img_w_entropy = -(img_w * torch.log(img_w + 1e-8)).sum(dim=1).mean()
                        max_weight = img_w.max(dim=1)[0].mean()
                        tb_logger.writer.add_scalar('train/weight_entropy', img_w_entropy.item(), step)
                        tb_logger.writer.add_scalar('train/max_weight', max_weight.item(), step)

                    if isinstance(t_val, torch.Tensor):
                        tb_logger.writer.add_scalar('train/effective_t_mean', t_val.mean().item(), step)
                        tb_logger.writer.add_scalar('train/effective_t_std', t_val.std().item(), step)

                        # 新增：t 和 β 的相关性监控（防止 NaN）
                        beta_mean_batch = beta_map.detach().mean(dim=[1,2,3])
                        if (t_val.numel() > 1 and
                            t_val.std() > 1e-6 and
                            beta_mean_batch.std() > 1e-6):
                            t_beta_corr = torch.corrcoef(torch.stack([t_val.detach(), beta_mean_batch]))[0, 1]
                            if not torch.isnan(t_beta_corr):
                                tb_logger.writer.add_scalar('train/t_beta_correlation', t_beta_corr.item(), step)

                    # 新增：B∞ 空间标准差监控
                    Binf_spatial_std = Binf_map.std(dim=[2, 3]).mean()
                    tb_logger.writer.add_scalar('train/Binf_spatial_std', Binf_spatial_std.item(), step)
                    tb_logger.writer.add_scalar('train/loss_rank', l_rank.item(), step)
                    tb_logger.writer.add_scalar('train/loss_beta_order', l_beta_order.item(), step)

                self.effective_iter += 1

            mean_loss = float(np.mean(epoch_losses))
            last_lrs = self.lr_scheduler.get_last_lr()
            lr_unet = last_lrs[0]
            lr_head = last_lrs[-1]
            detail_str = "  ".join(
                f"{k}={np.mean(v):.4f}" for k, v in epoch_loss_detail.items()
            )
            logging.info(
                f"Epoch {epoch}  total={mean_loss:.4f}  {detail_str}  "
                f"lr_head={lr_head:.2e}  lr_unet={lr_unet:.2e}"
            )
            if tb_logger.is_initialized:
                tb_logger.writer.add_scalar("train/loss_total", mean_loss, epoch)
                tb_logger.writer.add_scalar("train/lr", lr_head, epoch)
                for k, v in epoch_loss_detail.items():
                    tb_logger.writer.add_scalar(f"train/loss_{k}", np.mean(v), epoch)
                # S-MTEA 专属日志
                if virtual_t is not None:
                    vt = torch.sigmoid(self.datc.virtual_t_logits).detach().cpu() * 999
                    tb_logger.writer.add_histogram("train/virtual_t", vt, epoch)
                    tb_logger.writer.add_scalar("train/temperature", self.datc.temperature.item(), epoch)
                    tb_logger.writer.add_scalar("train/effective_t_mean",
                                                np.mean(epoch_effective_t) if epoch_effective_t else 0, epoch)
                    # 记录每个虚拟锚点的位置
                    for k_idx in range(vt.shape[0]):
                        tb_logger.writer.add_scalar(f"train/virtual_t_anchor_{k_idx}", vt[k_idx].item(), epoch)
                # 按参数组梯度范数日志
                for name, norms in epoch_grad_norms.items():
                    if norms:
                        tb_logger.writer.add_scalar(f"grad_norm/{name}", np.mean(norms), epoch)

            self.lr_scheduler.step()

            if self.test_loaders:
                test_metrics = self._evaluate(self.test_loaders[0], split="test")
                # 构建日志字符串：RMSE/MSE 并排显示 norm | denorm
                _log_parts = []
                _skip_keys = {"RMSE_denorm", "MSE_denorm"}
                for k, v in test_metrics.items():
                    if k in _skip_keys:
                        continue
                    denorm_key = f"{k}_denorm"
                    if denorm_key in test_metrics:
                        dv = test_metrics[denorm_key]
                        if v is None:
                            _log_parts.append(f"{k}=N/A")
                        elif dv is None:
                            _log_parts.append(f"{k}={v:.4f}")
                        else:
                            _log_parts.append(f"{k}={v:.4f}(norm)|{dv:.4f}(denorm)")
                    else:
                        _log_parts.append(f"{k}={v:.4f}" if v is not None else f"{k}=N/A")
                logging.info("Test | " + "  ".join(_log_parts))
                if tb_logger.is_initialized:
                    tb_logger.log_dic(
                        {f"test/{k}": v for k, v in test_metrics.items() if v is not None},
                        global_step=epoch,
                    )
                self._save_eval(test_metrics, f"test_epoch{epoch:04d}")

                if test_metrics["PLCC"] > self.best_plcc:
                    self.best_plcc = test_metrics["PLCC"]
                    best_dir = os.path.join(self.out_dir_ckpt, "best")
                    if os.path.exists(best_dir):
                        shutil.rmtree(best_dir)
                    self.save_checkpoint("best")
                    logging.info(
                        f"Best PLCC updated: {self.best_plcc:.4f} at epoch {epoch}"
                    )

        logging.info(f"Training complete. Best test PLCC: {self.best_plcc:.4f}")

    # ------------------------------------------------------------------
    # 可视化辅助
    # ------------------------------------------------------------------

    @staticmethod
    def _vis_resize(tensor_chw, orig_sizes=None, idx=0):
        """将 [C,H,W] 可视化张量 resize 到原图尺寸。"""
        if orig_sizes is None:
            return tensor_chw
        oh = int(orig_sizes[idx][0].item())
        ow = int(orig_sizes[idx][1].item())
        return F.interpolate(
            tensor_chw.unsqueeze(0), size=(oh, ow),
            mode="bilinear", align_corners=False,
        ).squeeze(0)

    @staticmethod
    def _scalar_to_colormap(scalar_hw, cmap_name="viridis", normalize=True):
        """[H,W] 标量图 → [3,H,W] 伪彩色张量（matplotlib colormap）。"""
        arr = scalar_hw.numpy()
        if normalize:
            vmin, vmax = arr.min(), arr.max()
            if vmax - vmin > 1e-8:
                arr = (arr - vmin) / (vmax - vmin)
            else:
                arr = np.zeros_like(arr)
        arr = np.clip(arr, 0, 1)
        rgb = getattr(cm, cmap_name)(arr)[:, :, :3].astype("float32")
        return torch.from_numpy(rgb).permute(2, 0, 1)

    # ------------------------------------------------------------------
    # 评估
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _evaluate(self, data_loader: DataLoader, split: str = "val") -> dict:
        self._set_eval()

        vis_dir      = os.path.join(self.out_dir_vis, f"{split}_J")
        vis_dir_beta = os.path.join(self.out_dir_vis, f"{split}_beta")
        vis_dir_Binf = os.path.join(self.out_dir_vis, f"{split}_Binf")
        vis_dir_Bc   = os.path.join(self.out_dir_vis, f"{split}_Bc")
        vis_dir_T    = os.path.join(self.out_dir_vis, f"{split}_T")
        vis_dir_paper = os.path.join(self.out_dir_vis, f"{split}_paper")
        for d in [vis_dir, vis_dir_beta, vis_dir_Binf, vis_dir_Bc, vis_dir_T, vis_dir_paper]:
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d)

        all_pred, all_gt, all_names = [], [], []
        T_map_list, Binf_list = [], []
        T_min_list, T_max_list = [], []
        Binf_min_list, Binf_max_list = [], []
        beta_list, beta_min_list, beta_max_list, beta_std_list = [], [], [], []
        Bc_list = []
        alpha_list = []      # dt_align α 值，用于可解释性分析
        effective_t_list = []  # DATC 分析
        beta_mean_list = []    # DATC 分析
        saved_count = 0

        for batch in tqdm(data_loader, desc=f"Eval [{split}]"):
            image       = batch["imgs"]["u"].to(self.device)
            mos         = batch["mos"].cpu().numpy()
            depth       = batch["depth"].to(self.device) if "depth" in batch else None
            image_names = batch.get("image_name", [None] * image.shape[0])
            orig_sizes  = batch.get("orig_size", None)   # [B, 2] tensor or None

            with torch.cuda.amp.autocast():
                T_map_eval, Binf_map, depth_feat, J, depth_r, t_val_eval, sem_feat, img_w_eval, \
                    _, _, Bc_map_eval, beta_map_eval, _ = self._forward(image, depth)
                pred = self.iqa_head(
                    beta_map_eval, Binf_map, depth_feat=depth_feat, sem_feat=sem_feat,
                )
                pred = pred.cpu().numpy()

            # dt_align α 记录（sem_branch 可用时）
            if depth is not None:
                d_stat_eval = depth.float().mean(dim=[1, 2, 3])
                d_std_eval  = depth.float().std(dim=[1, 2, 3])
                dt_in_eval  = torch.stack([d_stat_eval, d_std_eval], dim=1)
                alpha_vals  = torch.sigmoid(
                    self.sem_branch.dt_align(dt_in_eval)
                ).squeeze(1).tolist()
                alpha_list.extend(alpha_vals)

            all_pred.append(pred)
            all_gt.append(mos)
            all_names.extend(list(image_names))
            T_map_list.append(T_map_eval.mean().item())
            Binf_list.append(Binf_map.mean().item())
            T_min_list.append(T_map_eval.min().item())
            T_max_list.append(T_map_eval.max().item())
            Binf_min_list.append(Binf_map.min().item())
            Binf_max_list.append(Binf_map.max().item())
            # β 统计（检测 collapse 和空间多样性）
            beta_list.append(beta_map_eval.mean().item())
            beta_min_list.append(beta_map_eval.min().item())
            beta_max_list.append(beta_map_eval.max().item())
            beta_std_list.append(beta_map_eval.std().item())
            # Bc 均值（散射贡献监控）
            Bc_list.append((Binf_map * (1.0 - T_map_eval)).mean().item())

            # DATC 分析数据收集
            if isinstance(t_val_eval, torch.Tensor):
                effective_t_list.extend(t_val_eval.cpu().numpy())
            beta_mean_list.extend(beta_map_eval.mean(dim=[1,2,3]).cpu().numpy())

            T_cpu       = T_map_eval.float().cpu()
            Binf_cpu    = Binf_map.float().cpu()
            beta_cpu    = beta_map_eval.float().cpu()
            J_cpu       = J.float().cpu() if J is not None else None
            depth_r_cpu = depth_r.float().cpu() if depth_r is not None else None
            for i in range(T_cpu.shape[0]):
                name = image_names[i] if image_names[i] else f"img_{saved_count:05d}.png"
                stem = os.path.splitext(os.path.basename(name))[0]

                # β_map：通道均值 → viridis 色图（normalize=True，β 无固定范围）→ resize
                beta_mean = beta_cpu[i].mean(0)                          # [H, W]
                beta_vis  = self._scalar_to_colormap(beta_mean, "viridis", normalize=True)
                beta_vis  = self._vis_resize(beta_vis, orig_sizes, i)
                save_image(beta_vis, os.path.join(vis_dir_beta, f"{stem}_beta.png"))

                # B∞_map：RGB min-max 对比度拉伸 → resize
                Binf_i = Binf_cpu[i]                                     # [3, H, W]
                bmin, bmax = Binf_i.min(), Binf_i.max()
                if bmax - bmin > 1e-8:
                    Binf_i = (Binf_i - bmin) / (bmax - bmin)
                Binf_vis = self._vis_resize(Binf_i.clamp(0, 1), orig_sizes, i)
                save_image(Binf_vis, os.path.join(vis_dir_Binf, f"{stem}_Binf.png"))

                # J：反解清晰图 → resize（仅有深度时存在）
                if J_cpu is not None:
                    j_save = J_cpu[i].clamp(0, 1)
                    j_save = self._vis_resize(j_save, orig_sizes, i)
                    save_image(j_save, os.path.join(vis_dir, f"{stem}_J.png"))

                # T（由 β+depth 推导）+ Bc：viridis/inferno 伪彩色图 → resize
                if depth_r_cpu is not None:
                    T_raw  = T_cpu[i]                                        # [3, H, W]
                    Bc_raw = Binf_cpu[i] * (1.0 - T_raw)                    # [3, H, W]

                    # T 图（derived）：viridis，normalize=False（T 本身在 [0,1]）
                    T_mean_hw = T_raw.mean(0)                                    # [H, W]
                    T_vis  = self._scalar_to_colormap(T_mean_hw, "viridis", normalize=False)
                    T_vis  = self._vis_resize(T_vis, orig_sizes, i)
                    save_image(T_vis, os.path.join(vis_dir_T, f"{stem}_T.png"))

                    # Bc 图：inferno，normalize=True（逐图归一化看空间变化）
                    Bc_mean = Bc_raw.mean(0)                                     # [H, W]
                    Bc_vis  = self._scalar_to_colormap(Bc_mean, "inferno", normalize=True)
                    Bc_vis  = self._vis_resize(Bc_vis, orig_sizes, i)
                    save_image(Bc_vis, os.path.join(vis_dir_Bc, f"{stem}_Bc.png"))

                # 论文级复合图（前 20 张）
                if saved_count < 20:
                    self._save_paper_vis(
                        image=image[i].float().cpu(),
                        beta_map=beta_cpu[i],
                        T_map=T_cpu[i], Binf_map=Binf_cpu[i],
                        J=J_cpu[i] if J_cpu is not None else None,
                        depth_r=depth_r_cpu[i] if depth_r_cpu is not None else None,
                        stem=stem, save_dir=vis_dir_paper,
                    )

                saved_count += 1

        logging.info(
            f"[{split}] β mean={np.mean(beta_list):.4f} "
            f"min={np.min(beta_min_list):.4f} max={np.max(beta_max_list):.4f} "
            f"std={np.mean(beta_std_list):.4f}"
            f" | T(derived) mean={np.mean(T_map_list):.4f} "
            f"min={np.min(T_min_list):.4f} max={np.max(T_max_list):.4f}"
            f" | Bc mean={np.mean(Bc_list):.4f}"
            f" | B∞ mean={np.mean(Binf_list):.4f} "
            f"min={np.min(Binf_min_list):.4f} max={np.max(Binf_max_list):.4f}"
            + (f" | α(dt_align) mean={np.mean(alpha_list):.4f} "
               f"min={np.min(alpha_list):.4f} max={np.max(alpha_list):.4f}"
               if alpha_list else "")
        )

        pred_arr = np.concatenate(all_pred)
        gt_arr   = np.concatenate(all_gt)

        # NaN/Inf 保护
        valid = np.isfinite(pred_arr) & np.isfinite(gt_arr)
        pred_arr, gt_arr = pred_arr[valid], gt_arr[valid]
        name_arr = np.array(all_names)[valid].tolist()

        if len(pred_arr) < 2:
            return {"PLCC": float("nan"), "SRCC": float("nan"),
                    "KRCC": float("nan"), "RMSE": float("nan"), "RMSE_denorm": float("nan"),
                    "MSE": float("nan"), "MSE_denorm": float("nan")}

        mos_range = [self.mos_min, self.mos_max]
        pred_list = pred_arr.tolist()
        gt_list   = gt_arr.tolist()

        tag = f"{split}_epoch{self.epoch:04d}"
        self._save_pred_csv(pred_list, gt_list, tag, name_list=name_arr)
        self._save_pred_xlsx(pred_list, gt_list, tag, name_list=name_arr)
        self._plot_scatter(pred_list,  gt_list, tag)

        # DATC 相关性分析
        if len(effective_t_list) > 0 and len(effective_t_list) == len(gt_list):
            effective_t_arr = np.array(effective_t_list)
            beta_mean_arr = np.array(beta_mean_list)
            gt_arr_corr = np.array(gt_list)

            # std=0（如 DATC 禁用时 t_val 全为常数 999）时跳过，避免 corrcoef 除零警告
            if effective_t_arr.std() > 1e-6:
                corr_t_mos = np.corrcoef(effective_t_arr, gt_arr_corr)[0, 1]
                corr_t_beta = np.corrcoef(effective_t_arr, beta_mean_arr)[0, 1]
                print(f"  [DATC 分析] effective_t vs MOS:  {corr_t_mos:+.4f} (期望负相关)")
                print(f"  [DATC 分析] effective_t vs beta: {corr_t_beta:+.4f} (期望正相关)")
                corr_file = os.path.join(self.out_dir_eval, f'datc_correlations_{tag}.txt')
                with open(corr_file, 'w', encoding='utf-8') as f:
                    f.write(f"effective_t vs MOS:  {corr_t_mos:+.4f}\n")
                    f.write(f"effective_t vs beta: {corr_t_beta:+.4f}\n")
            else:
                print(f"  [DATC 分析] effective_t 为常数（DATC 已禁用），跳过相关性计算")

        rmse_norm, rmse_denorm = get_RMSE(pred_arr, gt_arr, mos_range)
        mse_norm,  mse_denorm  = get_MSE(pred_arr,  gt_arr, mos_range)
        return {
            "PLCC":        get_PLCC(pred_list,  gt_list),
            "SRCC":        get_SROCC(pred_list, gt_list),
            "KRCC":        get_KROCC(pred_list, gt_list),
            "RMSE":        rmse_norm,
            "RMSE_denorm": rmse_denorm,
            "MSE":         mse_norm,
            "MSE_denorm":  mse_denorm,
        }

    def _save_eval(self, metrics: dict, tag: str):
        os.makedirs(self.out_dir_eval, exist_ok=True)
        path = os.path.join(self.out_dir_eval, f"eval_{tag}.txt")
        _paired_written = set()
        with open(path, "w") as f:
            for k, v in metrics.items():
                if k in _paired_written:
                    continue
                denorm_key = f"{k}_denorm"
                if denorm_key in metrics:
                    dv = metrics[denorm_key]
                    norm_str   = f"{v:.4f}"   if v  is not None else "N/A"
                    denorm_str = f"{dv:.4f}"  if dv is not None else "N/A"
                    f.write(f"{k} (norm): {norm_str:>8}  |  {k} (denorm): {denorm_str}\n")
                    _paired_written.add(denorm_key)
                else:
                    if v is None:
                        f.write(f"{k}: N/A\n")
                    else:
                        f.write(f"{k}: {v:.4f}\n")

    def _save_pred_csv(self, pred_list: list, gt_list: list, tag: str,
                       name_list: list = None) -> str:
        """保存预测/标签对到 CSV（3列：predict, label, image_name，无表头）"""
        os.makedirs(self.out_dir_eval, exist_ok=True)
        path = os.path.join(self.out_dir_eval, f"pred_gt_{tag}.csv")
        names = name_list if name_list is not None else [0] * len(pred_list)
        save_pred_label(path, pred_list, gt_list, names)
        return path

    def _save_pred_xlsx(self, pred_list: list, gt_list: list, tag: str,
                        name_list: list = None) -> str:
        """保存预测/标签对到 .xlsx（data sheet: image_name, GT, predict；metadata sheet: mos_min, mos_max）"""
        import pandas as pd
        os.makedirs(self.out_dir_eval, exist_ok=True)
        path = os.path.join(self.out_dir_eval, f"pred_gt_{tag}.xlsx")
        names = name_list if name_list is not None else [f"img_{i}" for i in range(len(pred_list))]

        with pd.ExcelWriter(path, engine='openpyxl') as writer:
            df = pd.DataFrame({"image_name": names, "GT": gt_list, "predict": pred_list})
            df.to_excel(writer, sheet_name='data', index=False, header=False)
            meta_df = pd.DataFrame({"key": ["mos_min", "mos_max"], "value": [self.mos_min, self.mos_max]})
            meta_df.to_excel(writer, sheet_name='metadata', index=False)
        return path

    def _plot_scatter(self, pred_list: list, gt_list: list, tag: str):
        """论文级散点图：seaborn lmplot + 空心圆点 + 红色回归线（ci=95）。"""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        import pandas as pd

        pred_arr = np.asarray(pred_list, dtype=float)
        gt_arr   = np.asarray(gt_list,   dtype=float)
        mask = np.isfinite(pred_arr) & np.isfinite(gt_arr)
        pred_arr, gt_arr = pred_arr[mask], gt_arr[mask]

        rng = np.random.default_rng(seed=0)
        gt_j = gt_arr + rng.uniform(-0.015, 0.015, size=len(gt_arr))
        df = pd.DataFrame({"label_j": gt_j, "predict": pred_arr})

        from matplotlib import font_manager as _fm
        _available = {f.name for f in _fm.fontManager.ttflist}
        _font = next((f for f in ["Times New Roman", "Noto Serif", "DejaVu Serif"] if f in _available), "DejaVu Serif")

        rc = {"font.family": [_font]}
        sns.set(context="notebook", style="ticks", font_scale=1.8, rc=rc)

        g = sns.lmplot(
            x="label_j", y="predict", data=df,
            fit_reg=False, legend=False,
            scatter_kws={"s": 60, "alpha": 0.6, "facecolor": "none",
                         "edgecolors": "steelblue", "linewidths": 1.5},
        )
        g.fig.set_size_inches(7, 7)
        ax = g.axes[0, 0]

        # 五参数 logistic 拟合曲线（与 PLCC 计算使用的 regression() 一致）
        from scipy.optimize import leastsq as _leastsq

        _curve_drawn = False
        _x_min, _x_max = pred_arr.min(), pred_arr.max()
        _x_range = _x_max - _x_min
        if _x_range > 1e-8 and len(pred_arr) >= 5:
            _x_norm = (pred_arr - _x_min) / _x_range

            def _f2(p, x):
                a1, a2, a3, a4, a5 = p
                z = np.clip(a2 * (x - a3), -500, 500)
                return a1 * (0.5 - 1.0 / (1.0 + np.exp(z))) + a4 * x + a5

            _p0 = np.array([1.0, 1.0, float(np.mean(_x_norm)), 0.1, 0.1])
            try:
                _res = _leastsq(
                    lambda p, x, y: _f2(p, x) - y, _p0,
                    args=(_x_norm, gt_arr), full_output=True,
                )
                _para, _ier = _res[0], _res[4]
                if _ier in (1, 2, 3, 4):
                    _pd = np.linspace(_x_min, _x_max, 300)
                    _pd_norm = (_pd - _x_min) / _x_range
                    _gd = _f2(_para, _pd_norm)
                    _valid = np.isfinite(_gd)
                    _gd, _pd = _gd[_valid], _pd[_valid]
                    _sidx = np.argsort(_gd)
                    ax.plot(_gd[_sidx], _pd[_sidx], color="#e05c5c", linewidth=2, zorder=3)
                    _curve_drawn = True
            except Exception:
                pass

        if not _curve_drawn:  # fallback：线性回归直线
            sns.regplot(
                x="label_j", y="predict", data=df,
                ci=95, color="#e05c5c", scatter=False,
                line_kws={"linewidth": 2}, ax=ax,
            )

        ax.plot([0, 1], [0, 1], color="gray", alpha=0.4, linewidth=1.5,
                linestyle="--", zorder=0)

        font_dict = dict(fontsize=20, family=_font)
        ax.set_xlabel("Label",   fontdict=font_dict, labelpad=6)
        ax.set_ylabel("Predict", fontdict=font_dict, labelpad=6)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.tick_params(labelsize=16)
        ax.grid(linestyle="--", alpha=0.5)
        g.fig.tight_layout(pad=0.5)

        os.makedirs(self.out_dir_eval, exist_ok=True)
        path = os.path.join(self.out_dir_eval, f"scatter_{tag}.png")
        g.fig.savefig(path, dpi=300)
        plt.close(g.fig)

    def _save_paper_vis(self, image, beta_map, T_map, Binf_map, J, depth_r,
                        stem: str, save_dir: str):
        """论文级 2×4 复合可视化图，带 colorbar 和参数统计。

        第一行：Input | Depth | β (viridis+colorbar) | B∞ (RGB 增强)
        第二行：J     | Bc (inferno+colorbar) | T derived (viridis+colorbar) | 参数统计
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager as _fm

        os.makedirs(save_dir, exist_ok=True)

        _available = {f.name for f in _fm.fontManager.ttflist}
        _font = next(
            (f for f in ["Times New Roman", "Noto Serif", "DejaVu Serif"]
             if f in _available),
            "DejaVu Serif",
        )

        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle(stem, fontsize=14, family=_font, y=0.98)

        def _to_np_rgb(t):
            """[3,H,W] float tensor → [H,W,3] numpy for imshow."""
            return t.clamp(0, 1).permute(1, 2, 0).numpy()

        # --- Row 1 ---
        # Input
        inp_rgb = (image + 1.0) / 2.0                                  # [3,H,W]
        axes[0, 0].imshow(_to_np_rgb(inp_rgb))
        axes[0, 0].set_title("Input", fontsize=12, family=_font)

        # Depth
        if depth_r is not None:
            d_np = depth_r.mean(0).numpy()                              # [H,W]
            im_d = axes[0, 1].imshow(d_np, cmap="gray")
            fig.colorbar(im_d, ax=axes[0, 1], fraction=0.046, pad=0.04)
        else:
            axes[0, 1].text(0.5, 0.5, "N/A", ha="center", va="center",
                            fontsize=16, transform=axes[0, 1].transAxes)
        axes[0, 1].set_title("Depth", fontsize=12, family=_font)

        # β（衰减系数，逐图 normalize 显示空间分布）
        beta_mean_np = beta_map.mean(0).numpy()                         # [H,W]
        im_b = axes[0, 2].imshow(beta_mean_np, cmap="viridis")          # normalize=auto
        fig.colorbar(im_b, ax=axes[0, 2], fraction=0.046, pad=0.04)
        axes[0, 2].set_title(r"$\beta$ (attenuation)", fontsize=12, family=_font)

        # B∞ (RGB contrast-stretched)
        Binf_i = Binf_map.clone()
        bmin, bmax = Binf_i.min(), Binf_i.max()
        if bmax - bmin > 1e-8:
            Binf_i = (Binf_i - bmin) / (bmax - bmin)
        axes[0, 3].imshow(_to_np_rgb(Binf_i.clamp(0, 1)))
        axes[0, 3].set_title(r"$B_\infty$", fontsize=12, family=_font)

        # --- Row 2 ---
        # J
        if J is not None:
            axes[1, 0].imshow(_to_np_rgb(J.clamp(0, 1)))
        else:
            axes[1, 0].text(0.5, 0.5, "N/A", ha="center", va="center",
                            fontsize=16, transform=axes[1, 0].transAxes)
        axes[1, 0].set_title("J (dehazed)", fontsize=12, family=_font)

        # Col 1: Bc（散射贡献），无条件（Bc = B∞*(1-T) 不依赖 depth_r）
        Bc_map_vis = Binf_map * (1.0 - T_map)
        Bc_mean = Bc_map_vis.mean(0).numpy()
        im_bc = axes[1, 1].imshow(Bc_mean, cmap="inferno")
        fig.colorbar(im_bc, ax=axes[1, 1], fraction=0.046, pad=0.04)
        axes[1, 1].set_title("Bc (scatter)", fontsize=12, family=_font)

        # Col 2: T derived（由 β+depth 推导，viridis，T ∈ [0,1]）
        T_mean_np = T_map.mean(0).numpy()
        im_t = axes[1, 2].imshow(T_mean_np, cmap="viridis", vmin=0, vmax=1)
        fig.colorbar(im_t, ax=axes[1, 2], fraction=0.046, pad=0.04)
        axes[1, 2].set_title("T (from β+depth)", fontsize=12, family=_font)

        # 参数统计面板
        axes[1, 3].axis("off")
        beta_rgb = beta_map.mean(dim=[1, 2])                            # [3]
        Binf_rgb = Binf_map.mean(dim=[1, 2])                            # [3]
        stats_text = (
            f"β mean:\n"
            f"  R={beta_rgb[0]:.3f}\n"
            f"  G={beta_rgb[1]:.3f}\n"
            f"  B={beta_rgb[2]:.3f}\n\n"
            f"$B_\\infty$ mean:\n"
            f"  R={Binf_rgb[0]:.3f}\n"
            f"  G={Binf_rgb[1]:.3f}\n"
            f"  B={Binf_rgb[2]:.3f}"
        )
        axes[1, 3].text(
            0.1, 0.9, stats_text, fontsize=13, family="monospace",
            verticalalignment="top", transform=axes[1, 3].transAxes,
        )
        axes[1, 3].set_title("Stats", fontsize=12, family=_font)

        # 关闭所有子图的坐标轴
        for ax_row in axes:
            for ax in ax_row:
                ax.set_xticks([])
                ax.set_yticks([])

        fig.tight_layout(pad=1.0, rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(save_dir, f"{stem}_paper.png"), dpi=200)
        plt.close(fig)

    # ------------------------------------------------------------------
    # 保存 / 加载
    # ------------------------------------------------------------------

    def save_checkpoint(self, name: str, save_unet: bool = True):
        ckpt_dir = os.path.join(self.out_dir_ckpt, name)
        os.makedirs(ckpt_dir, exist_ok=True)

        state = {
            "trainer": {
                "epoch":          self.epoch,
                "effective_iter": self.effective_iter,
                "best_plcc":      self.best_plcc,
            },
            "iqa_head":        self.iqa_head.state_dict(),
            "jaffe_heads":     self.jaffe_heads.state_dict(),
            "depth_tokenizer": self.depth_tokenizer.state_dict(),
            "depth_proj":      self.depth_proj.state_dict(),
            "depth_attn_q":    self.depth_attn_q.data,
            "sem_branch":      self.sem_branch.state_dict(),
            "datc":            self.datc.state_dict(),
            "vae_decoder":     self.model.vae.decoder.state_dict(),
        }

        if save_unet:
            free_bytes = shutil.disk_usage(ckpt_dir).free
            if free_bytes < 2 * 1024 ** 3:
                logging.warning(
                    f"Disk space low ({free_bytes / 1024**3:.1f} GB free), "
                    f"skipping unet weights to avoid crash."
                )
            else:
                state["unet"] = self.model.unet.state_dict()

        torch.save(state, os.path.join(ckpt_dir, "checkpoint.pth"))
        logging.info(f"Checkpoint saved: {ckpt_dir}/checkpoint.pth")

    def load_checkpoint(self, ckpt_dir: str):
        # 兼容：如果传入的是文件路径（以 .pth 结尾），自动取其所在目录
        if ckpt_dir.endswith(".pth") and os.path.isfile(ckpt_dir):
            ckpt_dir = os.path.dirname(ckpt_dir)
        ckpt_path = os.path.join(ckpt_dir, "checkpoint.pth")
        if not os.path.exists(ckpt_path):
            logging.warning(f"checkpoint.pth not found in {ckpt_dir}, skipped")
            return

        state = torch.load(ckpt_path, map_location=self.device)

        def _load(module, key, strict=True):
            if key in state:
                result = module.load_state_dict(state[key], strict=strict)
                if not strict and (result.missing_keys or result.unexpected_keys):
                    logging.warning(
                        f"[strict=False] {key}: "
                        f"missing={result.missing_keys}, unexpected={result.unexpected_keys}"
                    )
            else:
                logging.warning(f"Key '{key}' not found in checkpoint, skipped")

        _load(self.iqa_head,          "iqa_head")
        _load(self.jaffe_heads,       "jaffe_heads", strict=False)
        _load(self.depth_tokenizer,   "depth_tokenizer")
        _load(self.depth_proj,        "depth_proj")
        if "depth_attn_q" in state:
            with torch.no_grad():
                self.depth_attn_q.copy_(state["depth_attn_q"])
        else:
            logging.warning("'depth_attn_q' not found in checkpoint, skipped")
        _load(self.datc,              "datc", strict=False)
        _load(self.sem_branch,        "sem_branch", strict=False)
        if "unet" in state:
            _load(self.model.unet,    "unet")
        else:
            logging.warning("'unet' not found in checkpoint (may have been skipped due to disk space)")
        _load(self.model.vae.decoder, "vae_decoder")

        if "trainer" in state:
            self.epoch          = state["trainer"]["epoch"] + 1
            self.effective_iter = state["trainer"]["effective_iter"]
            self.best_plcc      = state["trainer"]["best_plcc"]
        else:
            logging.warning("'trainer' state not found in checkpoint")

        logging.info(
            f"Checkpoint loaded from: {ckpt_path}  "
            f"(resume from epoch {self.epoch})"
        )
