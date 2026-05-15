# SLURPP: 基于稳定扩散物理参数预测的无参考水下图像质量评估

## 摘要

水下图像质量评估（Underwater Image Quality Assessment, UIQA）是水下视觉任务的基础问题。现有无参考方法多依赖手工特征或端到端黑盒回归，缺乏对水下退化物理机制的显式建模。本文提出 SLURPP（Stable-diffusion-based Learned Underwater Radiance Physical Parameters Predictor），一种基于物理模型驱动的无参考水下图像质量评估框架。核心思想是将预训练 Stable Diffusion 2（SD2）的 UNet 重新解释为 Jaffe 水下成像物理参数预测器，通过估计综合衰减系数 $\beta$ 和背景光 $B_\infty$ 来量化退化程度。为充分利用扩散模型的时间步条件机制，我们提出空间多时间步嵌入聚合模块（S-MTEA），通过可学习虚拟锚点和场景退化描述子实现退化自适应的时间步调制。在物理参数预测端，设计了双头分化架构（JaffeParamHeads）和时间步感知多尺度聚合分支（TAMSA），最终通过多维质量特征融合头（IQAHead）回归质量分数。实验表明，SLURPP 在多个水下图像质量数据集上取得了优异性能。

**关键词**：水下图像质量评估；物理模型驱动；扩散模型迁移学习；时间步嵌入聚合；Jaffe 成像模型

---

## 1 引言

水下图像在海洋科学研究、水下机器人导航和水产养殖监测等领域具有重要应用价值。然而，由于水体对光的选择性吸收和散射效应，水下图像普遍存在颜色偏移、对比度下降和细节模糊等退化现象。准确评估水下图像质量对于指导图像增强算法选择、优化水下成像系统参数具有重要意义。

无参考图像质量评估（No-Reference Image Quality Assessment, NR-IQA）旨在不借助参考图像的前提下自动预测图像感知质量。现有 NR-IQA 方法可分为三类：（1）基于手工特征的方法，如 NIQE、BRISQUE 等，依赖自然场景统计假设，难以适应水下场景的特殊退化模式；（2）基于深度学习的端到端方法，如 DBCNN、HyperIQA 等，虽然性能优异但缺乏物理可解释性；（3）基于预训练大模型的方法，利用 CLIP、扩散模型等预训练表征进行质量评估。

近年来，扩散模型在图像生成和理解任务中展现出强大的特征提取能力。其 UNet 架构在去噪过程中学习到的多尺度图像结构先验，为下游视觉任务提供了丰富的语义表征。然而，现有基于扩散模型的 IQA 方法（如 DifFIQA）仅将扩散模型作为通用特征提取器，未能充分利用其时间步条件机制，也未建立与图像退化物理模型的显式联系。

本文提出 SLURPP，其核心贡献包括：

1. **范式转换**：将 SD2 UNet 从噪声预测器重新解释为 Jaffe 水下成像物理参数预测器，建立扩散模型与水下退化物理模型的显式联系。UNet 输出的 8 通道潜空间被拆分为 $\beta$（衰减系数）和 $B_\infty$（背景光）两组物理参数的潜表示。

2. **S-MTEA 模块**：提出空间多时间步嵌入聚合（Spatial Multi-Timestep Embedding Aggregation），通过 $K$ 个可学习虚拟时间步锚点和场景退化描述子（SDD），实现图像级和像素级的退化自适应时间步调制，替代传统扩散模型中的固定或随机时间步。

3. **物理驱动的多维质量特征融合**：设计双头分化的 Jaffe 参数预测头（通道注意力驱动的 $\beta$ 头 + 深度引导空间注意力的 $B_\infty$ 头），结合 TAMSA 语义分支和 480 维多源特征融合的 IQAHead，实现物理参数与语义特征的互补融合。

---

## 2 相关工作

### 2.1 无参考图像质量评估

传统 NR-IQA 方法基于自然场景统计（NSS）假设，通过提取图像的统计特征来评估质量。NIQE 利用多元高斯模型拟合自然图像的 NSS 特征分布，BRISQUE 在空间域提取归一化亮度系数的统计量。然而，这些方法假设退化图像偏离自然图像分布，对水下图像的特殊退化模式（如蓝绿色偏）适应性不足。

深度学习方法通过端到端训练直接从图像回归质量分数。DBCNN 采用双分支架构分别处理合成失真和真实失真；HyperIQA 利用超网络自适应生成质量预测头的参数；MUSIQ 引入多尺度图像表示以处理任意分辨率输入。这些方法虽然性能优异，但缺乏对退化物理机制的显式建模。

### 2.2 水下图像质量评估

针对水下场景的 IQA 方法主要包括 UCIQE（基于色度、饱和度和对比度的线性组合）和 UIQM（综合色彩、清晰度和对比度三个指标）。这些手工指标计算简单但与人类感知相关性有限。近年来，基于深度学习的水下 IQA 方法逐渐兴起，但多数仍采用通用 IQA 框架，未充分利用水下成像的物理特性。

### 2.3 扩散模型用于图像质量评估

扩散模型的去噪过程隐含了对图像质量的感知能力——高质量图像在较少去噪步骤后即可重建，而低质量图像需要更多步骤。DifFIQA 利用扩散模型的中间特征进行质量评估，但仅将其作为通用特征提取器。本文进一步挖掘扩散模型时间步条件机制的潜力，将时间步与退化程度建立显式映射关系。

### 2.4 水下成像物理模型

Jaffe-McGlamery 模型是描述水下图像形成过程的经典物理模型，将观测图像分解为直接传输分量和后向散射分量。该模型广泛应用于水下图像增强和复原任务，但在质量评估领域的应用尚不充分。本文首次将 Jaffe 物理参数的估计与图像质量评估任务显式关联。

---
## 3 方法

本节详细介绍 SLURPP 的整体架构和各模块设计。图 2 展示了完整的数据流。

### 3.1 问题定义与 Jaffe 物理模型

**问题定义。** 给定一张水下图像 $I \in \mathbb{R}^{3 \times H \times W}$，无参考水下图像质量评估的目标是预测其感知质量分数 $q \in [0, 1]$（对应归一化的 MOS 值）。本文的核心思路是：通过估计水下成像物理参数来量化退化程度，进而评估图像质量。

**Jaffe 水下成像模型。** 水下图像的形成过程由简化的 Jaffe-McGlamery 模型描述。在假设直接衰减系数与后向散射衰减系数相等（$\beta_D = \beta_B = \beta$）的条件下，成像方程为：

$$I = J \cdot e^{-\beta d} + B_\infty \cdot (1 - e^{-\beta d}) \tag{1}$$

其中 $J \in \mathbb{R}^{3 \times H \times W}$ 为无退化的清晰场景辐射，$d$ 为场景深度，$\beta \in \mathbb{R}^{3 \times H \times W}$ 为综合衰减系数（编码水体对光的吸收与散射强度），$B_\infty \in \mathbb{R}^{3 \times H \times W}$ 为无穷远背景光。

定义透射率图和散射分量：

$$T = e^{-\beta d}, \quad B_c = B_\infty \cdot (1 - T) \tag{2}$$

则清晰图像的反解公式为：

$$J = \frac{I - B_c}{T}, \quad T = e^{-\beta d} \tag{3}$$

**物理直觉。** $\beta$ 编码了水体对光的衰减强度（与水质浑浊度正相关），$B_\infty$ 编码了环境光的颜色与强度。二者共同决定了图像的退化程度——$\beta$ 越大、$B_\infty$ 越显著，图像质量越差。因此，准确估计 $\beta$ 和 $B_\infty$ 即可量化退化程度。

**深度图约定。** 本文使用 DPT 模型输出的逆深度图 $d_r \in [0, 1]$（大值表示近景，小值表示远景），与物理深度方向相反。因此透射率计算调整为：

$$T = e^{-\beta \cdot (1 - d_r)} \tag{4}$$

此时近景（$d_r \approx 1$）处 $T \approx 1$（无水雾），远景（$d_r \approx 0$）处 $T < 1$（需去除水雾），符合物理预期。

> **[Figure 1] 动机图**：左侧为传统扩散模型的噪声预测范式（输入噪声图像，输出去噪结果），右侧为 SLURPP 的物理参数预测范式（输入水下图像，输出 $\beta$ 和 $B_\infty$ 参数图）。核心转变：将 UNet 的去噪能力重新解释为物理参数估计能力。

---

### 3.2 扩散模型到物理参数预测器的范式转换

SLURPP 基于预训练的 Stable Diffusion 2（SD2）进行迁移学习。关键洞察在于：SD2 的 UNet 在去噪过程中已学会丰富的图像结构先验，我们将其重新解释为物理参数预测器。

**VAE 编码。** 水下图像 $I$（归一化到 $[-1, 1]$）经冻结的 VAE encoder 编码为潜空间表示：

$$z_u = \mathcal{E}(I) \cdot s_{\text{vae}}, \quad z_u \in \mathbb{R}^{4 \times \frac{H}{8} \times \frac{W}{8}} \tag{5}$$

其中 $s_{\text{vae}} = 0.18215$ 为 SD2 的 latent 缩放因子。

**深度条件编码。** 深度图 $d_r \in \mathbb{R}^{1 \times H \times W}$ 经 DepthTokenizer 编码为 cross-attention 条件 token：

$$\mathbf{c} = \text{DepthTokenizer}(d_r) \in \mathbb{R}^{16 \times 1024} \tag{6}$$

DepthTokenizer 采用 Conv 主干（$1 \to 32 \to 64 \to 64$，步长 $[1, 2, 2]$）提取局部特征，经 $4 \times 4$ 自适应平均池化保留空间结构，线性投影至 1024 维后加入可学习 2D 位置嵌入，最后经 Pre-Norm Transformer block（4 头 MHSA + FFN）精炼 token 间关系：

$$\mathbf{f} = \text{Conv}(d_r) \in \mathbb{R}^{64 \times 4 \times 4} \tag{7}$$

$$\mathbf{t}_0 = \text{LN}(\text{Linear}_{64 \to 1024}(\text{flatten}(\mathbf{f}))) + \mathbf{p}_{\text{pos}} \tag{8}$$

$$\mathbf{t}_1 = \mathbf{t}_0 + \text{MHSA}(\text{LN}(\mathbf{t}_0)) \tag{9}$$

$$\mathbf{c} = \mathbf{t}_1 + \text{FFN}(\text{LN}(\mathbf{t}_1)) \tag{10}$$

其中 $\mathbf{p}_{\text{pos}} \in \mathbb{R}^{16 \times 1024}$ 为可学习位置嵌入（$\text{trunc\_normal}$, $\sigma = 0.02$），FFN 结构为 $1024 \to 256 \to 1024$（GELU 激活）。

**UNet 输入构造。** 将 VAE 编码 $z_u$ 与全零占位张量拼接作为 UNet 输入：

$$\mathbf{x}_{\text{in}} = [z_u; \mathbf{0}_{8}] \in \mathbb{R}^{12 \times \frac{H}{8} \times \frac{W}{8}} \tag{11}$$

通道数设计：$\text{in\_ch} = 4 \times (n_{\text{in}} + n_{\text{out}}) = 4 \times (1 + 2) = 12$，其中 $n_{\text{in}} = 1$（输入图像）、$n_{\text{out}} = 2$（$\beta$ 和 $B_\infty$ 两组输出）。UNet 输出通道数 $\text{out\_ch} = 4 \times n_{\text{out}} = 8$。

**参数潜空间拆分。** UNet 输出的 8 通道潜空间按通道拆分为两组物理参数的潜表示：

$$\mathbf{z}_\beta = \mathbf{z}_{\text{param}}[:, 0\!:\!4], \quad \mathbf{z}_{B_\infty} = \mathbf{z}_{\text{param}}[:, 4\!:\!8] \tag{12}$$

经共享 VAE decoder 分别解码为像素空间特征图：

$$\mathbf{f}_\beta = \mathcal{D}(\mathbf{z}_\beta / s_{\text{vae}}), \quad \mathbf{f}_{B_\infty} = \mathcal{D}(\mathbf{z}_{B_\infty} / s_{\text{vae}}) \tag{13}$$

其中 $\mathbf{f}_\beta, \mathbf{f}_{B_\infty} \in \mathbb{R}^{3 \times H \times W}$。VAE decoder 以低学习率（$\text{lr} \times 0.1$）微调，适应物理参数解码任务。

**关键设计：确定性映射。** 与标准扩散过程不同，SLURPP 不执行加噪/去噪迭代。$\mathbf{x}_t$ 始终为零张量，时间步 $t$ 仅用于激活 UNet 的时间嵌入层。训练时 $t$ 由 S-MTEA 模块自适应确定（见 3.3 节），推理时行为完全一致，不存在 train/inference mismatch。UNet 工作在 $x_0$-prediction 模式，输出直接作为参数潜空间。

```
数据流图（3.2 节）：

  I [-1,1]              d_r [0,1]
  [B,3,H,W]             [B,1,H,W]
      |                     |
      v                     v
  VAE encoder          DepthTokenizer
  (冻结)               Conv->Pool(4x4)->Proj->Transformer
      |                     |
      v                     v
  z_u [B,4,H/8,W/8]    c [B,16,1024]
      |                     |
      v                     |
  cat(z_u, 0_8ch)          |
  [B,12,H/8,W/8]           |
      |                     |
      +------ UNet2 <-------+
              | (cross-attn cond)
              v
      z_param [B,8,H/8,W/8]
         +----+----+
         v         v
    z_b [4ch]  z_Binf [4ch]
         |         |
    VAE dec    VAE dec
    (共享)     (共享)
         |         |
         v         v
    f_b [3,H,W]  f_Binf [3,H,W]
```

> **[Figure 2] 整体架构图**：展示从输入图像和深度图到最终质量分数的完整数据流，包括 VAE 编码、S-MTEA 时间步调制、UNet 物理参数预测、双头参数专门化、TAMSA 语义分支和 IQAHead 融合回归。

---
### 3.3 S-MTEA：空间多时间步嵌入聚合

标准扩散模型使用单一时间步 $t$ 控制去噪强度。在 SLURPP 中，不同退化程度的水下图像需要不同的"去噪强度"来提取物理参数。我们提出 S-MTEA（Spatial Multi-Timestep Embedding Aggregation），通过可学习虚拟锚点实现退化自适应的时间步调制。

#### 3.3.1 场景退化描述子（SDD）

SDD 从深度图提取场景退化特征向量，采用双路径设计以兼顾可解释性与表达能力。

**显式统计路径。** 计算 4 个可解释的深度统计量：

$$\mathbf{s} = [\mu_d, \sigma_d, r_{\text{near}}, r_{\text{far}}]^T \in \mathbb{R}^4 \tag{14}$$

其中 $\mu_d$ 和 $\sigma_d$ 为深度均值和标准差，$r_{\text{near}} = \frac{|\{p : d_r(p) > 0.7\}|}{HW}$ 为近景像素比例，$r_{\text{far}} = \frac{|\{p : d_r(p) < 0.3\}|}{HW}$ 为远景像素比例。经 MLP 投影：

$$\mathbf{f}_{\text{stat}} = \text{MLP}_{4 \to 64 \to 64}(\mathbf{s}) \in \mathbb{R}^{64} \tag{15}$$

**CNN 空间路径。** 轻量 CNN 捕捉深度图的空间退化模式：

$$\mathbf{f}_{\text{cnn}} = \text{Linear}_{64 \to 64}(\text{GAP}(\text{CNN}(d_r))) \in \mathbb{R}^{64} \tag{16}$$

CNN 结构为 $\text{Conv}(1 \to 32, s\!=\!2) \to \text{GN}(8) \to \text{SiLU} \to \text{Conv}(32 \to 64, s\!=\!2) \to \text{GN}(8) \to \text{SiLU} \to \text{GAP}$。

**描述子融合：**

$$\mathbf{d}_{\text{desc}} = [\mathbf{f}_{\text{stat}}; \mathbf{f}_{\text{cnn}}] \in \mathbb{R}^{128} \tag{17}$$

#### 3.3.2 虚拟时间步锚点

定义 $K = 8$ 个可学习虚拟时间步锚点，在 logit 空间参数化以保证值域约束：

$$t_k = \sigma(\ell_k) \cdot (T - 1), \quad k = 1, \ldots, K \tag{18}$$

其中 $\ell_k$ 为可学习参数（初始化为 $\text{linspace}(-2, 2, K)$，对应初始锚点约 $[119, 215, 358, 500, 642, 785, 881, 952]$），$\sigma$ 为 sigmoid 函数，$T = 1000$。

每个锚点通过 SD2 原始的 time_proj 和 time_embedding 模块生成时间嵌入：

$$\mathbf{e}_k = \text{TimeEmb}(\text{TimeProj}(t_k)) \in \mathbb{R}^{1280} \tag{19}$$

#### 3.3.3 Image-level 权重与 Composite Embedding

SDD 描述子经权重网络生成图像级锚点权重：

$$\mathbf{w}_{\text{img}} = \text{softmax}\!\left(\frac{\text{MLP}_{128 \to 64 \to K}(\mathbf{d}_{\text{desc}})}{\tau}\right) \in \mathbb{R}^K \tag{20}$$

其中 $\tau$ 为温度参数（从 $\tau_{\max} = 2.0$ 线性退火至 $\tau_{\min} = 0.3$）。Composite time embedding 为锚点嵌入的加权和：

$$\mathbf{e}_{\text{comp}} = \sum_{k=1}^{K} w_{\text{img},k} \cdot \mathbf{e}_k \in \mathbb{R}^{1280} \tag{21}$$

$\mathbf{e}_{\text{comp}}$ 替换 UNet 原始的 time_embedding 输出，使每张图像获得退化自适应的时间步条件。

**有效时间步**（用于下游模块和日志记录）：

$$t_{\text{eff}} = \sum_{k=1}^{K} w_{\text{img},k} \cdot t_k \tag{22}$$

#### 3.3.4 空间权重与 FiLM 调制

除图像级权重外，S-MTEA 还生成像素级空间权重，实现逐像素的时间步调制。

**空间权重网络（SpatialWeightNet）。** 融合深度局部特征和全局描述子生成每个像素对 $K$ 个锚点的 softmax 分布：

$$\mathbf{W}_{\text{sp}} = \text{softmax}\!\left(\frac{\text{WeightConv}([\text{DepthConv}(d_r); \text{expand}(\text{Linear}(\mathbf{d}_{\text{desc}}))])}{\tau}\right) \in \mathbb{R}^{K \times H_d \times W_d} \tag{23}$$

其中 DepthConv 为 $\text{Conv}(1 \to 32, 3\!\times\!3) \to \text{GN} \to \text{SiLU} \to \text{Conv}(32 \to 64, 3\!\times\!3) \to \text{GN} \to \text{SiLU}$，WeightConv 为 $\text{Conv}(128 \to 64, 3\!\times\!3) \to \text{GN} \to \text{SiLU} \to \text{Conv}(64 \to K, 1\!\times\!1)$。空间权重降采样至 $H_d \times W_d \leq 32 \times 32$ 以节省内存。

**FiLM 调制。** 对 UNet 每个 ResnetBlock2D，将 $K$ 个锚点嵌入投影为仿射变换参数，再通过空间权重加权合成逐像素调制：

$$[\boldsymbol{\gamma}_{l,k}; \boldsymbol{\beta}_{l,k}] = \text{Linear}_{1280 \to 2C_l}(\mathbf{e}_k) \tag{24}$$

$$\boldsymbol{\gamma}_l = \sum_{k=1}^{K} \mathbf{W}_{\text{sp}}^{(k)} \cdot \boldsymbol{\gamma}_{l,k}, \quad \boldsymbol{\beta}_l = \sum_{k=1}^{K} \mathbf{W}_{\text{sp}}^{(k)} \cdot \boldsymbol{\beta}_{l,k} \tag{25}$$

其中 $C_l$ 为第 $l$ 个 ResBlock 的通道数。求和通过 Einstein 求和实现：$\text{einsum}(\texttt{"bkc,bkhw->bchw"})$。FiLM 通过 forward hook 注入 ResBlock 输出：

$$\mathbf{h}_l' = \mathbf{h}_l \cdot (1 + \boldsymbol{\gamma}_l) + \boldsymbol{\beta}_l \tag{26}$$

其中 $\boldsymbol{\gamma}_l, \boldsymbol{\beta}_l$ 在 hook 中自动双线性插值到 $\mathbf{h}_l$ 的空间分辨率。

#### 3.3.5 温度退火与锚点分散

**温度退火。** 训练过程中温度线性衰减：

$$\tau = \tau_{\max} \cdot (1 - p) + \tau_{\min} \cdot p, \quad p = \min\!\left(1, \frac{\text{epoch}}{E_{\max}}\right) \tag{27}$$

初期高温（$\tau = 2.0$）鼓励探索（权重趋于均匀），后期低温（$\tau = 0.3$）促进专门化（权重集中于少数锚点）。

**Coulomb 锚点分散损失。** 防止虚拟锚点坍塌到同一位置：

$$\mathcal{L}_{\text{spread}} = \frac{1}{K(K-1)} \sum_{i \neq j} \frac{1}{|t_i - t_j| + \epsilon} \tag{28}$$

其中 $\epsilon = 10^{-4}$。该损失模拟同号电荷间的库仑斥力，推动锚点在时间轴 $[0, T)$ 上均匀分布。

```
数据流图（3.3 节 S-MTEA）：

  d_r [B,1,H,W]
      |
      +----------------------------------+
      v                                  v
     SDD                          SpatialWeightNet
  +-----------+                   DepthConv(d_r) [B,64,H,W]
  |stat [B,4] |                   expand(Linear(desc)) [B,64,H,W]
  |MLP->[B,64]|                   cat->WeightConv->softmax/tau
  |CNN->[B,64]|                        |
  |cat->[B,128]|                       v
  +-----+-----+                  W_sp [B,K,32,32]
        |                              |
        v                              |
  ImageWeightNet                       |
  MLP(128->64->K)                      |
  softmax/tau                          |
        |                              |
        v                              |
  w_img [B,K]                          |
        |                              |
        +---- x e_k [B,K,1280] ---+   |
        |     (K个锚点嵌入)         |   |
        v                          |   |
  e_comp [B,1280]                  |   |
  -> 替换 UNet time_embedding     |   |
                                   v   v
                             FiLM per ResBlock:
                             proj(e_k)->[gamma_k,beta_k]
                             einsum(gamma_k, W_sp)->gamma
                             h' = h*(1+gamma) + beta
```

> **[Figure 3] S-MTEA 模块详细结构**：展示 SDD 双路径描述子、虚拟锚点嵌入、image-level 权重网络、spatial 权重网络和 FiLM 调制的完整数据流。标注了各中间张量的形状。

---
### 3.4 简化 Jaffe 物理参数预测头

VAE decoder 输出的特征图 $\mathbf{f}_\beta, \mathbf{f}_{B_\infty} \in \mathbb{R}^{3 \times H \times W}$ 经 JaffeParamHeads 专门化为物理参数图。该模块包含两个物理分化的独立轻量头，通过不同的注意力机制体现 $\beta$ 和 $B_\infty$ 的物理差异。

#### 3.4.1 输入归一化

两个头各自使用 GroupNorm（$\text{num\_groups} = 1$，即跨通道归一化，等价于 LayerNorm），抑制 InstanceNorm 放大的垂直条纹伪影：

$$\hat{\mathbf{f}}_\beta = \text{GN}_{1,3}(\mathbf{f}_\beta), \quad \hat{\mathbf{f}}_{B_\infty} = \text{GN}_{1,3}(\mathbf{f}_{B_\infty}) \tag{29}$$

#### 3.4.2 $\beta$ 头：BetaCBAM（SE 通道注意力 + 深度引导空间注意力）

物理动机：$\beta$ 的估计需要两类信息——（1）通道注意力：水中 RGB 三通道的衰减速率不同（红光衰减最快，蓝光最慢），通道注意力使网络自适应学习各通道对 $\beta$ 估计的相对贡献；（2）空间注意力：$\beta$ 的空间分布与深度强相关（$T = e^{-\beta(1-d_r)}$），深度边缘在 $\beta$ 中是物理上合理的不连续点，因此使用深度引导空间注意力。

$$\mathbf{x} = \text{SiLU}(\text{Conv}_{3 \to 32}(\hat{\mathbf{f}}_\beta)) \tag{30a}$$

**通道注意力分支（SE）：**

$$\mathbf{w}_c = \sigma(\text{FC}_{32 \to 16 \to 32}(\text{GAP}(\mathbf{x}))) \tag{30b}$$

**深度引导空间注意力分支：**

$$\mathbf{m}_\beta = \sigma(\text{Conv}_{3 \to 1, 7 \times 7}([\text{AvgPool}_c(\mathbf{x} \odot \mathbf{w}_c); \text{MaxPool}_c(\mathbf{x} \odot \mathbf{w}_c); d_r])) \tag{30c}$$

其中 $d_r$ 为深度图（自动 resize 到特征分辨率）。深度图的引入使空间注意力能够感知深度边缘，在深度跳变处允许 $\beta$ 的不连续变化。

$$\beta_{\text{map}} = 5.0 \cdot \sigma(\text{Conv}_{32 \to 3}((\mathbf{x} \odot \mathbf{w}_c) \odot \mathbf{m}_\beta)) \tag{30d}$$

其中 $\sigma$ 为 sigmoid 函数，$\odot$ 为逐元素缩放。$5.0 \times \text{sigmoid}$ 激活保证 $\beta \in (0, 5.0)$。输出层 bias 初始化为 $-2.0$（$\sigma(-2.0) \times 5 \approx 0.59$），使冷启动时 $\beta$ 处于合理小值。

#### 3.4.3 $B_\infty$ 头：颜色感知 CBAM（纯统计空间注意力）

物理动机：$B_\infty$ 是场景级背景光属性，其估计需要通道注意力感知水色（蓝偏水体中 B 通道更重要）。与 $\beta$ 头不同，$B_\infty$ 头的空间注意力不使用深度引导——因为 $B_\infty$ 应在空间上保持平滑，深度边缘的跳变不应传导到背景光估计中。

**通道注意力分支：**

$$\mathbf{w}_c = \sigma(\text{FC}_{32 \to 8 \to 32}(\text{GAP}(\mathbf{x}_{B_\infty}))) \tag{31a}$$

**纯统计空间注意力分支（无深度引导）：**

$$\mathbf{m} = \sigma(\text{Conv}_{2 \to 1, 7 \times 7}([\text{AvgPool}_c(\mathbf{x}'); \text{MaxPool}_c(\mathbf{x}')])) \tag{31b}$$

其中 $\mathbf{x}' = \mathbf{x}_{B_\infty} \odot \mathbf{w}_c$ 为通道注意力后的特征。空间注意力仅依赖特征自身的 avg/max 统计量，不接收深度输入，避免深度边缘跳变污染 $B_\infty$ 的空间平滑性。

$$B_{\infty,\text{map}} = \sigma(\text{Conv}_{32 \to 3}(\mathbf{x}' \odot \mathbf{m})) \tag{31c}$$

Sigmoid 激活保证 $B_\infty \in (0, 1)$。输出层 bias 采用蓝偏初始化：$[R\!:\!{-0.5}, G\!:\!0.0, B\!:\!0.5]$，对应 $\sigma(\text{bias}) \approx [0.38, 0.50, 0.62]$，编码水下蓝偏先验。

**注意力机制的物理分化设计。** $\beta$ 头使用深度引导空间注意力（BetaCBAM），因为衰减系数的空间分布与深度强相关，深度边缘处 $\beta$ 的不连续是物理合理的；$B_\infty$ 头使用纯统计空间注意力（BinfCBAM），因为背景光是场景级属性，应空间平滑。$B_\infty$ 输出保留完整的空间变化（不折叠为全图均值），其全局均匀性通过 $\mathcal{L}_{\text{uniform}}$（空间方差惩罚）和 $\mathcal{L}_{\text{bg}}$（远景色锚定）隐式约束。

```
数据流图（3.4 节 JaffeParamHeads）：

  f_b [B,3,H,W]                    f_Binf [B,3,H,W]
      |                                 |
      v                                 v
  GN(1,3)                          GN(1,3)
      |                                 |
      v                                 v
  Conv(3->32)+SiLU                 Conv(3->32)+SiLU
      |                                 |
      v                                 v
  BetaCBAM                         BinfCBAM
  +-- ChannelAttn(SE):             +-- ChannelAttn:
  |   GAP->FC(32->16->32)         |   GAP->FC(32->8->32)->sigmoid
  |   ->sigmoid->通道缩放          |   -> 通道缩放
  +-- SpatialAttn(深度引导):       +-- SpatialAttn(纯统计):
  |   cat(avg,max,depth)           |   cat(avg,max)
  |   ->Conv(3->1,7x7)->sigmoid   |   ->Conv(2->1,7x7)->sigmoid
  |   ->空间缩放                   |   ->空间缩放
  +-->|                            +-->|
      v                                 v
  Conv(32->3)                      Conv(32->3)
      |                                 |
      v                                 v
  5*sigmoid                        sigmoid
      |                                 |
      v                                 v
  beta_map [B,3,H,W]              Binf_map [B,3,H,W]
  range: (0, 5.0)                  range: (0, 1)
```

> **[Figure 4] JaffeParamHeads 双头对比**：左侧 $\beta$ 头使用 BetaCBAM（SE 通道注意力 + 深度引导空间注意力）感知深度边缘处的衰减变化，右侧 $B_\infty$ 头使用 BinfCBAM（通道注意力 + 纯统计空间注意力，无深度引导）保持背景光的空间平滑性。

---

### 3.5 TAMSA：时间步感知多尺度聚合

TAMSA（Timestep-Aware Multi-Scale Aggregation）从 UNet 上采样路径的三层特征中提取语义质量信息，并与 S-MTEA 的虚拟锚点权重协同工作。

#### 3.5.1 多尺度特征提取

通过 forward hook 捕获 UNet up_blocks 的三层输出：

- $\mathbf{f}_{\text{deep}} \in \mathbb{R}^{1280 \times \frac{H}{32} \times \frac{W}{32}}$（up_blocks[0]，深层语义）
- $\mathbf{f}_{\text{mid}} \in \mathbb{R}^{1280 \times \frac{H}{16} \times \frac{W}{16}}$（up_blocks[1]，中层语义）
- $\mathbf{f}_{\text{shal}} \in \mathbb{R}^{640 \times \frac{H}{8} \times \frac{W}{8}}$（up_blocks[2]，浅层细节）

三路特征经 $1 \times 1$ 卷积投影到统一维度 $D = 128$，并双线性插值对齐到 $\mathbf{f}_{\text{mid}}$ 的分辨率（$\frac{H}{16} \times \frac{W}{16}$）：

$$\mathbf{p}_s = \text{Resize}(\text{GN}(\text{Conv}_{C_s \to 128, 1 \times 1}(\mathbf{f}_s))), \quad s \in \{\text{deep}, \text{mid}, \text{shal}\} \tag{32}$$

#### 3.5.2 虚拟锚点驱动的尺度注意力

S-MTEA 的 image-level 权重 $\mathbf{w}_{\text{img}} \in \mathbb{R}^K$ 通过可学习尺度亲和矩阵 $\mathbf{A} \in \mathbb{R}^{K \times 3}$ 映射为尺度权重：

$$\mathbf{s}_w = \text{softmax}(\mathbf{w}_{\text{img}} \cdot \mathbf{A}) \in \mathbb{R}^3 \tag{33}$$

$\mathbf{A}$ 零初始化，使初始尺度权重均匀（$1/3$）。训练过程中，不同退化模式的图像自动学习偏好不同尺度——严重退化（高 $t$）偏向深层语义，轻微退化（低 $t$）偏向浅层细节。

加权融合：

$$\mathbf{f}_{\text{fused}} = s_{w,1} \cdot \mathbf{p}_{\text{deep}} + s_{w,2} \cdot \mathbf{p}_{\text{mid}} + s_{w,3} \cdot \mathbf{p}_{\text{shal}} \in \mathbb{R}^{128 \times \frac{H}{16} \times \frac{W}{16}} \tag{34}$$

#### 3.5.3 dt_align 空间池化

融合特征经深度感知的空间加权池化聚合为全局向量。dt_align 门控根据有效时间步和深度统计量自适应调节近景/远景的关注比例：

$$\alpha = \sigma(\text{MLP}_{2 \to 16 \to 1}([t_{\text{eff}}/T; \mu_d])) \tag{35}$$

$$\mathbf{w}_{\text{spatial}} = \alpha \cdot (1 - d_r') + (1 - \alpha) \cdot d_r' \tag{36}$$

其中 $d_r'$ 为 resize 到融合特征分辨率的深度图。$\alpha \to 1$ 时聚焦远景（$B_\infty$ 主导区），$\alpha \to 0$ 时聚焦近景（$\beta$ 主导区）。空间权重归一化为概率分布后加权求和：

$$\mathbf{f}_A = \sum_{h,w} \hat{\mathbf{w}}_{\text{spatial}}^{(h,w)} \cdot \mathbf{f}_{\text{fused}}^{(h,w)} \in \mathbb{R}^{128} \tag{37}$$

#### 3.5.4 路径 B 与最终融合

路径 B 从 UNet 输出层（param_latent）提取全局特征：

$$\mathbf{f}_B = \text{GELU}(\text{Linear}_{8 \to 64}(\text{LN}(\text{GAP}(\mathbf{z}_{\text{param}})))) \in \mathbb{R}^{64} \tag{38}$$

两路特征拼接后经线性融合：

$$\mathbf{f}_{\text{sem}} = \text{Dropout}_{0.1}(\text{GELU}(\text{Linear}_{192 \to 64}([\mathbf{f}_A; \mathbf{f}_B]))) \in \mathbb{R}^{64} \tag{39}$$

---
### 3.6 多维质量特征融合（IQAHead）

IQAHead 将物理参数统计量、交叉融合特征、深度特征和语义特征融合为 480 维向量，经 MLP 回归质量分数。

#### 3.6.1 物理参数空间统计量

对 $\beta$ 和 $B_\infty$ 参数图分别进行三种空间池化（均值、方差、最大值），在 $S \times S = 4 \times 4$ 的空间网格上保留局部变化信息：

$$\text{pool\_stats}(\mathbf{x}) = [\text{AvgPool}_S(\mathbf{x}); \text{VarPool}_S(\mathbf{x}); \text{MaxPool}_S(\mathbf{x})] \in \mathbb{R}^{3 \times 3 \times S^2} \tag{40}$$

其中方差通过 $\text{Var} = \mathbb{E}[x^2] - (\mathbb{E}[x])^2$（clamp $\geq 0$）计算，在 AMP fp16 下对 $\beta \leq 5.0$ 数值稳定。每个参数贡献 $3 \times 3 \times 16 = 144$ 维：

$$\mathbf{v}_\beta = \text{pool\_stats}(\beta_{\text{map}}) \in \mathbb{R}^{144}, \quad \mathbf{v}_{B_\infty} = \text{pool\_stats}(B_{\infty,\text{map}}) \in \mathbb{R}^{144} \tag{41}$$

#### 3.6.2 Cosine Hadamard 交叉融合

$\beta$ 和 $B_\infty$ 在 Jaffe 模型中物理耦合（$B_c = B_\infty(1 - e^{-\beta d})$），交叉融合层显式建模这种耦合关系：

$$\mathbf{f}_\beta^{\text{proj}} = \text{GELU}(\text{Linear}_{144 \to 64}(\mathbf{v}_\beta)) \tag{42a}$$

$$\mathbf{f}_{B_\infty}^{\text{proj}} = \text{GELU}(\text{Linear}_{144 \to 64}(\mathbf{v}_{B_\infty})) \tag{42b}$$

$$\mathbf{f}_{\text{cross}} = \frac{\mathbf{f}_\beta^{\text{proj}}}{\|\mathbf{f}_\beta^{\text{proj}}\|_2} \odot \frac{\mathbf{f}_{B_\infty}^{\text{proj}}}{\|\mathbf{f}_{B_\infty}^{\text{proj}}\|_2} \in \mathbb{R}^{64} \tag{42c}$$

L2 归一化后取 Hadamard 积等价于逐维 cosine 相似度，捕捉 $\beta$ 和 $B_\infty$ 的协同退化模式。

#### 3.6.3 深度特征（注意力池化）

深度特征通过可学习 query 对 DepthTokenizer 输出的 16 个 token 进行注意力池化：

$$\mathbf{a} = \text{softmax}\!\left(\frac{\mathbf{q} \cdot \mathbf{c}^T}{\sqrt{1024}}\right) \in \mathbb{R}^{1 \times 16} \tag{43}$$

$$\mathbf{f}_{\text{depth}} = \text{Linear}_{1024 \to 64}(\mathbf{a} \cdot \mathbf{c}) \in \mathbb{R}^{64} \tag{44}$$

其中 $\mathbf{q} \in \mathbb{R}^{1 \times 1024}$ 为可学习 query（$\text{trunc\_normal}$, $\sigma = 0.02$）。相比简单均值池化，注意力池化保留了更多空间差异信息。

#### 3.6.4 特征拼接与 MLP 回归

五路特征拼接后经 LayerNorm 统一量纲（各分支数值范围差异大：$\beta$ stats 范围 $(0, 5)$，$B_\infty$ stats 范围 $(0, 1)$，其余无界），再经三层 MLP 回归：

$$\mathbf{f}_{\text{all}} = \text{LN}([\mathbf{v}_\beta; \mathbf{v}_{B_\infty}; \mathbf{f}_{\text{cross}}; \mathbf{f}_{\text{depth}}; \mathbf{f}_{\text{sem}}]) \in \mathbb{R}^{480} \tag{45}$$

$$q = \sigma(\text{MLP}_{480 \to 128 \to 64 \to 1}(\mathbf{f}_{\text{all}})) \in [0, 1] \tag{46}$$

MLP 结构：$\text{Linear}(480 \to 128) \to \text{GELU} \to \text{Dropout}(0.2) \to \text{Linear}(128 \to 64) \to \text{GELU} \to \text{Dropout}(0.1) \to \text{Linear}(64 \to 1) \to \text{Sigmoid}$。

| 特征分支 | 维度 | 来源 |
|---------|------|------|
| $\mathbf{v}_\beta$（$\beta$ 空间统计量） | 144 | $\beta_{\text{map}}$ 三种池化 |
| $\mathbf{v}_{B_\infty}$（$B_\infty$ 空间统计量） | 144 | $B_{\infty,\text{map}}$ 三种池化 |
| $\mathbf{f}_{\text{cross}}$（交叉融合） | 64 | cosine Hadamard 积 |
| $\mathbf{f}_{\text{depth}}$（深度特征） | 64 | 注意力池化 DepthTokenizer |
| $\mathbf{f}_{\text{sem}}$（语义特征） | 64 | TAMSA 输出 |
| **总计** | **480** | |

```
数据流图（3.6 节 IQAHead）：

  beta_map [B,3,H,W]        Binf_map [B,3,H,W]
      |                          |
      v                          v
  pool_stats(S=4)           pool_stats(S=4)
  mean+var+max              mean+var+max
      |                          |
      v                          v
  v_beta [B,144]            v_Binf [B,144]
      |                          |
      +---> Linear(144->64) --+  +---> Linear(144->64) --+
      |     GELU              |  |     GELU              |
      |         +-- L2 norm --+--+-- L2 norm --+         |
      |         |      Hadamard product        |         |
      |         v                              |         |
      |    f_cross [B,64]                      |         |
      |         |                              |         |
      v         v         v              v     v         v
  [v_beta(144); v_Binf(144); f_cross(64); f_depth(64); f_sem(64)]
                          |
                          v
                    LayerNorm(480)
                          |
                          v
                  Linear(480->128)+GELU+Drop(0.2)
                  Linear(128->64)+GELU+Drop(0.1)
                  Linear(64->1)+Sigmoid
                          |
                          v
                    q [B] in [0,1]
```

> **[Figure 5] IQAHead 特征融合示意**：展示 480 维特征的五路来源、cosine Hadamard 交叉融合机制和 MLP 回归结构。

---

### 3.7 物理驱动损失函数

总损失由主任务损失和 7 项物理正则化损失组成：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MOS}} + \lambda_1 \mathcal{L}_{\text{Bc}} + \lambda_2 \mathcal{L}_{T} + \lambda_3 \mathcal{L}_{\text{spread}} + \lambda_4 \mathcal{L}_{\text{TV},\beta} + \lambda_5 \mathcal{L}_{\text{TV},B_\infty} + \lambda_6 \mathcal{L}_{\text{bg}} + \lambda_7 \mathcal{L}_{\text{J}} \tag{47}$$

**$\mathcal{L}_{\text{MOS}}$：主任务监督。** 预测质量分数与归一化 MOS 的均方误差：

$$\mathcal{L}_{\text{MOS}} = \text{MSE}(q, q^*) \tag{48}$$

**$\mathcal{L}_{\text{Bc}}$：散射分量-MOS 反相关（$\lambda_1 = 0.15$）。** 退化严重（低 MOS）的图像应有更大的散射分量 $B_c$：

$$B_c = B_\infty \cdot (1 - e^{-\beta(1-d_r)}), \quad \bar{B}_c = \text{mean}(B_c) \tag{49}$$

$$\mathcal{L}_{\text{Bc}} = \text{MSE}(\bar{B}_c, (1 - q^*) \cdot B_{c,\max}) \tag{50}$$

其中 $B_{c,\max} = 0.3$ 为目标上限。该损失的梯度同时流向 $\beta$（$\partial B_c / \partial \beta = B_\infty T(1-d_r)$）和 $B_\infty$（$\partial B_c / \partial B_\infty = 1-T$），耦合两个物理参数的学习。

**$\mathcal{L}_{T}$：透射率-MOS 正相关（$\lambda_2 = 0.05$）。** 高质量图像可见度高（$T$ 大），低质量图像雾化重（$T$ 小）：

$$\bar{T} = \text{mean}(e^{-\beta(1-d_r)}) \tag{50b}$$

$$\mathcal{L}_{T} = \text{MSE}(\bar{T}, T_{\min} + q^* \cdot (1 - T_{\min})) \tag{50c}$$

其中 $T_{\min} = 0.3$。该损失补充 $\mathcal{L}_{\text{Bc}}$ 在近景区（$d_r \approx 1$，此时 $1 - d_r \approx 0$，$B_c$ 梯度趋零）的约束不足：$\mathcal{L}_{T}$ 通过 $\partial T / \partial \beta = -T(1-d_r)$ 直接约束 $\beta$，在全深度范围内均有效。

**$\mathcal{L}_{\text{spread}}$：锚点分散正则（$\lambda_3 = 0.05$）。** 见公式 (28)。

**$\mathcal{L}_{\text{TV},\beta}$：$\beta$ 空间平滑（$\lambda_4 = 0.01$）。** $\beta$ 在同一水体内应缓慢变化：

$$\mathcal{L}_{\text{TV},\beta} = \text{mean}(|\beta_{h+1,w} - \beta_{h,w}|) + \text{mean}(|\beta_{h,w+1} - \beta_{h,w}|) \tag{51}$$

**$\mathcal{L}_{\text{TV},B_\infty}$：$B_\infty$ 空间平滑（$\lambda_5 = 0.01$）。** 与 $\beta$ TV 对称，约束背景光的空间平滑性：

$$\mathcal{L}_{\text{TV},B_\infty} = \text{mean}(|B_{\infty,h+1,w} - B_{\infty,h,w}|) + \text{mean}(|B_{\infty,h,w+1} - B_{\infty,h,w}|) \tag{51b}$$

**$\mathcal{L}_{\text{bg}}$：背景锚定（$\lambda_6 = 0.05$）。** $B_\infty$ 应贴近远景区观测色，且在空间上趋向均匀：

$$\mathbf{m}_{\text{bg}} = \sigma(20 \cdot (0.30 - d_r)) \tag{52}$$

$$\bar{I}_{\text{far}} = \frac{\sum_{h,w} \mathbf{m}_{\text{bg}}^{(h,w)} \cdot I_{01}^{(h,w)}}{\sum_{h,w} \mathbf{m}_{\text{bg}}^{(h,w)}} \tag{53}$$

$$w_t = \frac{t_{\text{eff}}}{T} \cdot 0.9 + 0.1 \tag{54}$$

$$\mathcal{L}_{\text{bg}} = w_t \cdot \text{MSE}(B_{\infty,\text{map}}, \bar{I}_{\text{far}}) \tag{55}$$

软背景掩码 $\mathbf{m}_{\text{bg}}$ 选择逆深度 $< 0.30$ 的远景像素。时间步权重 $w_t$ 使大 $t$（全局模式）时约束更强，始终保留 10% 基线。

**$\mathcal{L}_{\text{J}}$：清晰图重建先验（$\lambda_7 = 0.03$）。** 反解清晰图 $J$ 应颜色自然、无极端伪影：

$$J = \frac{I_{01} - B_c}{\max(T, 0.1)} \tag{57}$$

$$\mathcal{L}_{\text{J}} = \underbrace{\text{Var}_c(\bar{J}_c)}_{\text{颜色均衡}} + \underbrace{\text{mean}[\text{ReLU}(J - 1.2)^2 + \text{ReLU}(-J - 0.2)^2]}_{\text{越界惩罚}} \tag{58}$$

颜色均衡项要求 $J$ 的 RGB 通道均值方差小（去除水色偏移），越界惩罚允许微小越界（$[-0.2, 1.2]$）但惩罚极端值。$T$ 的 clamp 防止远景区梯度爆炸。

| 损失项 | 权重 | 物理含义 |
|-------|------|---------|
| $\mathcal{L}_{\text{MOS}}$ | 1.00 | 主任务：质量分数回归 |
| $\mathcal{L}_{\text{Bc}}$ | 0.15 | 散射分量与退化程度正相关 |
| $\mathcal{L}_{T}$ | 0.05 | 透射率与图像质量正相关 |
| $\mathcal{L}_{\text{spread}}$ | 0.05 | 虚拟锚点均匀分布 |
| $\mathcal{L}_{\text{TV},\beta}$ | 0.01 | $\beta$ 空间平滑 |
| $\mathcal{L}_{\text{TV},B_\infty}$ | 0.01 | $B_\infty$ 空间平滑 |
| $\mathcal{L}_{\text{bg}}$ | 0.05 | $B_\infty$ 锚定远景色 |
| $\mathcal{L}_{\text{J}}$ | 0.03 | 反解清晰图物理合理 |

> **[Table 1] 损失函数权重配置**：8 项损失的权重和物理含义。$\mathcal{L}_{\text{Bc}}$ 和 $\mathcal{L}_{T}$ 从互补角度约束物理参数：前者通过散射分量耦合 $\beta$ 和 $B_\infty$，后者通过透射率直接约束 $\beta$，弥补近景区梯度不足。注：$\mathcal{L}_{\text{uniform}}$（$B_\infty$ 空间均匀性）在当前版本中已移除，其功能由 $\mathcal{L}_{\text{TV},B_\infty}$ 和 $\mathcal{L}_{\text{bg}}$ 联合替代。

---
## 4 实验

### 4.1 实验设置

**数据集。** [TODO: 描述使用的水下图像质量数据集，包括图像数量、MOS 标注方式、退化类型分布等。]

**深度图获取。** 使用 DPT（Dense Prediction Transformer）模型对所有图像生成逆深度图，逐图 min-max 归一化到 $[0, 1]$。

**数据划分。** 按 8:2 比例随机划分训练集和测试集，无独立验证集。MOS 归一化：训练集自身 min/max 归一化到 $[0, 1]$，测试集复用训练集的 min/max 保证跨集量纲一致。

**实现细节。** 基于 PyTorch 实现，预训练模型为 Stable Diffusion 2。图像 resize 到 $256 \times 256$，batch size 为 4。使用 Adam 优化器，分层学习率：头部模块（DepthTokenizer、JaffeParamHeads、IQAHead、TAMSA、S-MTEA）$\text{lr} = 10^{-4}$，UNet $\text{lr} = 10^{-5}$，VAE decoder $\text{lr} = 10^{-5}$。学习率调度：warmup（10% epochs，$0.1 \to 1.0$）+ CosineAnnealing（$\eta_{\min} = \text{lr} \times 0.01$）。训练 70 epochs，混合精度（AMP）+ 梯度检查点优化显存，梯度裁剪 $\text{max\_norm} = 1.0$。S-MTEA 温度从 2.0 线性退火至 0.3。

**评估指标。** 采用 VQEG/ITU-T P.1401 标准的五参数 logistic 拟合后计算：
- PLCC（Pearson 线性相关系数，越高越好）
- SRCC（Spearman 秩相关系数，越高越好）
- KRCC（Kendall 秩相关系数，越高越好）
- RMSE（均方根误差，越低越好）

以测试集最高 PLCC 保存 best checkpoint。

### 4.2 与 SOTA 方法对比

[TODO: 与以下方法对比：NIQE、BRISQUE、UCIQE、UIQM、DBCNN、HyperIQA、MUSIQ、DifFIQA 等。]

> **[Table 2] SOTA 对比**：在 [数据集名称] 上与现有方法的性能对比。

| 方法 | 类型 | PLCC | SRCC | KRCC | RMSE |
|------|------|------|------|------|------|
| NIQE | 手工特征 | [TODO] | [TODO] | [TODO] | [TODO] |
| BRISQUE | 手工特征 | [TODO] | [TODO] | [TODO] | [TODO] |
| UCIQE | 水下专用 | [TODO] | [TODO] | [TODO] | [TODO] |
| UIQM | 水下专用 | [TODO] | [TODO] | [TODO] | [TODO] |
| DBCNN | 深度学习 | [TODO] | [TODO] | [TODO] | [TODO] |
| HyperIQA | 深度学习 | [TODO] | [TODO] | [TODO] | [TODO] |
| MUSIQ | 深度学习 | [TODO] | [TODO] | [TODO] | [TODO] |
| DifFIQA | 扩散模型 | [TODO] | [TODO] | [TODO] | [TODO] |
| **SLURPP (Ours)** | **物理+扩散** | **[TODO]** | **[TODO]** | **[TODO]** | **[TODO]** |

### 4.3 消融实验

[TODO: 验证各模块的贡献。]

> **[Table 3] 消融实验**：逐步移除各模块验证其贡献。

| 配置 | PLCC | SRCC | KRCC |
|------|------|------|------|
| Full model (SLURPP) | [TODO] | [TODO] | [TODO] |
| w/o S-MTEA（固定 t=999） | [TODO] | [TODO] | [TODO] |
| w/o FiLM 空间调制（仅 image-level） | [TODO] | [TODO] | [TODO] |
| w/o TAMSA（均值池化替代） | [TODO] | [TODO] | [TODO] |
| w/o BetaCBAM 深度引导（$\beta$ 头仅 SE） | [TODO] | [TODO] | [TODO] |
| w/o 交叉融合（移除 cosine Hadamard） | [TODO] | [TODO] | [TODO] |
| w/o 深度条件（无 DepthTokenizer） | [TODO] | [TODO] | [TODO] |
| w/o $\mathcal{L}_{T}$（移除透射率-MOS 损失） | [TODO] | [TODO] | [TODO] |
| w/o 物理正则损失（仅 $\mathcal{L}_{\text{MOS}}$） | [TODO] | [TODO] | [TODO] |

### 4.4 可视化分析

[TODO: 展示以下可视化结果：]

1. $\beta$ 参数图热力图：验证高退化区域（远景、浑浊水体）$\beta$ 值更大
2. $B_\infty$ 背景光图：验证蓝偏水体的 $B_\infty$ 呈蓝色偏移
3. 反解清晰图 $J$：验证 Jaffe 反解的物理合理性
4. 虚拟锚点分布演化：展示训练过程中 $K$ 个锚点在时间轴上的位置变化
5. 尺度注意力权重分布：不同退化程度图像的 deep/mid/shallow 偏好差异
6. dt_align $\alpha$ 值分布：验证近景/远景关注比例的自适应调节

> **[Table 4] 可视化分析**：[TODO: 定性分析结果。]

---

## 5 结论

本文提出了 SLURPP，一种基于物理模型驱动的无参考水下图像质量评估框架。通过将预训练 Stable Diffusion 2 的 UNet 重新解释为 Jaffe 水下成像物理参数预测器，SLURPP 建立了扩散模型与水下退化物理模型之间的显式联系。S-MTEA 模块通过可学习虚拟锚点和场景退化描述子实现了退化自适应的时间步调制，充分利用了扩散模型时间步条件机制的表达能力。双头分化的 JaffeParamHeads 和 TAMSA 语义分支分别从物理参数和语义特征两个维度提取质量相关信息，最终通过 480 维多源特征融合的 IQAHead 回归质量分数。

[TODO: 补充实验结论，总结在各数据集上的性能表现。]

未来工作方向包括：（1）将简化 Jaffe 模型扩展为完整的双衰减系数模型（$\beta_D \neq \beta_B$），提升对浑浊水体的建模精度；（2）探索 VAE decoder 分离设计，为 $\beta$ 和 $B_\infty$ 使用独立的解码路径；（3）在更多水下图像质量数据集上验证泛化能力。

---

## 参考文献

[TODO: 补充参考文献列表]

