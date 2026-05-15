""""""
"""
No-reference underwater image quality assessment training entry.

用法示例：
  # 使用 YAML 注册表中的数据集
  python train.py --dataset MYDATA

  # 使用自定义 YAML 注册表
  python train.py --dataset MYDATA --datasets_config /path/to/my_registry.yaml

  # 叠加训练参数
  python train.py --dataset MYDATA --num_epochs 60 --batch_size 8

  # 使用 SLURPP 微调后的 UNet 权重作为特征提取器
  python train.py --dataset MYDATA \\
      --pretrained_model_path /path/to/stable-diffusion-2 \\
      --slurpp_unet_ckpt /path/to/slurpp_output/checkpoint/best/unet
"""

import argparse
import os
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
CODE_DIR = ROOT_DIR / "slurpp"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train NR-IQA on underwater images using SD2 feature transfer"
    )

    # ---------- 数据集注册表 ----------
    _default_cfg = os.path.join(ROOT_DIR, "datasets_config.yaml")
    parser.add_argument(
        "--datasets_config", type=str, default=_default_cfg,
        help="数据集路径注册表 YAML 文件（默认：脚本同目录下的 datasets_config.yaml）",
    )
    parser.add_argument(
        "--dataset", type=str, default="MYDATA",
        help="数据集名称，需在 --datasets_config 指定的 YAML 中定义",
    )

    # ---------- 模型参数 ----------
    parser.add_argument(
        "--pretrained_model_path", type=str, default="stabilityai/stable-diffusion-2",
        help="预训练模型名称或本地路径（如 stabilityai/stable-diffusion-2）",
    )
    parser.add_argument(
        "--slurpp_unet_ckpt", type=str, default=None,
        help="（可选）SLURPP 微调后的 UNet 权重目录，用于替换基础模型 UNet",
    )

    # ---------- 训练参数 ----------
    parser.add_argument("--image_size",  type=int,   default=256,  help="图像尺寸（默认 256）")
    parser.add_argument("--batch_size",  type=int,   default=4,    help="批次大小（默认 4）")
    parser.add_argument("--num_epochs",  type=int,   default=50,   help="训练轮数（默认 50）")
    parser.add_argument("--lr",          type=float, default=1e-4, help="学习率（默认 1e-4）")
    parser.add_argument("--num_workers", type=int,   default=4,    help="数据加载线程数（默认 4）")
    parser.add_argument("--seed",        type=int,   default=3407,   help="随机种子（默认 3407）")
    parser.add_argument(
        "--iqa_head_spatial_size", type=int, default=4,
        help="IQAHead 中 AdaptiveAvgPool 的空间尺寸（默认 4）",
    )

    # ---------- 恢复训练 ----------
    parser.add_argument( "--resume_ckpt", type=str, default=None,)

    parser.add_argument("--no_augment", action="store_true", help="关闭训练数据增强")
    parser.add_argument("--no_cuda", action="store_true", help="不使用 GPU")
    parser.add_argument(
        "--gpu", type=int, default=0,
        help="使用的 GPU 编号（默认 0）；--no_cuda 时忽略",
    )

    # ---------- 损失权重 ----------
    parser.add_argument("--w_smooth_Binf",     type=float, default=0.05,  help="B∞ TV 空间平滑权重（默认 0.05，增强平滑约束）")
    parser.add_argument("--w_smooth_beta",     type=float, default=0.01,  help="β TV 空间平滑权重（防止β条纹传导到T，默认 0.01）")
    parser.add_argument("--w_bg_anchor",       type=float, default=0.05,  help="背景锚定损失权重（默认 0.05）")
    parser.add_argument("--w_Bc_mos",          type=float, default=0.15,  help="Bc-MOS 反相关损失权重（默认 0.15）")
    parser.add_argument("--w_T_mos",           type=float, default=0.05,  help="T-MOS 正相关损失权重（默认 0.05）")
    parser.add_argument("--Bc_max_target",     type=float, default=0.2,   help="Bc 振幅目标上限（默认 0.2，降低以防止 B∞ 过大导致 J 黑色区域）")
    parser.add_argument("--vae_decoder_lr_ratio", type=float, default=0.1, help="VAE decoder 学习率相对 lr 的比例（默认 0.1）")
    parser.add_argument("--w_J_prior",         type=float, default=0.0,   help="J 重建先验损失权重（默认 0.0，颜色均衡先验在浑浊水体不成立，已禁用）")
    parser.add_argument("--w_rank",            type=float, default=0.05,  help="排序损失权重（默认 0.05，原0.5过大导致小batch梯度方差大）")
    parser.add_argument("--w_beta_order",      type=float, default=0.05,  help="β 通道顺序约束损失权重（默认 0.05）")

    # ---------- S-MTEA 参数 ----------
    parser.add_argument("--K_max",     type=int,   default=8,    help="虚拟时间步锚点数（默认 8）")
    parser.add_argument("--temp_max",  type=float, default=2.0,  help="softmax 温度初始值（默认 2.0）")
    parser.add_argument("--temp_min",  type=float, default=0.3,  help="softmax 温度最终值（默认 0.3）")
    parser.add_argument("--w_anchor_spread", type=float, default=0.05, help="锚点分散正则权重（默认 0.05）")
    return parser.parse_args()


def main():
    args = parse_args()

    import logging
    import yaml
    from datetime import datetime

    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    from slurpp.slurpp_pipeline import SlurppPipeline
    from src.util.logging_util import tb_logger
    from datasets.UR_iqa_dataloader import UnderwaterIQADataset, read_mos_range
    from src.trainer.iqa_trainer import IQATrainer

    # -------------------- 加载数据集路径（YAML 注册表） --------------------
    with open(args.datasets_config, "r", encoding="utf-8") as f:
        registry = yaml.safe_load(f)
    if args.dataset not in registry:
        raise ValueError(
            f"数据集 '{args.dataset}' 不在注册表中。\n"
            f"可用数据集：{list(registry.keys())}\n"
            f"注册表文件：{args.datasets_config}"
        )
    reg = registry[args.dataset]
    image_dir  = reg["image_dir"]
    depth_dir  = reg.get("depth_dir")   # 可选，无则 None
    train_xlsx = reg["train_xlsx"]
    test_xlsx  = reg.get("test_xlsx")   # 可选，无则 None
    output_dir = reg["output_dir"]

    # -------------------- 随机种子 --------------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random as _random
    _random.seed(args.seed)

    # -------------------- 设备 --------------------
    cuda_avail = torch.cuda.is_available() and not args.no_cuda
    device = torch.device(f"cuda:{args.gpu}" if cuda_avail else "cpu")

    # -------------------- 输出目录 --------------------
    job_name = f"iqa_{datetime.now().strftime('%m%d_%H%M%S')}"
    out_dir_run  = os.path.join(output_dir, job_name)
    out_dir_ckpt = os.path.join(out_dir_run, "checkpoint")
    out_dir_eval = os.path.join(out_dir_run, "evaluation")
    out_dir_vis  = os.path.join(out_dir_run, "visualization")
    out_dir_tb   = os.path.join(out_dir_run, "tensorboard")
    for d in [out_dir_ckpt, out_dir_eval, out_dir_vis, out_dir_tb]:
        os.makedirs(d, exist_ok=True)

    # -------------------- 日志 --------------------
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(out_dir_run, "train.log")),
        ],
    )
    tb_logger.set_dir(out_dir_tb)

    logging.info(f"Output dir: {out_dir_run}")
    logging.info(f"Device: {device}")

    logging.info(f"Dataset: {args.dataset}  (registry: {args.datasets_config})")

    # -------------------- 数据集划分 --------------------
    assert train_xlsx, "注册表中缺少 train_xlsx 字段"
    # test_xlsx 可为 None（不做测试集评估）

    # -------------------- 全局 MOS 归一化基准 --------------------
    # 用 train + test 两文件的合集极值，保证归一化尺度统一（不依赖子集划分结果）
    mos_min_global, mos_max_global = read_mos_range(train_xlsx, test_xlsx)
    logging.info(
        f"Global MOS range (train+test): [{mos_min_global:.4f}, {mos_max_global:.4f}]"
    )

    # -------------------- DataLoader --------------------
    def make_dataset(xlsx_path, augment=False):
        return UnderwaterIQADataset(
            image_dir=image_dir,
            xlsx_path=xlsx_path,
            image_size=args.image_size,
            depth_dir=depth_dir,
            mos_min=mos_min_global,
            mos_max=mos_max_global,
            augment=augment,
        )

    train_dataset = make_dataset(train_xlsx, augment=not args.no_augment)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=cuda_avail,
    )

    test_loader = None
    if test_xlsx is not None:
        test_dataset = make_dataset(test_xlsx)
        test_loader  = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=cuda_avail,
        )

    logging.info(
        f"Dataset sizes — train: {len(train_dataset)}"
        + (f", test: {len(test_dataset)}" if test_loader else "")
    )
    logging.info(
        f"Global MOS range [{args.dataset}]: "
        f"mos_min={mos_min_global:.4f}, mos_max={mos_max_global:.4f}"
    )

    # -------------------- 加载预训练模型 --------------------
    logging.info(f"Loading pretrained model from: {args.pretrained_model_path}")
    model = SlurppPipeline.from_pretrained(args.pretrained_model_path)

    # -------------------- 构建 cfg --------------------
    cfg = OmegaConf.create({
        "lr": args.lr,
        "max_epoch": args.num_epochs,
        "iqa_head_spatial_size": args.iqa_head_spatial_size,
        "use_depth": depth_dir is not None,
        "vae_decoder_lr_ratio": args.vae_decoder_lr_ratio,
        "K_max": args.K_max,
        "temp_max": args.temp_max,
        "temp_min": args.temp_min,
        "loss": {
            "w_smooth_Binf":    args.w_smooth_Binf,
            "w_smooth_beta":    args.w_smooth_beta,
            "w_bg_anchor":      args.w_bg_anchor,
            "w_Bc_mos":         args.w_Bc_mos,
            "w_T_mos":          args.w_T_mos,
            "Bc_max_target":    args.Bc_max_target,
            "w_anchor_spread":  args.w_anchor_spread,
            "w_J_prior":        args.w_J_prior,
            "w_rank":           args.w_rank,
            "w_beta_order":     args.w_beta_order,
        },
        "trainer": {
            "inputs": ["u"],
            "output": ["beta", "Binf"],   # 简化 Jaffe：βD=βB=β，两参数预测
        },
    })

    # -------------------- 训练器 --------------------
    trainer = IQATrainer(
        cfg=cfg,
        model=model,
        train_dataloader=train_loader,
        device=device,
        out_dir_ckpt=out_dir_ckpt,
        out_dir_eval=out_dir_eval,
        out_dir_vis=out_dir_vis,
        val_dataloaders=[],
        test_dataloaders=[test_loader] if test_loader else [],
        slurpp_unet_ckpt=args.slurpp_unet_ckpt,
        mos_min=mos_min_global,
        mos_max=mos_max_global,
    )

    if args.resume_ckpt is not None:
        trainer.load_checkpoint(args.resume_ckpt)

    # -------------------- 训练 --------------------
    try:
        trainer.train()
    except Exception as e:
        logging.exception(e)
        raise


if __name__ == "__main__":
    main()
