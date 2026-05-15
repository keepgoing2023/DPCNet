import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class UnderwaterIQADataset(Dataset):
    """水下图像质量评估数据集，从 XLSX 标签文件加载数据。

    XLSX 格式（两列，支持有/无表头）：
        第一列: 图片文件名（如 img001.jpg）
        第二列: MOS 分数

    返回格式与原 SLURPP 数据集一致：
        {
            "imgs": {"u": tensor [3,H,W]},
            "mos":  tensor (scalar),
            "image_name": str,
        }
    """

    def __init__(
        self,
        image_dir: str,
        xlsx_path: str,
        image_size: int = 384,
        depth_dir: str = None,
        mos_min: float = None,
        mos_max: float = None,
        augment: bool = False,
    ):
        self.image_dir = image_dir
        self.image_size = image_size
        self.depth_dir = depth_dir
        self.augment = augment

        self.data = self._load_xlsx(xlsx_path, mos_min=mos_min, mos_max=mos_max)
        self._validate_images()

        # 归一化到 [-1, 1]，与 SLURPP VAE 输入保持一致；随机水平翻转在 __getitem__ 中处理
        self.transform = transforms.Compose([
            transforms.Resize(
                (self.image_size, self.image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),          # [0, 1]
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # [-1, 1]
        ])

    def _load_xlsx(self, xlsx_path: str, mos_min: float = None, mos_max: float = None) -> pd.DataFrame:
        if not os.path.exists(xlsx_path):
            raise FileNotFoundError(f"XLSX file not found: {xlsx_path}")

        # 按无表头方式读取，统一列名
        df = pd.read_excel(xlsx_path, header=None, names=["image_name", "mos"])

        # 若第一行是字符串表头（有表头的 xlsx），则跳过
        try:
            float(df.iloc[0]["mos"])
        except (ValueError, TypeError):
            df = df.iloc[1:].reset_index(drop=True)

        df["mos"] = pd.to_numeric(df["mos"], errors="coerce")
        df = df.dropna().reset_index(drop=True)

        # 归一化到 [0, 1]
        # 若外部传入 min/max（如验证/测试集复用训练集的范围），则使用外部值；
        # 否则从本数据集自身计算（仅训练集应走此分支）。
        if mos_min is None or mos_max is None:
            mos_min = float(df["mos"].min())
            mos_max = float(df["mos"].max())
        self.mos_min = mos_min
        self.mos_max = mos_max
        denom = self.mos_max - self.mos_min
        if denom <= 0:
            denom = 1.0
        df["mos"] = (
            (df["mos"] - self.mos_min) / denom
        ).clip(0.0, 1.0)

        # 从文件名中提取场景 ID（下划线前的前缀，如 "200_IBLA.png" → "200"）
        df["scene_id"] = df["image_name"].apply(
            lambda x: os.path.splitext(str(x))[0].split("_")[0]
        )

        return df

    def _validate_images(self):
        valid_idx, missing = [], []
        for idx, row in self.data.iterrows():
            path = os.path.join(self.image_dir, str(row["image_name"]))
            if os.path.exists(path):
                valid_idx.append(idx)
            else:
                missing.append(row["image_name"])

        if missing:
            shown = missing[:5]
            extra = f" ... and {len(missing) - 5} more" if len(missing) > 5 else ""
            print(f"Warning: {len(missing)} image(s) not found: {shown}{extra}")

        self.data = self.data.loc[valid_idx].reset_index(drop=True)
        if len(self.data) == 0:
            raise RuntimeError(
                "No valid images found. Check --image_dir and --xlsx_path."
            )

        print(
            f"Loaded {len(self.data)} samples. "
            f"Original MOS range: [{self.mos_min:.3f}, {self.mos_max:.3f}] → normalized to [0, 1]"
        )

    def _load_depth(self, image_name: str) -> torch.Tensor:
        """加载与图像同名的 PNG 深度图，逐图归一化到 [0, 1]。

        兼容两种 Depth Anything V2 输出格式：
          - 单通道灰度 PNG（推荐，--grayscale 模式）：直接读取
          - 3 通道 PNG（默认伪彩色或灰度复制）：先转为单通道灰度
            · 灰度复制模式（三通道相同）：convert('L') 无损还原
            · 伪彩色模式（viridis 等）：convert('L') 取亮度，深度排序基本保留

        DPT 输出仿射不变逆深度（大值=近，小值=远），必须逐图归一化才能跨图像使用。

        Args:
            image_name: 图像文件名（含原始扩展名，如 img001.jpg）
        Returns:
            [1, H, W]  归一化深度图；若文件不存在则返回全零张量
        """
        stem = os.path.splitext(image_name)[0]
        depth_path = os.path.join(self.depth_dir, stem + ".png")

        if not os.path.exists(depth_path):
            print(f"[DepthWarning] 未找到深度图: {depth_path}")
            return torch.zeros(1, self.image_size, self.image_size)

        img = Image.open(depth_path)

        # 多通道深度图（Depth Anything V2 默认保存为 3 通道）→ 转单通道
        if img.mode != 'L':
            img = img.convert('L')   # PIL ITU-R 601-2 luma，深度排序基本保留

        depth_np = np.array(img).astype(np.float32)   # [H_orig, W_orig]

        # 逐图 min-max 归一化到 [0, 1]
        d_min, d_max = depth_np.min(), depth_np.max()
        if d_max > d_min:
            depth_np = (depth_np - d_min) / (d_max - d_min)
        else:
            depth_np = np.zeros_like(depth_np)

        # [H_orig, W_orig] → [1, 1, H_orig, W_orig] → resize → [1, H, W]
        depth_t = torch.from_numpy(depth_np).unsqueeze(0).unsqueeze(0)   # [1, 1, H, W]
        depth_t = F.interpolate(
            depth_t,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return depth_t.squeeze(0)   # [1, H, W]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.image_dir, str(row["image_name"]))
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size          # transform 前记录原始尺寸
        image = self.transform(image)   # [3, H, W], [-1, 1]

        # 训练数据增强：随机水平翻转（深度图同步翻转，保持几何一致性）
        do_flip = self.augment and torch.rand(1).item() > 0.5

        if do_flip:
            image = transforms.functional.hflip(image)

        sample = {
            "imgs": {"u": image},
            "mos": torch.tensor(float(row["mos"]), dtype=torch.float32),
            "image_name": str(row["image_name"]),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int32),
        }
        if self.depth_dir is not None:
            depth = self._load_depth(str(row["image_name"]))  # [1, H, W]
            if do_flip:
                depth = transforms.functional.hflip(depth)
            sample["depth"] = depth
        return sample


def read_mos_range(*xlsx_paths: str):
    """从一个或多个 xlsx 文件中读取 MOS 列，返回全局 (mos_min, mos_max)。

    只读取数字，不构建 Dataset，内存占用极小。
    适用于：把 train.xlsx 和 test.xlsx 合并计算全集极值，
    保证两个子集使用统一的归一化基准。

    Args:
        *xlsx_paths: 任意数量的 xlsx 路径（只读 MOS 列，忽略文件名列）

    Returns:
        (mos_min, mos_max): float, float
    """
    all_mos = []
    for path in xlsx_paths:
        if not path or not os.path.exists(path):
            continue
        df = pd.read_excel(path, header=None, names=["image_name", "mos"])
        # 跳过字符串表头行
        try:
            float(df.iloc[0]["mos"])
        except (ValueError, TypeError):
            df = df.iloc[1:].reset_index(drop=True)
        col = pd.to_numeric(df["mos"], errors="coerce").dropna()
        all_mos.append(col)

    if not all_mos:
        raise ValueError("read_mos_range: 未找到任何有效 MOS 数据")

    combined = pd.concat(all_mos, ignore_index=True)
    return float(combined.min()), float(combined.max())


def split_xlsx(
    xlsx_path: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.0,
    seed: int = 42,
):
    """将单个 XLSX 标签文件按比例划分为训练/测试集（或训练/验证/测试集）并保存。

    Args:
        xlsx_path:   原始标签文件路径
        output_dir:  划分结果保存目录
        train_ratio: 训练集比例
        val_ratio:   验证集比例（默认 0.0，不生成 val.xlsx）
        seed:        随机种子，保证可复现

    Returns:
        (train_xlsx, val_xlsx, test_xlsx): 三个划分文件的路径；val_xlsx 为 None 时表示无验证集
    """
    df = pd.read_excel(xlsx_path, header=None, names=["image_name", "mos"])

    # 跳过字符串表头行
    try:
        float(df.iloc[0]["mos"])
    except (ValueError, TypeError):
        df = df.iloc[1:].reset_index(drop=True)

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_df = df[:n_train]
    val_df = df[n_train: n_train + n_val]
    test_df = df[n_train + n_val:]

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.xlsx")
    test_path = os.path.join(output_dir, "test.xlsx")

    train_df.to_excel(train_path, index=False, header=False)
    test_df.to_excel(test_path, index=False, header=False)

    val_path = None
    if n_val > 0:
        val_path = os.path.join(output_dir, "val.xlsx")
        val_df.to_excel(val_path, index=False, header=False)
        print(f"Dataset split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    else:
        print(f"Dataset split: train={len(train_df)}, test={len(test_df)}")

    return train_path, val_path, test_path
