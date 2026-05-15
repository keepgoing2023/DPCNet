"""
数据集划分脚本：将原始 XLSX 标签文件划分为训练/测试集，保存在同目录下。

用法：
  python prepare_splits.py \
      --xlsx_path /path/to/mos.xlsx \
      --train_ratio 0.8 \
      --seed 42

划分结果保存在 xlsx_path 同目录下：
  train.xlsx / test.xlsx
"""

import argparse
import os


def parse_args():
    parser = argparse.ArgumentParser(description="划分 IQA 数据集")
    parser.add_argument(
        "--xlsx_path", type=str,
        required=True,
        help="原始标签 XLSX 文件路径",
    )
    parser.add_argument("--train_ratio", type=float, default=0.8, help="训练集比例")
    parser.add_argument("--seed",        type=int,   default=42,  help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()

    from datasets.UR_iqa_dataloader import split_xlsx

    # 保存在 xlsx_path 同目录下
    output_dir = os.path.dirname(args.xlsx_path)

    train_path, _, test_path = split_xlsx(
        xlsx_path=args.xlsx_path,
        output_dir=output_dir,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    print(f"train : {train_path}")
    print(f"test  : {test_path}")
    print()
    print("后续训练使用以下参数替代 --xlsx_path：")
    print(f"  --train_xlsx {train_path} \\")
    print(f"  --test_xlsx  {test_path}")


if __name__ == "__main__":
    main()
