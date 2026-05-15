"""
检查各数据集的 MOS 范围（train+test 全集）。

用法：
    python check_mos_range.py
    python check_mos_range.py --datasets_config /path/to/datasets_config.yaml
"""

import argparse
import os
import yaml
import pandas as pd


def read_mos_range_verbose(dataset_name: str, train_xlsx: str, test_xlsx: str):
    """读取 train/test xlsx，分别打印每个文件的 MOS 统计，再给出合并后的全集极值。"""
    print(f"\n{'='*55}")
    print(f"  Dataset: {dataset_name}")
    print(f"{'='*55}")

    all_mos = []

    for tag, path in [("train", train_xlsx), ("test", test_xlsx)]:
        if not path:
            print(f"  [{tag}] 未配置，跳过")
            continue
        if not os.path.exists(path):
            print(f"  [{tag}] 文件不存在: {path}")
            continue

        df = pd.read_excel(path, header=None, names=["image_name", "mos"])
        # 跳过字符串表头行
        try:
            float(df.iloc[0]["mos"])
        except (ValueError, TypeError):
            df = df.iloc[1:].reset_index(drop=True)

        col = pd.to_numeric(df["mos"], errors="coerce").dropna()
        if len(col) == 0:
            print(f"  [{tag}] 无有效 MOS 数据，跳过")
            continue

        print(f"  [{tag}]  n={len(col):4d}  "
              f"min={col.min():.4f}  max={col.max():.4f}  "
              f"mean={col.mean():.4f}  std={col.std():.4f}")
        all_mos.append(col)

    if not all_mos:
        print(f"  [ERROR] 未找到任何有效 MOS 数据！")
        return None, None

    combined = pd.concat(all_mos, ignore_index=True)
    g_min = float(combined.min())
    g_max = float(combined.max())
    print(f"  [全集]  n={len(combined):4d}  "
          f"min={g_min:.4f}  max={g_max:.4f}  "
          f"mean={combined.mean():.4f}  std={combined.std():.4f}")
    print(f"\n  >>> --mos_min {g_min:.4f} --mos_max {g_max:.4f}")
    return g_min, g_max


def main():
    _default_cfg = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets_config.yaml"
    )
    parser = argparse.ArgumentParser(description="检查各数据集 MOS 范围")
    parser.add_argument(
        "--datasets_config", type=str, default=_default_cfg,
        help="数据集注册表 YAML（默认：脚本同目录下的 datasets_config.yaml）",
    )
    parser.add_argument(
        "--datasets", nargs="*", default=None,
        help="只检查指定数据集（不传则检查全部）。例：--datasets SAUD2 UWIQA",
    )
    args = parser.parse_args()

    with open(args.datasets_config, "r", encoding="utf-8") as f:
        registry = yaml.safe_load(f)

    target_datasets = args.datasets if args.datasets else list(registry.keys())

    summary = {}
    for name in target_datasets:
        if name not in registry:
            print(f"\n[WARN] '{name}' 不在注册表中，跳过")
            continue
        reg = registry[name]
        train_xlsx = reg.get("train_xlsx")
        test_xlsx  = reg.get("test_xlsx")
        g_min, g_max = read_mos_range_verbose(name, train_xlsx, test_xlsx)
        summary[name] = (g_min, g_max)

    # ---- 汇总表 ----
    print(f"\n\n{'='*55}")
    print(f"  汇总（复制粘贴用）")
    print(f"{'='*55}")
    print(f"  {'Dataset':<12}  {'mos_min':>10}  {'mos_max':>10}")
    print(f"  {'-'*38}")
    for name, (g_min, g_max) in summary.items():
        if g_min is None:
            print(f"  {name:<12}  {'N/A':>10}  {'N/A':>10}")
        else:
            print(f"  {name:<12}  {g_min:>10.4f}  {g_max:>10.4f}")
    print()


if __name__ == "__main__":
    main()
