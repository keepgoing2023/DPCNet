# NR-IQA: No-Reference Underwater Image Quality Assessment

Official implementation for a no-reference underwater image quality assessment method based on the Jaffe underwater imaging model and Stable Diffusion 2 feature transfer.

The model reuses the representation capacity of a pretrained SD2 UNet to predict physically meaningful degradation parameters, including attenuation coefficient beta and background light B_infinity. These parameters are then converted into quality-aware physical maps and regressed to MOS.

## Installation

```bash
conda env create -f environment.yml
conda activate slurpp
```

## Dataset Setup

Edit the dataset paths in:

```text
datasets_config.yaml
```

Each dataset entry should provide image, depth, train/test annotation, and output paths:

```yaml
MYDATA:
  image_dir:  /path/to/images/
  depth_dir:  /path/to/depth_maps/
  train_xlsx: /path/to/train.xlsx
  test_xlsx:  /path/to/test.xlsx
  output_dir: /path/to/output/MYDATA
```

The XLSX annotation files use two columns:

```text
image_name, MOS
```

## Prepare Splits

If you only have one MOS annotation file, split it first:

```bash
python prepare_splits.py \
    --xlsx_path /path/to/mos.xlsx \
    --train_ratio 0.8 \
    --seed 42
```

## Training

```bash
python train.py \
    --dataset MYDATA \
    --pretrained_model_path /path/to/stable-diffusion-2/ \
    --image_size 256 \
    --batch_size 4 \
    --num_epochs 60 \
    --lr 1e-4
```

Training outputs are written under the dataset `output_dir`, including checkpoints, evaluation metrics, TensorBoard logs, and visualization results.

## Project Structure

```text
slurpp/
  prepare_splits.py                # train/test split helper
  datasets/UR_iqa_dataloader.py    # underwater IQA dataset
  src/trainer/iqa_trainer.py       # model modules and training loop
  src/util/logging_util.py         # TensorBoard logger
  slurpp/slurpp_pipeline.py        # SD2 pipeline wrapper
  slurpp/diffusers_utils.py        # UNet channel replacement helpers
  utils.py                         # IQA metrics and plotting helpers
train.py                           # training entry
datasets_config.yaml               # dataset path registry
```

## Acknowledgements

This code is built on ideas and components from:

- [SLURPP](https://github.com/tianfwang/slurpp)
- [Marigold](https://github.com/prs-eth/Marigold)

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
