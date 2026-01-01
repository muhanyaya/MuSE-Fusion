# MuSE-Fusion: A Multiscale Screened Edge-Guided Framework

Official PyTorch implementation of the paper "MuSE-Fusion: A Multiscale Screened Edge-Guided Framework for Infrared and Visible Image Fusion"

## Key Features

- ✅ Adaptive Edge Feature Screening (AEFS)
- ✅ Edge-Guided Interaction Module (EGIM)  
- ✅ Multiscale architecture with pseudo-supervision

## Installation

```bash
pip install torch torchvision opencv-python numpy tqdm tensorboard
```

## Quick Start

### Training

```bash
python train.py \
    --train_ir_dir ./data/MSRS_train/train/ir \
    --train_vis_dir ./data/MSRS_train/train/vi \
    --batch_size 4 \
    --epochs 100 \
    --lr 1e-4 \
    --save_dir ./experiments
```

### Testing

```bash
python test.py     --ir_dir ./data/Test_data_TNO/IR \ --vis_dir .data/Test_data_TNO/VIS \ --save_dir ./results \--checkpoint ./experiments/checkpoints/best_model.pth
```


## Model Architecture

The framework consists of:
1. **Subsidiary Edge Stream**: Extracts multiscale edge features with orientation-aware encoding
2. **Main Fusion Stream**: Dual encoders for IR and VIS modalities
3. **AEFS Module**: Screens edge features based on spatial consistency
4. **EGIM Module**: Guides cross-modal interaction using screened edges