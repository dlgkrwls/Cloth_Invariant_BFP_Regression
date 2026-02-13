# Cloth-Invariant Body Fat Percentage Estimation

A deep learning framework for estimating body fat percentage (BFP) that is invariant to clothing using contrastive learning and adversarial training.

## Features

- **Multiple Encoder Architectures**: Support for ResNet34 and Darknet53 backbones
- **Flexible Training Modes**: Baseline, ablation studies, and full model
- **YAML Configuration**: Easy experiment management through config files
- **Contrastive Learning**: InfoNCE loss for learning clothing-invariant representations
- **Adversarial Training**: Gradient reversal for domain adaptation
- **Image Reconstruction**: Optional decoder for naked body reconstruction

## Project Structure

```
.
├── configs/                 # Configuration files
│   └── default.yaml        # Default training configuration
├── models/                  # Model architectures
│   ├── encoder.py          # ResNet34 and Darknet53 encoders
│   ├── decoder.py          # Image reconstruction decoder
│   ├── heads.py            # Prediction heads (BFP, projection, adversarial)
│   ├── layers.py           # Custom layers (GRL)
│   └── model.py            # Main model class
├── data/                    # Dataset loaders
│   └── dataset.py          # T-pose BFP dataset
├── utils/                   # Utility functions
│   ├── config.py           # Config file handling
│   ├── losses.py           # Loss functions
│   └── train_utils.py      # Training utilities
├── train.py                 # Training script (original)
├── train_new.py            # Training script (refactored)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <repository-name>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Training

Train with default configuration:
```bash
python train_new.py --config configs/default.yaml
```

Train with ResNet34 encoder:
```bash
python train_new.py --config configs/default.yaml --encoder resnet34
```

Train with custom settings:
```bash
python train_new.py --config configs/default.yaml --epochs 200 --batch_size 16
```

### Evaluation

Evaluate a trained model:
```bash
python train_new.py --config configs/default.yaml --eval_only --ckpt checkpoints/best_model.pth
```

### Resume Training

Resume from a checkpoint:
```bash
python train_new.py --config configs/default.yaml --resume checkpoints/best_model_epoch_50.pth --start_epoch 50
```

## Configuration

The configuration file (`configs/default.yaml`) contains all hyperparameters:

- **Training**: epochs, batch size, learning rate, etc.
- **Model**: encoder type (resnet34/darknet53), input size
- **Experiment**: training mode (baseline/no_rec/no_nce/no_adv/full)
- **Loss weights**: reconstruction, contrastive, BFP, adversarial
- **Dataset**: paths, camera views, preprocessing

### Experiment Modes

- **baseline**: Single image BFP estimation (no pairs, no contrastive learning)
- **no_rec**: Full model without reconstruction decoder
- **no_nce**: Full model without contrastive learning
- **no_adv**: Full model without adversarial training
- **full**: Complete model with all components
- **adv**: Only adversarial training
- **nce**: Only contrastive learning
- **rec**: Only reconstruction

## Dataset Format

The dataset should follow this structure:
```
dataset/
├── Training/
│   └── TS_[F/M]*/           # Training subjects
│       └── [F/M]XXX/        # Subject ID
│           ├── csv/
│           │   └── [F/M]XXX.csv  # BFP ground truth
│           └── remove/
│               └── 03_XX_[F/M]XXX_YY.jpg  # T-pose images
└── Validation/
    └── TS_[F/M]*/
        └── ...
```

Image naming convention: `{pose}_{cloth}_{sex}{subject_id}_{camera_view}.jpg`
- pose: 03 (T-pose)
- cloth: 01 (naked), 02-XX (clothed)
- sex: F (female) or M (male)
- camera_view: 01-32

## Model Architecture

### Encoder Options

1. **ResNet34**: 512-channel feature maps, pretrained on ImageNet
2. **Darknet53**: 1024-channel feature maps, custom initialization

### Components

- **BFP Head**: Regression head for body fat percentage prediction
- **Projection Head**: Contrastive learning projection (128-dim)
- **Decoder**: Upsampling network for naked body reconstruction
- **Adversarial Classifiers**: Clothing/camera domain classifiers with GRL

## Loss Functions

- **Reconstruction Loss**: L1 loss between reconstructed and ground truth naked images
- **Contrastive Loss**: Multi-positive InfoNCE with subject grouping
- **BFP Loss**: Huber loss for robust regression
- **Adversarial Loss**: Cross-entropy for domain confusion

## Results

Model performance is evaluated using:
- **MAE** (Mean Absolute Error): Average absolute difference
- **MAE_naked**: MAE on naked images only
- **MAE_clothed**: MAE on clothed images only

## Citation

If you use this code in your research, please cite:

```bibtex
@article{your-paper,
  title={Cloth-Invariant Body Fat Percentage Estimation},
  author={Your Name},
  journal={Your Conference/Journal},
  year={2024}
}
```

## License

[Specify your license here]

## Acknowledgments

- ResNet architecture from torchvision
- Darknet53 inspired by YOLOv3
- InfoNCE loss for contrastive learning
- Gradient Reversal Layer for adversarial training
