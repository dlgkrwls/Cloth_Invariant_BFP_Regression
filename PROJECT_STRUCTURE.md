# Project Organization Guide

## 📁 New Project Structure

```
cloth-invariant-bfp/
│
├── configs/                      # 🎯 Configuration Files
│   ├── default.yaml             # Default configuration (Darknet53, full model)
│   ├── resnet34.yaml            # ResNet34 configuration
│   ├── baseline.yaml            # Baseline model
│   ├── ablation_no_rec.yaml     # Ablation: no reconstruction
│   ├── ablation_no_nce.yaml     # Ablation: no contrastive learning
│   └── ablation_no_adv.yaml     # Ablation: no adversarial training
│
├── models/                       # 🧠 Model Components
│   ├── __init__.py
│   ├── encoder.py               # ResNet34 & Darknet53 encoders
│   ├── decoder.py               # Reconstruction decoder
│   ├── heads.py                 # BFP, projection, adversarial heads
│   ├── layers.py                # Custom layers (GRL)
│   └── model.py                 # Main model class
│
├── data/                         # 📊 Dataset Loaders
│   ├── __init__.py
│   └── dataset.py               # T-pose BFP dataset classes
│
├── utils/                        # 🛠️ Utilities
│   ├── __init__.py
│   ├── config.py                # Config file handling
│   ├── losses.py                # Loss functions (Huber, InfoNCE)
│   └── train_utils.py           # Training utilities (seed, metrics, etc.)
│
├── train_new.py                  # 🚀 Main training script (NEW)
├── validate.py                   # ✅ Validation script
├── inference.py                  # 🔮 Inference script
├── examples.py                   # 📝 Usage examples
│
├── requirements.txt              # 📦 Python dependencies
├── README.md                     # 📖 Project documentation
├── .gitignore                    # 🚫 Git ignore rules
│
├── checkpoints/                  # 💾 Model checkpoints (gitignored)
│   ├── full/
│   ├── baseline/
│   ├── no_rec/
│   ├── no_nce/
│   └── no_adv/
│
└── [OLD FILES - Can be removed after testing]
    ├── train.py                  # Old training script
    ├── model.py                  # Old model file
    ├── dataset.py                # Old dataset file
    └── ...

```

## 🔄 Migration from Old Structure

### Old Structure Issues:
- ❌ Everything in root directory
- ❌ Hardcoded arguments
- ❌ No easy way to switch encoders
- ❌ Mixed concerns in single files

### New Structure Benefits:
- ✅ Organized by functionality
- ✅ YAML-based configuration
- ✅ Easy encoder switching (ResNet34/Darknet53)
- ✅ Modular and maintainable
- ✅ Git-friendly

## 🎯 Key Improvements

### 1. Configuration Management
**Before:**
```python
python train.py --train_root ... --valid_root ... --epochs ... --batch_size ... #(30+ args!)
```

**After:**
```python
python train_new.py --config configs/default.yaml
python train_new.py --config configs/default.yaml --encoder resnet34
```

### 2. Encoder Selection
**Before:**
- Had to modify model.py to switch between encoders
- Two separate model classes

**After:**
```yaml
# In config file
model:
  encoder: "darknet53"  # or "resnet34"
```

### 3. Experiment Modes
Easy switching between:
- `baseline`: Simple BFP estimation
- `full`: All components (rec + nce + adv)
- `no_rec`: Without reconstruction
- `no_nce`: Without contrastive learning
- `no_adv`: Without adversarial training

### 4. Modular Code
- `models/encoder.py`: Encoder architectures only
- `models/decoder.py`: Decoder only
- `models/heads.py`: Prediction heads only
- `utils/losses.py`: Loss functions only

## 📝 Quick Start Checklist

- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Update dataset paths in `configs/default.yaml`
- [ ] Test with baseline: `python train_new.py --config configs/baseline.yaml --epochs 2`
- [ ] Run full training: `python train_new.py --config configs/default.yaml`
- [ ] Validate model: `python validate.py --config configs/default.yaml --ckpt checkpoints/xxx.pth`
- [ ] Try inference: `python inference.py --config configs/default.yaml --ckpt checkpoints/xxx.pth --image test.jpg`

## 🧹 Cleanup After Verification

Once you've verified the new structure works:

```bash
# Remove old files (keep as backup for now)
mkdir old_backup
mv train.py model.py dataset.py old_backup/

# Remove unnecessary outputs
rm -rf __pycache__/
rm -rf result.ipynb result.py tsne_visualization.py
```

## 🚀 Ready for GitHub!

The project is now organized and ready for:
- ✅ Version control
- ✅ Collaboration
- ✅ Documentation
- ✅ Reproducibility
- ✅ Easy experimentation
