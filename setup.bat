@echo off
REM Quick setup script for Windows

echo 🚀 Setting up Cloth-Invariant BFP Estimation Project

REM Create virtual environment (optional)
echo 📦 Creating virtual environment...
python -m venv venv

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Install dependencies
echo 📥 Installing dependencies...
python -m pip install --upgrade pip
pip install -r requirements.txt

REM Create checkpoint directories
echo 📁 Creating checkpoint directories...
if not exist checkpoints\full mkdir checkpoints\full
if not exist checkpoints\baseline mkdir checkpoints\baseline
if not exist checkpoints\no_rec mkdir checkpoints\no_rec
if not exist checkpoints\no_nce mkdir checkpoints\no_nce
if not exist checkpoints\no_adv mkdir checkpoints\no_adv
if not exist checkpoints\resnet34_full mkdir checkpoints\resnet34_full

echo ✅ Setup complete!
echo.
echo Next steps:
echo 1. Update dataset paths in configs\default.yaml
echo 2. Run training: python train_new.py --config configs\default.yaml
echo 3. Check examples.py for more usage examples

pause
