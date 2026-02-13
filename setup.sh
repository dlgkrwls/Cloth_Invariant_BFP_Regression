#!/bin/bash
# Quick setup script for the project

echo "🚀 Setting up Cloth-Invariant BFP Estimation Project"

# Create virtual environment (optional)
echo "📦 Creating virtual environment..."
python -m venv venv

# Activate virtual environment
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# Install dependencies
echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create checkpoint directories
echo "📁 Creating checkpoint directories..."
mkdir -p checkpoints/full
mkdir -p checkpoints/baseline
mkdir -p checkpoints/no_rec
mkdir -p checkpoints/no_nce
mkdir -p checkpoints/no_adv
mkdir -p checkpoints/resnet34_full

echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Update dataset paths in configs/default.yaml"
echo "2. Run training: python train_new.py --config configs/default.yaml"
echo "3. Check examples.py for more usage examples"
