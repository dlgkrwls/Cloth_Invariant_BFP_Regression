"""
Inference script for BFP estimation on new images

Usage:
    python inference.py --config configs/default.yaml --ckpt checkpoints/best_model.pth --image path/to/image.jpg
    python inference.py --config configs/default.yaml --ckpt checkpoints/best_model.pth --image_dir path/to/images/
"""
import os
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from models import ClothInvariantBFP
from utils.config import load_config, config_to_namespace


def load_model(config_path, ckpt_path, device='cuda'):
    """Load trained model from checkpoint"""
    config = load_config(config_path)
    args = config_to_namespace(config)
    
    # Create model
    from train_new import EXPERIMENT_MODES
    exp_cfg = EXPERIMENT_MODES[args.exp_mode]
    
    model = ClothInvariantBFP(
        encoder_type=args.encoder,
        n_clothes=6,  # Default, not critical for inference
        n_cameras=30,
        use_camera_adv=False,
        exp_cfg=exp_cfg,
        pretrained=False  # Not needed for inference
    ).to(device)
    
    # Load weights
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    
    return model, args


def preprocess_image(image_path, img_size=224):
    """Preprocess image for inference"""
    img = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return transform(img).unsqueeze(0)


def predict_bfp(model, image_tensor, device='cuda'):
    """Predict BFP for a single image"""
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        out = model.forward_single(image_tensor, adv_train=False)
        bfp = out["bfp"].item()
    
    return bfp


def main():
    parser = argparse.ArgumentParser(description="BFP Inference")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to config file")
    parser.add_argument("--ckpt", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--image", type=str,
                       help="Path to single image")
    parser.add_argument("--image_dir", type=str,
                       help="Path to directory of images")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Check that either image or image_dir is provided
    if not args.image and not args.image_dir:
        raise ValueError("Must provide either --image or --image_dir")
    
    # Load model
    print(f"Loading model from {args.ckpt}...")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, config = load_model(args.config, args.ckpt, device)
    print(f"Model loaded successfully on {device}")
    
    # Process images
    if args.image:
        # Single image
        print(f"\nProcessing image: {args.image}")
        img_tensor = preprocess_image(args.image, config.img_size)
        bfp = predict_bfp(model, img_tensor, device)
        print(f"Predicted BFP: {bfp:.2f}%")
        
    elif args.image_dir:
        # Directory of images
        image_dir = Path(args.image_dir)
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(image_dir.glob(ext))
        
        if not image_files:
            print(f"No images found in {args.image_dir}")
            return
        
        print(f"\nProcessing {len(image_files)} images from {args.image_dir}")
        results = []
        
        for img_path in sorted(image_files):
            img_tensor = preprocess_image(str(img_path), config.img_size)
            bfp = predict_bfp(model, img_tensor, device)
            results.append((img_path.name, bfp))
            print(f"{img_path.name}: {bfp:.2f}%")
        
        # Save results
        output_file = image_dir / "bfp_predictions.csv"
        with open(output_file, 'w') as f:
            f.write("image,bfp\n")
            for name, bfp in results:
                f.write(f"{name},{bfp:.4f}\n")
        print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
