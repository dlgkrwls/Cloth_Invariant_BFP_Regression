"""
Validation-only script using new modular structure

Usage:
    python validate.py --config configs/default.yaml --ckpt checkpoints/best_model.pth
"""
import argparse
import torch
from torch.utils.data import DataLoader

from models import ClothInvariantBFP
from data import TPoseValidDataset
from utils.config import load_config, config_to_namespace
from utils.train_utils import mae, mape, msd
from train_new import EXPERIMENT_MODES


def validate(model, val_dl, device):
    """Validation loop"""
    model.eval()
    all_preds, all_gts = [], []
    all_preds_n, all_gts_n = [], []
    all_preds_c, all_gts_c = [], []
    
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        for x, bfp, is_naked, sid in val_dl:
            x = x.to(device, non_blocking=True)
            bfp = bfp.to(device, non_blocking=True)
            
            out = model.forward_single(x, adv_train=False)
            bfp_pred = out["bfp"]
            
            all_preds.append(bfp_pred.cpu())
            all_gts.append(bfp.cpu())
            
            all_preds_n.append(bfp_pred[is_naked].cpu())
            all_gts_n.append(bfp[is_naked].cpu())
            
            all_preds_c.append(bfp_pred[~is_naked].cpu())
            all_gts_c.append(bfp[~is_naked].cpu())
    
    preds = torch.cat(all_preds, dim=0)
    gts = torch.cat(all_gts, dim=0)
    preds_c = torch.cat(all_preds_c, dim=0)
    gts_c = torch.cat(all_gts_c, dim=0)
    preds_n = torch.cat(all_preds_n, dim=0)
    gts_n = torch.cat(all_gts_n, dim=0)
    
    # Compute metrics
    results = {
        'mae_all': mae(preds, gts),
        'mape_all': mape(preds, gts),
        'msd_all': msd(preds, gts),
        'mae_naked': mae(preds_n, gts_n) if len(preds_n) > 0 else 0.0,
        'mape_naked': mape(preds_n, gts_n) if len(preds_n) > 0 else 0.0,
        'msd_naked': msd(preds_n, gts_n) if len(preds_n) > 0 else 0.0,
        'mae_clothed': mae(preds_c, gts_c) if len(preds_c) > 0 else 0.0,
        'mape_clothed': mape(preds_c, gts_c) if len(preds_c) > 0 else 0.0,
        'msd_clothed': msd(preds_c, gts_c) if len(preds_c) > 0 else 0.0,
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Validate BFP Model")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to config file")
    parser.add_argument("--ckpt", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    config_args = config_to_namespace(config)
    
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Prepare dataset
    allowed_views = {f"{i:02d}" for i in config_args.allowed_views}
    val_dataset = TPoseValidDataset(
        root_dir=config_args.valid_root,
        image_size=config_args.img_size,
        allowed_views=allowed_views,
        normalize=True,
        naked_codes={config_args.naked_code},
        verbose=True
    )
    
    val_dl = DataLoader(
        val_dataset,
        batch_size=config_args.batch_size,
        shuffle=False,
        num_workers=config_args.num_workers,
        pin_memory=True
    )
    
    print(f"Loaded validation dataset: {len(val_dataset)} samples")
    
    # Create model
    exp_cfg = EXPERIMENT_MODES[config_args.exp_mode]
    model = ClothInvariantBFP(
        encoder_type=config_args.encoder,
        n_clothes=6,
        n_cameras=30,
        use_camera_adv=config_args.use_camera_adv,
        exp_cfg=exp_cfg,
        pretrained=False
    ).to(device)
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.ckpt}")
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    print("Checkpoint loaded successfully")
    
    # Validate
    print("\nRunning validation...")
    results = validate(model, val_dl, device)
    
    # Print results
    print("\n" + "="*50)
    print("VALIDATION RESULTS")
    print("="*50)
    print(f"\n📊 Overall:")
    print(f"  MAE:  {results['mae_all']:.4f}")
    print(f"  MAPE: {results['mape_all']:.2f}%")
    print(f"  MSD:  {results['msd_all']:.4f}")
    
    print(f"\n👤 Naked Images:")
    print(f"  MAE:  {results['mae_naked']:.4f}")
    print(f"  MAPE: {results['mape_naked']:.2f}%")
    print(f"  MSD:  {results['msd_naked']:.4f}")
    
    print(f"\n👕 Clothed Images:")
    print(f"  MAE:  {results['mae_clothed']:.4f}")
    print(f"  MAPE: {results['mape_clothed']:.2f}%")
    print(f"  MSD:  {results['msd_clothed']:.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
