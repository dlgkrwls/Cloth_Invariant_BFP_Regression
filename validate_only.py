"""
Validation Only Script
학습된 모델의 best.pth로 validation 지표만 빠르게 확인
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataset import TPoseValidDataset
from model import ClothInvariantBFP_ResNet34, ClothInvariantBFP_Darknet53
from tqdm import tqdm


def validate(model, val_dl, device):
    """Validation 수행 및 지표 계산"""
    model.eval()
    all_preds, all_gts = [], []
    all_preds_n, all_gts_n = [], []
    all_preds_c, all_gts_c = [], []

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        for x, bfp, is_naked, sid in tqdm(val_dl, desc="Validating"):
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

    # 지표 계산
    def mae(a, b):
        return (a - b).abs().mean().item()

    def mape(a, b):
        return ((a - b).abs() / (b.abs().clamp_min(1e-6))).mean().item() * 100.0

    def msd(a, b):
        return (a - b).mean().item()

    mae_all = mae(preds, gts)
    mape_all = mape(preds, gts)
    msd_all = msd(preds, gts)

    mae_n = mae(preds_n, gts_n)
    mape_n = mape(preds_n, gts_n)
    msd_n = msd(preds_n, gts_n)

    mae_c = mae(preds_c, gts_c)
    mape_c = mape(preds_c, gts_c)
    msd_c = msd(preds_c, gts_c)

    return {
        'all': {'mae': mae_all, 'mape': mape_all, 'msd': msd_all},
        'naked': {'mae': mae_n, 'mape': mape_n, 'msd': msd_n},
        'clothed': {'mae': mae_c, 'mape': mape_c, 'msd': msd_c}
    }


def main():
    parser = argparse.ArgumentParser(description="Validation Only")
    parser.add_argument("--ckpt", type=str, default=r'sahpeNet\full\final_model.pth', help="best.pth 경로")
    parser.add_argument("--valid_root", type=str, default=r"D:\bfp_ours\dataset\Val", help="검증 데이터 루트")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--model_type", type=str, default="darknet", choices=["resnet34", "darknet"], 
                        help="모델 타입 선택")
    
    # Experiment mode 설정
    parser.add_argument("--exp_mode", type=str, default="full", 
                        choices=["baseline", "no_rec", "no_nce", "no_adv", "full"],
                        help="실험 모드 (체크포인트와 일치해야 함)")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Experiment config 설정
    EXPERIMENT_MODES = {
        "baseline": dict(use_pair=False, use_decoder=False, use_nce=False, use_adv=False),
        "no_rec": dict(use_pair=True, use_decoder=False, use_nce=True, use_adv=True),
        "no_nce": dict(use_pair=True, use_decoder=True, use_nce=False, use_adv=True),
        "no_adv": dict(use_pair=True, use_decoder=True, use_nce=True, use_adv=False),
        "full": dict(use_pair=True, use_decoder=True, use_nce=True, use_adv=True),
    }
    exp_cfg = EXPERIMENT_MODES[args.exp_mode]
    
    # Validation Dataset
    print("\n=== Loading Validation Dataset ===")
    allowed_views = {f"{i:02d}" for i in [1,2,3,4,5,6,29,30,31,32]}
    val_dataset = TPoseValidDataset(
        root_dir=args.valid_root,
        image_size=args.img_size,
        allowed_views=allowed_views,
        normalize=True,
        naked_codes={"01"},
        verbose=True
    )
    
    if len(val_dataset) == 0:
        raise ValueError("No valid validation samples found!")
    
    val_dl = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True
    )
    print(f"✓ Loaded {len(val_dataset)} validation samples")
    
    # Model 로드
    print("\n=== Loading Model ===")
    if args.model_type == "resnet34":
        model = ClothInvariantBFP_ResNet34(
            n_clothes=6,  # 기본값
            exp_cfg=exp_cfg,
            pretrained=False
        ).to(device)
    else:  # darknet
        model = ClothInvariantBFP_Darknet53(
            n_clothes=6,
            n_cameras=10,  # 기본값
            use_camera_adv=False,
            exp_cfg=exp_cfg
        ).to(device)
    
    # 체크포인트 로드
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    print(f"✓ Loaded checkpoint: {args.ckpt}")
    print(f"✓ Model type: {args.model_type}")
    print(f"✓ Experiment mode: {args.exp_mode}")
    
    # Validation 수행
    print("\n=== Running Validation ===")
    results = validate(model, val_dl, device)
    
    # 결과 출력
    print("\n" + "="*60)
    print("VALIDATION RESULTS")
    print("="*60)
    
    print("\n📊 ALL (Naked + Clothed)")
    print(f"  MAE:  {results['all']['mae']:.4f}")
    print(f"  MAPE: {results['all']['mape']:.2f}%")
    print(f"  MSD:  {results['all']['msd']:.4f}")
    
    print("\n👔 CLOTHED Only")
    print(f"  MAE:  {results['clothed']['mae']:.4f}")
    print(f"  MAPE: {results['clothed']['mape']:.2f}%")
    print(f"  MSD:  {results['clothed']['msd']:.4f}")
    
    print("\n🧍 NAKED Only")
    print(f"  MAE:  {results['naked']['mae']:.4f}")
    print(f"  MAPE: {results['naked']['mape']:.2f}%")
    print(f"  MSD:  {results['naked']['msd']:.4f}")
    
    print("\n" + "="*60)
    print("✅ Validation Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
