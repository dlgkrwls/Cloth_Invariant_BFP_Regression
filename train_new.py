"""
Training script for Cloth-Invariant BFP Estimation

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --encoder resnet34
    python train.py --config configs/default.yaml --eval_only --ckpt checkpoints/best_model.pth
"""
import os
import argparse
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import ClothInvariantBFP
from data import TposeBFPDataset, TPoseValidDataset
from utils.config import load_config, config_to_namespace
from utils.losses import HuberLoss, info_nce
from utils.train_utils import set_seed, grl_lambda_schedule, mae


# Experiment mode configurations
EXPERIMENT_MODES = {
    "baseline": dict(
        use_pair=False,
        use_decoder=False,
        use_nce=False,
        use_adv=False,
    ),
    "no_rec": dict(
        use_pair=True,
        use_decoder=False,
        use_nce=True,
        use_adv=True,
    ),
    "no_nce": dict(
        use_pair=True,
        use_decoder=True,
        use_nce=False,
        use_adv=True,
    ),
    "no_adv": dict(
        use_pair=True,
        use_decoder=True,
        use_nce=True,
        use_adv=False,
    ),
    "adv": dict(
        use_pair=True,
        use_decoder=False,
        use_nce=False,
        use_adv=True,
    ),
    "nce": dict(
        use_pair=True,
        use_decoder=False,
        use_nce=True,
        use_adv=False,
    ),
    "rec": dict(
        use_pair=True,
        use_decoder=True,
        use_nce=False,
        use_adv=False,
    ),
    "full": dict(
        use_pair=True,
        use_decoder=True,
        use_nce=True,
        use_adv=True,
    ),
}


class Trainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        self.best_val_loss = float('inf')
        self.start_epoch = args.start_epoch
        
        self.exp_cfg = EXPERIMENT_MODES[args.exp_mode]
        
        # Prepare allowed views
        allowed_views = {f"{i:02d}" for i in args.allowed_views}
        
        # Load datasets
        self.train_dataset = TposeBFPDataset(
            root_dir=args.train_root,
            mode="train",
            image_size=args.img_size,
            allowed_views=allowed_views,
            normalize=True,
            naked_code=args.naked_code,
            verbose=True,
        )
        
        if len(self.train_dataset) == 0:
            raise ValueError("No valid training samples found. Check dataset path and naming conventions.")
        
        self.val_dataset = TPoseValidDataset(
            root_dir=args.valid_root,
            image_size=args.img_size,
            allowed_views=allowed_views,
            normalize=True,
            naked_codes={args.naked_code},
            verbose=True
        )
        
        if len(self.val_dataset) == 0:
            raise ValueError("No valid validation samples found. Check dataset path and naming conventions.")
        
        self.train_dl = DataLoader(
            self.train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True
        )
        self.val_dl = DataLoader(
            self.val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
        
        # Create model
        self.model = ClothInvariantBFP(
            encoder_type=args.encoder,
            n_clothes=len(self.train_dataset.clothing2id),
            n_cameras=len(self.train_dataset.camera2id),
            use_camera_adv=args.use_camera_adv,
            exp_cfg=self.exp_cfg,
            pretrained=args.pretrained,
        ).to(self.device)
        
        # Optimizer and scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=args.base_lr,
            weight_decay=args.weight_decay
        )
        
        # Warm-up learning rate
        for g in self.optimizer.param_groups:
            g['lr'] = args.warmup_lr
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs - args.warmup_epochs
        )
        
        # Loss functions
        self.huber = HuberLoss(delta=args.huber_delta)
        self.lam: Dict[str, float] = dict(
            rec=args.lam_rec,
            align=args.lam_align,
            nce=args.lam_nce,
            bfp=args.lam_bfp,
            bfp_con=args.lam_bfp_con,
            adv=args.lam_adv
        )
        
        os.makedirs(args.out_dir, exist_ok=True)
    
    def _lr_step(self, epoch: int):
        """Update learning rate with warmup"""
        if epoch < self.args.warmup_epochs:
            lr = self.args.warmup_lr + (self.args.base_lr - self.args.warmup_lr) * \
                 (epoch + 1) / self.args.warmup_epochs
            for g in self.optimizer.param_groups:
                g['lr'] = lr
        else:
            self.scheduler.step()
    
    def train(self):
        """Main training loop"""
        steps_per_epoch = len(self.train_dl)
        total_iterations = self.args.epochs * steps_per_epoch
        
        remaining_iterations = (self.args.epochs - self.start_epoch) * steps_per_epoch
        pbar = tqdm(total=remaining_iterations, dynamic_ncols=True, leave=True, position=0)
        
        for epoch in range(self.start_epoch, self.args.epochs):
            self.model.train()
            self._lr_step(epoch)
            
            lr_now = self.optimizer.param_groups[0]['lr']
            print(f"\n[Epoch {epoch + 1}] LR={lr_now:.6e}")
            
            for it, (x_n, x_c, bfp, clothing_id, camera_id, sid, subject_idx) in enumerate(self.train_dl):
                x_n = x_n.to(self.device, non_blocking=True)
                x_c = x_c.to(self.device, non_blocking=True)
                bfp = bfp.to(self.device, non_blocking=True)
                clothing_id = clothing_id.to(self.device, non_blocking=True)
                camera_id = camera_id.to(self.device, non_blocking=True)
                subject_idx = subject_idx.to(self.device, non_blocking=True)
                
                self.optimizer.zero_grad(set_to_none=True)
                
                # GRL lambda scheduling
                lam = grl_lambda_schedule(
                    epoch * steps_per_epoch + it,
                    total_iterations,
                    max_lambda=self.args.grl_lambda
                )
                
                with torch.cuda.amp.autocast(enabled=True):
                    loss = torch.tensor(0.0, device=self.device)
                    B = x_n.size(0)
                    
                    if not self.exp_cfg['use_pair']:
                        # Baseline mode: single image
                        out = self.model.forward_single(x_n, adv_train=False)
                        loss = self.huber(out["bfp"], bfp)
                    else:
                        # Pair mode: naked + clothed
                        out_n, out_c = self.model.forward_pair(
                            x_n, x_c,
                            grl_lambda=lam,
                            adv_train=self.exp_cfg["use_adv"],
                            clothing_id=clothing_id,
                            camera_id=camera_id
                        )
                        
                        # Reconstruction loss
                        if self.exp_cfg["use_decoder"]:
                            loss += self.lam["rec"] * (
                                F.l1_loss(out_n["recon_naked"], x_n) +
                                F.l1_loss(out_c["recon_naked"], x_n)
                            )
                        
                        # Contrastive loss
                        if self.exp_cfg["use_nce"]:
                            loss += self.lam["align"] * info_nce(
                                out_n['proj'], out_c['proj'],
                                temp=self.args.nce_temp,
                                sid=subject_idx
                            )
                        
                        # BFP regression loss
                        loss += self.lam["bfp"] * (
                            self.huber(out_n["bfp"], bfp) +
                            self.huber(out_c["bfp"], bfp)
                        ) / 2.0
                        
                        # Adversarial loss
                        if self.exp_cfg["use_adv"]:
                            L_adv = F.cross_entropy(
                                out_n["cloth_logits"],
                                torch.full(
                                    (B,),
                                    self.train_dataset.clothing2id[self.args.naked_code],
                                    device=self.device
                                )
                            ) + F.cross_entropy(out_c["cloth_logits"], clothing_id)
                            L_adv = L_adv / 2.0
                            loss += self.lam["adv"] * L_adv
                
                # Backward and optimize
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                # Update progress bar
                pbar.set_description(
                    f"Epoch {epoch + 1}/{self.args.epochs} | "
                    f"Iter {it}/{steps_per_epoch} | LR={lr_now:.2e}"
                )
                pbar.n += 1
                pbar.refresh()
            
            # Validation
            mae_all, mae_n, mae_c = self.validate()
            print(f"✅ [Epoch {epoch+1}] MAE_all: {mae_all:.4f}, "
                  f"MAE_naked: {mae_n:.4f}, MAE_clothed: {mae_c:.4f}")
            
            # Save best model
            if mae_all < self.best_val_loss:
                self.best_val_loss = mae_all
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.args.out_dir, f"best_model_epoch_{epoch+1}.pth")
                )
                print(f"✅ [Epoch {epoch+1}] Best Validation Loss: {self.best_val_loss:.4f}")
        
        # Save final model
        torch.save(
            self.model.state_dict(),
            os.path.join(self.args.out_dir, "final_model.pth")
        )
        pbar.close()
    
    def load_checkpoint(self, ckpt_path: str, for_training: bool = False):
        """Load model checkpoint"""
        state = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(state)
        print(f"✅ Loaded checkpoint from {ckpt_path}")
        
        if for_training:
            import re
            match = re.search(r'epoch_(\d+)', ckpt_path)
            if match:
                loaded_epoch = int(match.group(1))
                print(f"📌 Resuming from epoch {loaded_epoch}")
    
    def validate(self):
        """Validation loop"""
        self.model.eval()
        all_preds, all_gts = [], []
        all_preds_n, all_gts_n = [], []
        all_preds_c, all_gts_c = [], []
        
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            for x, bfp, is_naked, sid in self.val_dl:
                x = x.to(self.device, non_blocking=True)
                bfp = bfp.to(self.device, non_blocking=True)
                
                out = self.model.forward_single(x, adv_train=False)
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
        
        mae_all = mae(preds, gts)
        mae_n = mae(preds_n, gts_n)
        mae_c = mae(preds_c, gts_c)
        
        return mae_all, mae_n, mae_c


def parse_args():
    """Parse command line arguments"""
    p = argparse.ArgumentParser(description="Train Cloth-Invariant BFP Model")
    
    # Config file
    p.add_argument("--config", type=str, default="configs/default.yaml",
                   help="Path to config file")
    
    # Override config options
    p.add_argument("--encoder", type=str, choices=["resnet34", "darknet53"],
                   help="Encoder architecture")
    p.add_argument("--exp_mode", type=str,
                   choices=list(EXPERIMENT_MODES.keys()),
                   help="Experiment mode")
    p.add_argument("--epochs", type=int, help="Number of epochs")
    p.add_argument("--batch_size", type=int, help="Batch size")
    p.add_argument("--base_lr", type=float, help="Base learning rate")
    p.add_argument("--train_root", type=str, help="Training data root")
    p.add_argument("--valid_root", type=str, help="Validation data root")
    p.add_argument("--out_dir", type=str, help="Output directory")
    
    # Evaluation
    p.add_argument("--eval_only", action="store_true",
                   help="Run evaluation only")
    p.add_argument("--ckpt", type=str,
                   help="Checkpoint path for evaluation")
    p.add_argument("--resume", type=str,
                   help="Checkpoint path to resume training")
    p.add_argument("--start_epoch", type=int, default=0,
                   help="Starting epoch for resume")
    
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Override config with command line args
    for key, value in vars(args).items():
        if value is not None and key not in ['config']:
            # Update nested config based on key
            if key == 'encoder':
                config['model']['encoder'] = value
            elif key == 'exp_mode':
                config['experiment']['mode'] = value
            elif key in ['epochs', 'batch_size']:
                config['training'][key] = value
            elif key == 'base_lr':
                config['optimizer']['base_lr'] = value
            elif key in ['train_root', 'valid_root']:
                config['dataset'][key] = value
            elif key == 'out_dir':
                config['output']['out_dir'] = value
            elif key in ['eval_only', 'ckpt', 'resume']:
                config['evaluation'][key] = value
            elif key == 'start_epoch':
                config['training']['start_epoch'] = value
    
    # Convert config to namespace
    args = config_to_namespace(config)
    
    # Set seed
    set_seed(args.seed)
    
    # Create trainer
    trainer = Trainer(args)
    
    # Run
    if args.eval_only:
        assert args.ckpt is not None, "Must specify checkpoint path for evaluation"
        trainer.load_checkpoint(args.ckpt, for_training=False)
        mae_all, mae_n, mae_c = trainer.validate()
        print(f"✅ Evaluation Results - MAE_all: {mae_all:.4f}, "
              f"MAE_naked: {mae_n:.4f}, MAE_clothed: {mae_c:.4f}")
    else:
        if args.resume:
            trainer.load_checkpoint(args.resume, for_training=True)
            print(f"🔄 Resuming training from epoch {args.start_epoch}")
        trainer.train()
