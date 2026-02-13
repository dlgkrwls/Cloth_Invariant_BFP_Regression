import os, time, argparse, random
from typing import Dict
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import resnet34
from dataset import TposeBFPDataset, TPoseValidDataset
from tqdm import tqdm
from model import ClothInvariantBFP_ResNet34 ,ClothInvariantBFP_Darknet53

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

# 스텝별 GRL 람다 스케줄
def grl_lambda_schedule(step, total_steps, max_lambda=1.0):
    p = step / float(total_steps)
    return max_lambda * (2.0 / (1.0 + np.exp(-5 * p)) - 1.0)

# 전체(옷/나체 구분 없이) 지표
def mae(a, b):
    return (a - b).abs().mean().item()


def mape(a, b):
    return ((a - b).abs() / (b.abs().clamp_min(1e-6))).mean().item() * 100.0


def msd(a, b):
    return (a - b).mean().item()

class HuberLoss(nn.Module):
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta
    def forward(self, pred, target):
        return F.huber_loss(pred, target, delta=self.delta)

def info_nce(z1, z2, temp=0.2, sid=None):
    """
    Multi-positive supervised InfoNCE:
    - positives: same subject (within batch)
    - negatives: different subject (within batch)
    z1, z2: (B, D), sid: (B,)
    """
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = (z1 @ z2.t()) / temp               # (B, B)

    sid = sid.to(z1.device)
    pos_mask = (sid.unsqueeze(1) == sid.unsqueeze(0))  # (B, B)

    # 자기 자신까지 positive로 포함되지만, z1-z2는 서로 다른 view(나체/의복)라 self-match가 "진짜 positive"가 됩니다.
    # 만약 동일 이미지가 들어올 가능성이 있다면 diagonal 제외를 고려하세요.

    # log-softmax
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)  # (B,B)

    # 각 anchor i에 대해 positives 평균
    pos_log_prob = (log_prob * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1)

    # loss
    return -pos_log_prob.mean()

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

        ## 이미지 파일명 규칙
        ### '{pose:2d}_{cloth:2d}_F{sid}_{view:2d}.jpg'  예) 03_05_F009_18.jpg
        allowed_views = {f"{i:02d}" for i in [1,2,3,4,5,6,29,30,31,32]} ## 학습에 사용할 카메라 뷰
        # allowed_views = {f"{i:02d}" for i in [1,2,3,4]} ## 학습에 사용할 카메라 뷰
        self.train_dataset = TposeBFPDataset(
            root_dir=args.train_root,
            mode="train",
            image_size=args.img_size,
            allowed_views=allowed_views,
            normalize=True,
            naked_code="01",  # 나체 이미지 코드
            verbose=True,
        )

        if len(self.train_dataset) == 0:
            raise ValueError("No valid training samples found. Check dataset path and naming conventions.")

        self.val_dataset = TPoseValidDataset(
            root_dir=args.valid_root,
            image_size=args.img_size,
            allowed_views= allowed_views,
            normalize=True,
            naked_codes={"01"},  # 데이터셋에 맞게 조정
            verbose=True
        )

        if len(self.val_dataset) == 0:
            raise ValueError("No valid validation samples found. Check dataset path and naming conventions.")

        self.train_dl = DataLoader(self.train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
        self.val_dl = DataLoader(self.val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        # ---Model---
        self.model = ClothInvariantBFP_Darknet53(
            n_clothes=len(self.train_dataset.clothing2id),
            n_cameras=len(self.train_dataset.camera2id),
            use_camera_adv=args.use_camera_adv,
            exp_cfg=self.exp_cfg,
            #pretrained=args.pretrained,
        ).to(self.device)

        # ---Optimizer & Scheduler---
        self.optimizer = optim.Adam(self.model.parameters(), lr=args.base_lr, weight_decay=args.weight_decay)

        # warm-up 초기 learning rate 설정
        for g in self.optimizer.param_groups:
            g['lr'] = args.warmup_lr
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=args.epochs - args.warmup_epochs)

        # ---Loss Functions---
        self.huber = HuberLoss(delta=args.huber_delta)
        self.lam: Dict[str, float] = dict(
            rec = args.lam_rec, align = args.lam_align, nce=args.lam_nce,
            bfp = args.lam_bfp, bfp_con=args.lam_bfp_con, adv = args.lam_adv
        )
        os.makedirs(args.out_dir, exist_ok=True)

    def _lr_step(self, epoch: int):
        if epoch < self.args.warmup_epochs:
            lr = self.args.warmup_lr + (self.args.base_lr - self.args.warmup_lr) * (epoch + 1) / self.args.warmup_epochs
            for g in self.optimizer.param_groups:
                g['lr'] = lr
        else:
            self.scheduler.step()

    def train(self):
        steps_per_epoch = len(self.train_dl)  # ✅ 실제 iteration
        total_iterations = self.args.epochs * steps_per_epoch

        # pbar 다시 생성 (전체 iteration 누적용)
        remaining_iterations = (self.args.epochs - self.start_epoch) * steps_per_epoch
        pbar = tqdm(total=remaining_iterations, dynamic_ncols=True, leave=True, position=0)


        for epoch in range(self.start_epoch, self.args.epochs):
            self.model.train()
            self._lr_step(epoch)

            neg_epoch = 0
            total_epoch = 0

            lr_now = self.optimizer.param_groups[0]['lr']
            print(f"\n[Epoch {epoch + 1}] LR={lr_now:.6e}")

            # DataLoader loop에 tqdm 적용
            # for it, (x_n, x_c, bfp, clothing_id, camera_id, sid) in enumerate(
            #         tqdm(self.train_dl, leave=True, desc=f"Epoch {epoch + 1}/{self.args.epochs}")
            # ):
            for it, (x_n, x_c, bfp, clothing_id, camera_id, sid, subject_idx) in enumerate(self.train_dl):
                x_n = x_n.to(self.device, non_blocking=True)
                x_c = x_c.to(self.device, non_blocking=True)
                bfp = bfp.to(self.device, non_blocking=True)
                clothing_id = clothing_id.to(self.device, non_blocking=True)
                camera_id = camera_id.to(self.device, non_blocking=True)


                subject_idx = subject_idx.to(self.device, non_blocking=True)
                self.optimizer.zero_grad(set_to_none=True)
                lam = grl_lambda_schedule(epoch * steps_per_epoch + it, total_iterations,
                                          max_lambda=self.args.grl_lambda)

                with torch.cuda.amp.autocast(enabled=True):
                    loss = torch.tensor(0.0, device=self.device)  # ★ 추가
                    B = x_n.size(0)
                    if not self.exp_cfg['use_pair']:
                        out = self.model.forward_single(x_n, adv_train=False)
                        loss = self.huber(out["bfp"], bfp)
                    else:
                        out_n, out_c = self.model.forward_pair(x_n, x_c, grl_lambda=lam, adv_train=self.exp_cfg["use_adv"],
                                                               clothing_id=clothing_id, camera_id=camera_id)
                        if self.exp_cfg["use_decoder"]:
                            loss += self.lam["rec"] * (
                                    F.l1_loss(out_n["recon_naked"], x_n) +
                                    F.l1_loss(out_c["recon_naked"], x_n)
                            )

                        if self.exp_cfg["use_nce"]:
                            loss += self.lam["align"] * info_nce(
                                out_n['proj'], out_c['proj'], temp=self.args.nce_temp, sid=subject_idx
                            )

                        loss += self.lam["bfp"] * (
                                self.huber(out_n["bfp"], bfp) +
                                self.huber(out_c["bfp"], bfp)
                        ) / 2.0

                        if self.exp_cfg["use_adv"]:
                            L_adv = F.cross_entropy(out_n["cloth_logits"],
                                                    torch.full((B,), self.train_dataset.clothing2id["01"],
                                                               device=self.device)) \
                                    + F.cross_entropy(out_c["cloth_logits"], clothing_id)
                            L_adv = L_adv / 2.0

                            loss += self.lam["adv"] * L_adv


                    # L_rec_n = F.l1_loss(out_n["recon_naked"], x_n)
                    # L_rec_c2n = F.l1_loss(out_c["recon_naked"], x_n)
                    # L_align_nce = info_nce(out_n['proj'], out_c['proj'], temp=self.args.nce_temp, sid=subject_idx)
                    # # L_align_mse = F.mse_loss(out_n["proj"], out_c["proj"])
                    # L_align = L_align_nce
                    # L_bfp_n = self.huber(out_n["bfp"], bfp)
                    # L_bfp_c = self.huber(out_c["bfp"], bfp)
                    # # L_bfp_con = F.mse_loss(out_n["bfp"], out_c["bfp"])
                    #
                    #
                    # # 괄호 버그도 같이 수정
                    # loss = self.lam['rec'] * (L_rec_n + L_rec_c2n) + \
                    #        self.lam['align'] * L_align + \
                    #        self.lam['bfp'] * (L_bfp_n + L_bfp_c) / 2 + \
                    #        self.lam['adv'] * L_adv

                # --- backward/optimizer ---
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()

                # 실시간 모니터링 유지
                pbar.set_description(
                    f"Epoch {epoch + 1}/{self.args.epochs} | Iter {it}/{steps_per_epoch} | LR={lr_now:.2e}")
                # pbar.set_postfix_str(f"loss={loss.item():.4f} L_rec_n={L_rec_n.item():.4f} L_rec_c2n={L_rec_c2n.item():.4f} L_align_nce={L_align_nce.item():.4f} L_bfp_n={L_bfp_n.item():.4f} L_adv={L_adv.item():.4f}")
                pbar.n += 1
                pbar.refresh()
            # ===Validation===
            mae_all, mae_n, mae_c = self.validate()
            print(f"✅ [Epoch {epoch+1}], mae_all: {mae_all:.4f}, mae_n: {mae_n:.4f}, mae_c: {mae_c:.4f}")

            if mae_all < self.best_val_loss:
                self.best_val_loss = mae_all
                torch.save(self.model.state_dict(), os.path.join(self.args.out_dir, f"ALL_best_model_epoch_{epoch+1}.pth"))
                print(f"✅ [Epoch {epoch+1}] Best Validation Loss: {self.best_val_loss:.4f}")

        torch.save(self.model.state_dict(), os.path.join(self.args.out_dir, "All_final_model.pth"))
  
    def load_checkpoint(self, ckpt_path: str, for_training: bool = False):
        state = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(state)
        print(f"✅ Loaded checkpoint from {ckpt_path}")
        
        if for_training:
            # 체크포인트 파일명에서 epoch 번호 추출하여 best_val_loss 초기화
            import re
            match = re.search(r'epoch_(\d+)', ckpt_path)
            if match:
                loaded_epoch = int(match.group(1))
                print(f"📌 Resuming from epoch {loaded_epoch}, will validate to get best_val_loss")

    def validate(self):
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

        # 전체(옷/나체 구분 없이) 지표
        def mae(a, b):
            return (a - b).abs().mean().item()

        def mape(a, b):
            return ((a - b).abs() / (b.abs().clamp_min(1e-6))).mean().item() * 100.0

        def msd(a, b):
            return (a - b).mean().item()
        mae_all = mae(preds, gts)
        mae_n = mae(preds_n, gts_n)
        mae_c = mae(preds_c, gts_c)

        return mae_all, mae_n, mae_c


def parse_args():
    p = argparse.ArgumentParser(description="Train ClothInvariantBFP Model")

    # ---path---
    p.add_argument("--train_root", type=str, default=r"D:\bfp_ours\dataset\Training",
                   help="훈련 루트 (예: E:/BFP/BodyMeasurement/data/Training/orig_data)")
    p.add_argument("--valid_root", type=str, default=r"D:\bfp_ours\dataset\Val",
                   help="검증 루트 (예: E:/BFP/BodyMeasurement/data/Validation/orig_data)")

    # ---hyperparameters---
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--warmup_lr", type=float, default=1e-6)
    p.add_argument("--base_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_imagenet", action="store_true")
    p.add_argument("--naked_code", type=str, default="01", help="나체 의복 코드 (데이터셋 구현과 일치 필요)")
    p.add_argument("--grl_lambda", type=float, default=1.0)
    p.add_argument("--use_adv", action="store_true", help="의복/카메라 적대 학습 사용", default=True)
    p.add_argument("--use_camera_adv", action="store_true", help="카메라 도메인 적대까지 사용")
    p.add_argument("--huber_delta", type=float, default=1.0)
    p.add_argument("--nce_temp", type=float, default=0.2)
    p.add_argument("--pretrained", action="store_true", help="ResNet34 사전학습 모델 사용")

    # 손실 가중치
    p.add_argument("--lam_rec", type=float, default=0.3)
    p.add_argument("--lam_align", type=float, default=0.15)
    p.add_argument("--lam_nce", type=float, default=0.8)
    p.add_argument("--lam_bfp", type=float, default=1.0)
    p.add_argument("--lam_bfp_con", type=float, default=5)
    p.add_argument("--lam_adv", type=float, default=0.2)

    # 기타
    p.add_argument("--out_dir", type=str, default=r"sahpeNet\full")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--exp_mode", type = str, default="full", choices=["baseline", "no_rec","no_nce", "no_adv", "adv", "rec", "nce", "full"])

    p.add_argument("--eval_only", action="store_true", default=False, help="평가 모드로 실행")
    p.add_argument("--ckpt", type=str, default=r"ours\checkpoints\best_model_epoch_65.pth", help="평가 모드에서 불러올 체크포인트 경로")
    p.add_argument("--start_epoch", type=int, default=0, help="학습 시작 epoch (체크포인트에서 재개 시 사용)")
    p.add_argument("--resume", type=str, default=None, help="학습 재개를 위한 체크포인트 경로")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    trainer = Trainer(args)

    if args.eval_only:
        assert args.ckpt is not None, "평가 모드에서는 체크포인트 경로를 지정해야 합니다."
        trainer.load_checkpoint(args.ckpt, for_training=False)
        mae_all, mae_n, mae_c = trainer.validate()
        print("✅ Evaluation Results - MAE all: {:.4f}, MAE naked: {:.4f}, MAE clothed: {:.4f}".format(mae_all, mae_n, mae_c))
    else:
        if args.resume:
            trainer.load_checkpoint(args.resume, for_training=True)
            print(f"🔄 Resuming training from epoch {args.start_epoch}")
        trainer.train()
