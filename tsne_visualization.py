"""
t-SNE Visualization for Clothing-Invariant Features
학습된 모델이 옷에 불변한 피험자 특징을 잘 추출하는지 t-SNE로 시각화하고 이미지 저장
"""

import os
import re
import random
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet34
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm
from datetime import datetime
from model import ClothInvariantBFP_ResNet34

# ===============
# =====================================================================
# Data Loading Functions
# =====================================================================

def load_subject_images_for_tsne(root_dir, num_subjects=10, gender="F", fixed_camera="04", seed=None):
    """
    랜덤 num_subjects명의 피험자에 대해 6가지 옷 이미지와 BFP 값을 로드
    fixed_camera: 단일 카메라 ID (str) 또는 여러 카메라 ID (set/list)
    """
    if seed is not None:
        random.seed(seed)

    pose_code = "03"
    valid_clothes = {f"{i:02}" for i in range(1, 7)}
    
    # fixed_camera를 set으로 변환 (단일 값이든 여러 값이든 처리)
    if isinstance(fixed_camera, str):
        allowed_cameras = {fixed_camera}
    else:
        allowed_cameras = set(fixed_camera)
    
    all_subjects_data = {}

    if gender == "F":
        top_folders = [x for x in os.listdir(root_dir) if "F" in x]
    elif gender == "M":
        top_folders = [x for x in os.listdir(root_dir) if "M" in x]
    else:
        top_folders = [x for x in os.listdir(root_dir) if ("F" in x or "M" in x)]

    for folder in top_folders:
        folder_path = os.path.join(root_dir, folder)

        for subject in os.listdir(folder_path):
            subject_path = os.path.join(folder_path, subject)
            img_dir = os.path.join(subject_path, "remove")
            csv_dir = os.path.join(subject_path, "csv")

            if not os.path.isdir(img_dir):
                continue

            csv_path = os.path.join(csv_dir, f"{subject}.csv")
            if not os.path.exists(csv_path):
                continue

            try:
                df = pd.read_csv(csv_path, encoding="latin1")
                bfp_value = float(df.iloc[1, -4])
            except Exception:
                continue

            # 리스트로 변경: (img_path, cloth_id) 저장
            subject_images = []

            for file in os.listdir(img_dir):
                m = re.match(r"(\d{2})_(\d{2})_([FM]\d{3})_(\d{2})\.jpg", file)
                if not m:
                    continue

                pose, cloth_id, pid, cam_id = m.groups()

                if pose != pose_code or cloth_id not in valid_clothes or cam_id not in allowed_cameras:
                    continue

                cloth_num = int(cloth_id)
                img_path = os.path.join(img_dir, file)
                # (이미지경로, 옷ID) 튜플로 저장
                subject_images.append((img_path, cloth_num))

            # 6개 옷이 모두 있는지 확인
            cloth_ids_found = {cloth_id for _, cloth_id in subject_images}
            if cloth_ids_found == {1, 2, 3, 4, 5, 6}:
                all_subjects_data[subject] = (subject_images, bfp_value)

    all_subject_ids = list(all_subjects_data.keys())

    if len(all_subject_ids) < num_subjects:
        raise ValueError(f"Available subjects ({len(all_subject_ids)}) < num_subjects ({num_subjects})")

    selected_subjects = random.sample(all_subject_ids, num_subjects)

    # (subj_id, [(img_path, cloth_id), ...], bfp) 형태로 반환
    return [
        (subj_id, all_subjects_data[subj_id][0], all_subjects_data[subj_id][1])
        for subj_id in selected_subjects
    ]

# =====================================================================
# Feature Extraction
# =====================================================================

def extract_features(model, subject_data, device):
    """
    각 이미지에서 feature vector를 추출
    subject_data: [(subj_id, [(img_path, cloth_id), ...], bfp), ...]
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    features_list = []
    labels_list = []
    cloth_ids_list = []
    subject_ids_list = []
    bfp_list = []
    
    model.eval()
    with torch.no_grad():
        for subject_idx, (subject_id, img_cloth_pairs, bfp_value) in enumerate(tqdm(subject_data, desc="Extracting features")):
            for img_path, cloth_id in img_cloth_pairs:
                img = Image.open(img_path).convert("RGB")
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                feat = model.encoder(img_tensor)
                feat = feat.flatten(1).squeeze()
                
                features_list.append(feat.cpu().numpy())
                labels_list.append(subject_idx)
                cloth_ids_list.append(cloth_id - 1)  # 0~5로 변환
                subject_ids_list.append(subject_id)
                bfp_list.append(bfp_value)
    
    features = np.array(features_list)
    labels = np.array(labels_list)
    cloth_ids = np.array(cloth_ids_list)
    subject_ids = subject_ids_list
    bfp_values = np.array(bfp_list)
    
    return features, labels, cloth_ids, subject_ids, bfp_values

# =====================================================================
# Visualization
# =====================================================================

def visualize_tsne(features_2d_ours, labels_ours, cloth_ids_ours, subject_ids_ours, bfp_ours,
                   features_2d_base, labels_base, cloth_ids_base, subject_ids_base, bfp_base,
                   save_path=None,num_subjects=10):
    """
    t-SNE 결과를 시각화하고 이미지로 저장
    """
    # 실제 데이터에 있는 subject 수를 사용
    actual_num_subjects = max(len(np.unique(labels_ours)), len(np.unique(labels_base)))
    colors = plt.cm.tab20(np.linspace(0, 1, actual_num_subjects))

    # Subject별 BFP 맵 생성
    subject_bfp_map_ours = {}
    for subject_idx in range(actual_num_subjects):
        mask = labels_ours == subject_idx
        if mask.any():
            subj_id = subject_ids_ours[np.where(mask)[0][0]]
            bfp_val = bfp_ours[mask][0]
            subject_bfp_map_ours[subject_idx] = (subj_id, bfp_val)

    subject_bfp_map_base = {}
    for subject_idx in range(actual_num_subjects):
        mask = labels_base == subject_idx
        if mask.any():
            subj_id = subject_ids_base[np.where(mask)[0][0]]
            bfp_val = bfp_base[mask][0]
            subject_bfp_map_base[subject_idx] = (subj_id, bfp_val)

    fig, axes = plt.subplots(1, 2, figsize=(24, 10))

    # === Ours Model (왼쪽) ===
    ax1 = axes[0]
    for subject_idx in range(actual_num_subjects):
        # subject가 실제로 존재하는지 확인
        if subject_idx not in subject_bfp_map_ours:
            continue
            
        mask = labels_ours == subject_idx
        
        naked_mask = mask & (cloth_ids_ours == 0)
        naked_pos = features_2d_ours[naked_mask]
        
        clothed_mask = mask & (cloth_ids_ours > 0)
        clothed_pos = features_2d_ours[clothed_mask]
        
        if len(naked_pos) > 0 and len(clothed_pos) > 0:
            for cloth_pt in clothed_pos:
                ax1.plot(
                    [naked_pos[0, 0], cloth_pt[0]],
                    [naked_pos[0, 1], cloth_pt[1]],
                    c=colors[subject_idx],
                    alpha=0.3,
                    linewidth=1.5,
                    zorder=1
                )
        
        subj_id, bfp_val = subject_bfp_map_ours[subject_idx]
        legend_label = f'{subj_id} ({bfp_val:.1f}%)'
        
        if len(naked_pos) > 0:
            ax1.scatter(
                naked_pos[:, 0], 
                naked_pos[:, 1],
                c=[colors[subject_idx]],
                marker='*',
                s=500,
                alpha=1.0,
                edgecolors='black',
                linewidth=2.5,
                label=legend_label,
                zorder=10
            )
        
        if len(clothed_pos) > 0:
            ax1.scatter(
                clothed_pos[:, 0], 
                clothed_pos[:, 1],
                c=[colors[subject_idx]],
                marker='o',
                s=150,
                alpha=0.7,
                edgecolors='black',
                linewidth=1.0,
                zorder=5
            )

    ax1.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
    ax1.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
    ax1.set_title('Male_Ours Model \n★ = Naked (Cloth 01), Lines connect to same subject', 
                  fontsize=16, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', fontsize=10, ncol=1)
    ax1.grid(True, alpha=0.3)

    # === Base Model (오른쪽) ===
    ax2 = axes[1]
    for subject_idx in range(actual_num_subjects):
        # subject가 실제로 존재하는지 확인
        if subject_idx not in subject_bfp_map_base:
            continue
            
        mask = labels_base == subject_idx
        
        naked_mask = mask & (cloth_ids_base == 0)
        naked_pos = features_2d_base[naked_mask]
        
        clothed_mask = mask & (cloth_ids_base > 0)
        clothed_pos = features_2d_base[clothed_mask]
        
        if len(naked_pos) > 0 and len(clothed_pos) > 0:
            for cloth_pt in clothed_pos:
                ax2.plot(
                    [naked_pos[0, 0], cloth_pt[0]],
                    [naked_pos[0, 1], cloth_pt[1]],
                    c=colors[subject_idx],
                    alpha=0.3,
                    linewidth=1.5,
                    zorder=1
                )
        
        subj_id, bfp_val = subject_bfp_map_base[subject_idx]
        legend_label = f'{subj_id} ({bfp_val:.1f}%)'
        
        if len(naked_pos) > 0:
            ax2.scatter(
                naked_pos[:, 0], 
                naked_pos[:, 1],
                c=[colors[subject_idx]],
                marker='*',
                s=500,
                alpha=1.0,
                edgecolors='black',
                linewidth=2.5,
                label=legend_label,
                zorder=10
            )
        
        if len(clothed_pos) > 0:
            ax2.scatter(
                clothed_pos[:, 0], 
                clothed_pos[:, 1],
                c=[colors[subject_idx]],
                marker='o',
                s=150,
                alpha=0.7,
                edgecolors='black',
                linewidth=1.0,
                zorder=5
            )

    ax2.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
    ax2.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
    ax2.set_title('Male_Base Model (Baseline)\n★ = Naked (Cloth 01), Lines connect to same subject', 
                  fontsize=16, fontweight='bold', pad=20)
    ax2.legend(loc='upper right', fontsize=10, ncol=1)
    ax2.grid(True, alpha=0.3)

    # 축 범위 동일하게 고정
    all_x = np.concatenate([features_2d_ours[:, 0], features_2d_base[:, 0]])
    all_y = np.concatenate([features_2d_ours[:, 1], features_2d_base[:, 1]])
    x_min, x_max = all_x.min(), all_x.max()
    y_min, y_max = all_y.min(), all_y.max()

    x_margin = (x_max - x_min) * 0.1
    y_margin = (y_max - y_min) * 0.1

    ax1.set_xlim(x_min - x_margin, x_max + x_margin)
    ax1.set_ylim(y_min - y_margin, y_max + y_margin)
    ax2.set_xlim(x_min - x_margin, x_max + x_margin)
    ax2.set_ylim(y_min - y_margin, y_max + y_margin)

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ 이미지 저장 완료: {save_path}")
    
    # plt.show()

# =====================================================================
# Main Execution
# =====================================================================

def main():
    NUM_ITERATIONS = 30  # 생성할 결과 개수
    
    # 설정
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")
    
    # 파일 경로
    WEIGHT_BASELINE_PATH = r"./weight/M_baseline.pth"
    WEIGHT_OURS_PATH = r"./weight/M_ours.pth"
    VAL_PATH = r"D:\bfp_ours\dataset\Val"
    
    # 모델 설정
    baseline_cfg = {
        "use_decoder": False,
        "use_nce": False,
        "use_adv": False,
        "use_pair": False
    }
    
    ours_cfg = {
        "use_decoder": True,
        "use_nce": True,
        "use_adv": True,
        "use_pair": True
    }
    
    # 모델 로드 (한 번만)
    print("\n=== Loading Models ===")
    model_baseline = ClothInvariantBFP_ResNet34(n_clothes=6, exp_cfg=baseline_cfg, pretrained=False).to(DEVICE)
    model_baseline.load_state_dict(torch.load(WEIGHT_BASELINE_PATH, map_location=DEVICE))
    model_baseline.eval()
    print(f"✓ Baseline Model loaded from: {WEIGHT_BASELINE_PATH}")
    
    model_ours = ClothInvariantBFP_ResNet34(n_clothes=6, exp_cfg=ours_cfg, pretrained=False).to(DEVICE)
    model_ours.load_state_dict(torch.load(WEIGHT_OURS_PATH, map_location=DEVICE))
    model_ours.eval()
    print(f"✓ Ours Model loaded from: {WEIGHT_OURS_PATH}")
    
    # 타임스탬프 (전체 배치용)
    batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 30번 반복
    print(f"\n{'='*60}")
    print(f"Starting {NUM_ITERATIONS} iterations...")
    print(f"{'='*60}\n")
    
    for iteration in range(1, NUM_ITERATIONS + 1):
        print(f"\n{'='*60}")
        print(f"ITERATION {iteration}/{NUM_ITERATIONS}")
        print(f"{'='*60}")
        
        # 데이터 로드 (매번 다른 랜덤 샘플)
        print("\n=== Loading Subject Data ===")
        subject_data = load_subject_images_for_tsne(
            VAL_PATH,
            num_subjects=10,
            gender="M",
            fixed_camera={"03",},
            seed=None  # 매번 다른 랜덤 샘플
        )
        
        print(f"✓ Loaded {len(subject_data)} subjects")
        print(f"✓ Total images: {len(subject_data) * 6}")
        
        bfp_values_loaded = [data[2] for data in subject_data]
        print(f"✓ BFP range: {min(bfp_values_loaded):.1f}% ~ {max(bfp_values_loaded):.1f}%")
        
        # Feature 추출
        print("\n=== Extracting Features ===")
        features_ours, labels_ours, cloth_ids_ours, subject_ids_ours, bfp_ours = extract_features(
            model_ours, subject_data, DEVICE
        )
        print(f"✓ Ours Model features: {features_ours.shape}")
        
        features_base, labels_base, cloth_ids_base, subject_ids_base, bfp_base = extract_features(
            model_baseline, subject_data, DEVICE
        )
        print(f"✓ Base Model features: {features_base.shape}")
        
        # t-SNE 적용
        print("\n=== Running t-SNE ===")
        print("Running t-SNE for Ours model...")
        tsne_ours = TSNE(n_components=2, random_state=42, perplexity=10, n_iter=1000)
        features_2d_ours = tsne_ours.fit_transform(features_ours)
        print(f"✓ Ours t-SNE complete! Shape: {features_2d_ours.shape}")
        
        print("Running t-SNE for Base model...")
        tsne_base = TSNE(n_components=2, random_state=42, perplexity=10, n_iter=1000)
        features_2d_base = tsne_base.fit_transform(features_base)
        print(f"✓ Base t-SNE complete! Shape: {features_2d_base.shape}")
        
        # 시각화 및 저장
        print("\n=== Visualizing and Saving ===")
        save_path = f"./output/M_tsne_result_{batch_timestamp}_{iteration:02d}.png"
        
        visualize_tsne(
            features_2d_ours, labels_ours, cloth_ids_ours, subject_ids_ours, bfp_ours,
            features_2d_base, labels_base, cloth_ids_base, subject_ids_base, bfp_base,
            save_path=save_path, num_subjects=10
        )
        
        print(f"✓ [{iteration}/{NUM_ITERATIONS}] 결과 이미지 저장 완료: {save_path}")
    
    print(f"\n{'='*60}")
    print(f"ALL {NUM_ITERATIONS} ITERATIONS COMPLETED!")
    print(f"{'='*60}")
    print("\n=== Summary ===")
    print("✓ 별표(★): 각 피험자의 Naked 옷 (01번)")
    print("✓ 원(●): 같은 피험자의 다른 옷들 (02~06번)")
    print("✓ 선: Naked에서 같은 피험자의 다른 옷들로 연결")
    print("✓ 같은 색깔 = 같은 피험자")
    print("✓ 선이 짧을수록 옷에 불변한 특징을 잘 학습한 것입니다.")
    print(f"\n✓ 총 {NUM_ITERATIONS}개의 결과 이미지가 ./output/ 폴더에 저장되었습니다.")
    print(f"✓ 파일명 패턴: All_tsne_result_{batch_timestamp}_XX.png")

if __name__ == "__main__":
    main()
