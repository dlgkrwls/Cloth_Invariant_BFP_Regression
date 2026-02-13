import os
import re
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine,euclidean
from tqdm import tqdm
from model import ClothInvariantBFP_ResNet34

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

########################################
# Dataset loader (camera fixed)
########################################
def load_subject_images_fixed_cam(root_dir, num_subjects, gender, fixed_camera):
    pose_code = "03"
    valid_clothes = {f"{i:02}" for i in range(1, 7)}
    subjects_data = {}

    if gender == "F":
        top_folders = [x for x in os.listdir(root_dir) if "F" in x]
    elif gender == "M":
        top_folders = [x for x in os.listdir(root_dir) if "M" in x]
    else:
        top_folders = [x for x in os.listdir(root_dir) if ("F" in x or "M" in x)]

    for folder in sorted(top_folders):
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        for subject in os.listdir(folder_path):
            img_dir = os.path.join(folder_path, subject, "remove")
            if not os.path.isdir(img_dir):
                continue

            cloth_imgs = {}
            for file in os.listdir(img_dir):
                m = re.match(r"(\d{2})_(\d{2})_([FM]\d{3})_(\d{2})\.jpg", file)
                if not m:
                    continue

                pose, cloth_id, pid, cam_id = m.groups()
                if pose != pose_code or cloth_id not in valid_clothes or cam_id != fixed_camera:
                    continue

                cloth_imgs[int(cloth_id)] = os.path.join(img_dir, file)

            if len(cloth_imgs) == 6:
                subjects_data[subject] = [cloth_imgs[i] for i in range(1, 7)]

            if len(subjects_data) >= num_subjects:
                break

        if len(subjects_data) >= num_subjects:
            break

    return list(subjects_data.items())


########################################
# Feature extraction
########################################
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def extract_features(model, subject_data):
    feats, labels = [], []

    model.eval()
    with torch.no_grad():
        for sid, (_, img_paths) in enumerate(tqdm(subject_data)):
            for img_path in img_paths:
                img = Image.open(img_path).convert("RGB")
                img = transform(img).unsqueeze(0).to(DEVICE)
                f = model.encoder(img)
                f = F.adaptive_avg_pool2d(f, 1).squeeze().cpu().numpy()
                feats.append(f)
                labels.append(sid)

    feats = np.array(feats)
    feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
    return feats, np.array(labels)


########################################
# 6C2 intra distance
########################################
def compute_6c2_intra_distance(features, labels):
    dists = []
    for s in np.unique(labels):
        f = features[labels == s]  # [6, 512]
        for i in range(6):
            for j in range(i + 1, 6):
                dists.append(euclidean(f[i], f[j]))
    return np.mean(dists)


########################################
# Main evaluation loop
########################################
VAL_PATH = r"D:\bfp_ours\dataset\Val"
CAM_IDS = ["01", "02", "03", "04", "05", "06", "29", "30", "31", "32"]

WEIGHT_BASE = r"./weight/baseline_all.pth"
WEIGHT_OURS = r"./weight/ours_all.pth"

baseline_cfg = {
    "use_decoder": False,
    "use_nce": False,
    "use_adv": False,
    "use_pair": False
}

# Ours 모델 설정 (adversarial 사용)
ours_cfg = {
    "use_decoder": True,
    "use_nce": True,
    "use_adv": True,
    "use_pair": True
}

model_base = ClothInvariantBFP_ResNet34(n_clothes=6, exp_cfg=baseline_cfg, pretrained=False).to(DEVICE)
model_base.load_state_dict(torch.load(WEIGHT_BASE, map_location=DEVICE))

model_ours = ClothInvariantBFP_ResNet34(n_clothes=6, exp_cfg=ours_cfg, pretrained=False).to(DEVICE)
model_ours.load_state_dict(torch.load(WEIGHT_OURS, map_location=DEVICE))

records = []

for cam in CAM_IDS:
    print(f"\nProcessing Camera {cam}")

    subject_data = load_subject_images_fixed_cam(
        VAL_PATH, num_subjects=200000, gender="All", fixed_camera=cam
    )

    feats_base, labels = extract_features(model_base, subject_data)
    feats_ours, _ = extract_features(model_ours, subject_data)

    intra_base = compute_6c2_intra_distance(feats_base, labels)
    intra_ours = compute_6c2_intra_distance(feats_ours, labels)

    records.append({
        "camera": cam,
        "baseline_6c2": intra_base,
        "ours_6c2": intra_ours,
        "improvement_%": (intra_base - intra_ours) / intra_base * 100
    })

########################################
# Save CSV
########################################
df = pd.DataFrame(records)
df.to_csv("ALL_result.csv", index=False)
print("\nSaved camera-wise 6C2 results to CSV.")
