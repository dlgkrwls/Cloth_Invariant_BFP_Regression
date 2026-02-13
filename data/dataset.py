import os
import re
import glob
import pandas as pd
import torch
from PIL import Image
from typing import Optional, Mapping, Dict, Iterable
from torch.utils.data import Dataset
from torchvision import transforms
from collections import defaultdict
from torch.utils.data import DataLoader
class TposeBFPDataset(Dataset):
    """
    여성만 사용:
      - train:  루트 하위의 'TS_F*' 폴더들만 스캔
      - valid:  루트 하위의 'VS_F*' 폴더들만 스캔
    파일명 규칙:
      '{pose:2d}_{cloth:2d}_F{sid}_{view:2d}.jpg'  예) 03_05_F009_18.jpg
    페어링:
      - pose == '03'(T-pose)만 사용
      - 같은 피험자(sid) & 같은 view 에서
        나체(cloth=='00')와 의복(cloth!='00')을 1:1 페어로 생성

    반환:
      img_naked, img_clothed, bfp, clothing_id, camera_id, subject_id
    """
    _NAME_RE = re.compile(
        r'^(?P<pose>\d{2})_(?P<cloth>\d{2})_(?P<sex>[FM])(?P<sid>\d+?)_(?P<view>\d{2})\.(jpg|jpeg|png)$',
        flags=re.IGNORECASE
    )

    def __init__(self,
                 root_dir: str,
                 mode: str = "train",
                 image_size: int = 224,
                 allowed_views=None,            # 예: {"01","02","03","04","05","06","29","30","31","32"}
                 normalize: bool = True,
                 naked_code: str = "01",
                 verbose: bool = True,
                 clothing2id: Optional[dict[str, int]] = None,
                 camera2id:  Optional[dict[str, int]] = None):
        super().__init__()
        assert mode in ("train", "valid")
        self.root_dir = root_dir
        self.mode = mode
        self.naked_code = naked_code

        # # 사용할 카메라 뷰 제한
        # if allowed_views is None:
        #     allowed_views = {f"{i:02d}" for i in [1,2,3,4,5,6,29,30,31,32]}
        self.allowed_views = set(allowed_views)

        # 이미지 변환
        tfm = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        if normalize:
            tfm.append(transforms.Normalize(mean=[0.485,0.456,0.406],
                                            std=[0.229,0.224,0.225]))
        self.transform = transforms.Compose(tfm)

        # # 상위 폴더 접두(여성 전용)
        # prefix = "TS_M"
        # # 상위 폴더 접두(중립)
        # # prefix = "TS_" if mode == "train" else "VS_"
        # if verbose:
        #     print(f"[TposeBFPDataset] mode={mode} prefix={prefix}")

        # (sid, view) 버킷: naked 1개 + others(여러 의복)
        buckets = defaultdict(lambda: {"naked": None, "others": []})
        # 피험자별 BFP
        subject_bfp = {}

        # 1) 상위 'TS_F*' 또는 'VS_F*' 폴더들만 순회
        for ds in sorted(os.listdir(root_dir)):

            if not ds.startswith("TS_"):
                continue
            ds_path = os.path.join(root_dir, ds)
            if not os.path.isdir(ds_path):
                continue

            # 2) 그 안의 피험자 폴더들(F009, F010, …)
            for person_id in sorted(os.listdir(ds_path)):
                print('person_id',person_id)
                if ds.startswith("TS_M") and not person_id.startswith("M"):
                    continue
                if ds.startswith("TS_F") and not person_id.startswith("F"):
                    continue

                person_path = os.path.join(ds_path, person_id)
                if not os.path.isdir(person_path):
                    continue

                # CSV/BFP
                csv_path = os.path.join(person_path, "csv", f"{person_id}.csv")
                img_dir  = os.path.join(person_path, "remove")
                if not (os.path.exists(csv_path) and os.path.isdir(img_dir)):
                    continue

                bfp = self._read_bfp(csv_path)
                if bfp is None:
                    if verbose:
                        print(f"⚠️ BFP 읽기 실패: {csv_path}")
                    continue
                subject_bfp[person_id] = float(bfp)

                # 3) T-pose(03_*.jpg/…JPG/…PNG)만 스캔
                # files = []
                # for ext in ("*.jpg","*.JPG","*.jpeg","*.JPEG","*.png","*.PNG"):
                #     files.extend(glob.glob(os.path.join(img_dir, "03_" + ext)))
                files = glob.glob(os.path.join(img_dir, "*"))
                files = [p for p in files if self._NAME_RE.match(os.path.basename(p))]

                # 4) 파일명 파싱 → (pose, cloth, Fsid, view)
                for p in files:
                    m = self._NAME_RE.match(os.path.basename(p))
                    if not m:
                        continue
                    pose = m.group("pose")
                    cloth = m.group("cloth")
                    sid   = person_id
                    print('sid', sid)
                    view  = m.group("view")

                    # T-pose만
                    if pose != "03":
                        continue
                    # 뷰 필터
                    if view not in self.allowed_views:
                        continue

                    key = (sid, view)
                    if cloth == self.naked_code:
                        if buckets[key]["naked"] is None:
                            buckets[key]["naked"] = p
                    else:
                        buckets[key]["others"].append((p, cloth))

        # 5) 페어 생성
        self.samples = []
        for (sid, view), group in buckets.items():
            naked_path = group["naked"]
            others = group["others"]

            if not naked_path or len(others) < 5:
                continue

            for cloth_path, cloth_code in others:
                self.samples.append({
                    "sid": sid,
                    "view": view,
                    "naked_path": naked_path,
                    "cloth_path": cloth_path,
                    "cloth_code": cloth_code,         # 예: "05"
                    "bfp": subject_bfp.get(sid, None)
                })

        # 6) vocab 매핑(의복/카메라)
        if clothing2id is None:
            cloth_codes = sorted({s["cloth_code"] for s in self.samples} | {self.naked_code})
            self.clothing2id = {c:i for i,c in enumerate(cloth_codes)}
        else:
            self.clothing2id = dict(clothing2id)

        if camera2id is None:
            cam_codes = sorted({s["view"] for s in self.samples})
            self.camera2id = {v:i for i,v in enumerate(cam_codes)}
        else:
            self.camera2id = dict(camera2id)

        self.sid2idx = {sid: i for i, sid in enumerate(sorted({s["sid"] for s in self.samples}))}

        if verbose:
            n_subj = len({s["sid"] for s in self.samples})
            print(f"[{mode}] total pairs={len(self.samples)} subjects={n_subj} "
                  f"(views used={sorted(self.allowed_views)})")

    # ----------------- helpers -----------------
    def _read_bfp(self, csv_path: str):
        """
        CSV에서 BFP 읽기.
        기본: encoding='utf-8-sig', header=1, '체지방율' 우선
        예비: header=0 또는 'BFP' 등의 대체 컬럼 시도
        """
        # try:
        #     df = pd.read_csv(csv_path, encoding="latin1", header=1)
        # except Exception:
        #     df = pd.read_csv(csv_path, encoding="utf-8-sig", header=0)
        # for col in ["체지방율", "BFP", "body_fat", "BodyFat", "bodyfat"]:
        #     if col in df.columns:
        #         v = str(df[col].values[0]).replace("%", "")
        #         try:
        #             return float(v)
        #         except Exception:
        #             pass
        # return None

        df = pd.read_csv(csv_path, encoding="latin1")
        print(f'{csv_path},df.columns',df.iloc[1, -4])
        bfp = float(df.iloc[1, -4])

        return bfp

    # ----------------- required -----------------
    def __len__(self):
        print('len(self.samples)',len(self.samples))
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        # 이미지 로드
        # print("rec['naked_path']",rec['naked_path'])
        # print("rec['cloth_path']",rec['cloth_path'])
        img_n = Image.open(rec["naked_path"]).convert("RGB")
        img_c = Image.open(rec["cloth_path"]).convert("RGB")
        img_n = self.transform(img_n)
        img_c = self.transform(img_c)

        # 라벨
        bfp = torch.tensor([float(rec["bfp"]) if rec["bfp"] is not None else -1.0], dtype=torch.float32)
        clothing_id = torch.tensor(self.clothing2id[rec["cloth_code"]], dtype=torch.long)
        camera_id   = torch.tensor(self.camera2id[rec["view"]], dtype=torch.long)
        sid = rec["sid"]

        subject_idx = torch.tensor(self.sid2idx[sid], dtype=torch.long)
        return img_n, img_c, bfp, clothing_id, camera_id, sid, subject_idx


class TPoseValidDataset(Dataset):
    _NAME_RE = re.compile(
        r'^(?P<pose>\d{2})_(?P<cloth>\d{2})_(?P<sex>[FM])(?P<sid>\d+?)_(?P<view>\d{2})\.(jpg|jpeg|png)$',
        flags=re.IGNORECASE
    )

    def __init__(self,
                 root_dir: str,
                 image_size: int = 224,
                 allowed_views: Optional[Iterable[str]] = None,  # {"01","02",...}
                 normalize: bool = True,
                 naked_codes: Optional[Iterable[str]] = None,     # {"00","01"} 등
                 verbose: bool = True):
        super().__init__()
        self.root_dir = root_dir

        # if allowed_views is None:
        #     allowed_views = {f"{i:02d}" for i in [1,2,3,4,5,6,29,30,31,32]}
        self.allowed_views = set(allowed_views)

        if naked_codes is None:
            naked_codes = {"01"}
        self.naked_codes = set(naked_codes)

        tfm = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
        if normalize:
            tfm.append(transforms.Normalize(mean=[0.485,0.456,0.406],
                                            std=[0.229,0.224,0.225]))
        self.transform = transforms.Compose(tfm)

        self.samples = []

        for ds in sorted(os.listdir(root_dir)):
            if not  ds.startswith("TS_"):
                continue
            ds_path = os.path.join(root_dir, ds)
            if not os.path.isdir(ds_path):
                continue

            for person_id in sorted(os.listdir(ds_path)):
                if ds.startswith("TS_M") and not person_id.startswith("M"):
                    continue
                if ds.startswith("TS_F") and not person_id.startswith("F"):
                    continue
                person_path = os.path.join(ds_path, person_id)
                if not os.path.isdir(person_path):
                    continue

                csv_path = os.path.join(person_path, "csv", f"{person_id}.csv")
                img_dir = os.path.join(person_path, "remove")
                if not (os.path.exists(csv_path) and os.path.isdir(img_dir)):
                    continue

                bfp = self._read_bfp(csv_path)

                if bfp is None:
                    if verbose:
                        print(f"⚠️ BFP 읽기 실패: {csv_path}")
                    continue
                bfp = float(bfp)

                files = glob.glob(os.path.join(img_dir, "*"))
                files = [p for p in files if self._NAME_RE.match(os.path.basename(p))]

                for p in files:
                    name = os.path.basename(p)
                    m = self._NAME_RE.match(name)

                    if not m:
                        continue

                    pose = m.group("pose")
                    cloth = m.group("cloth")
                    sid_n = m.group("sid")
                    view = m.group("view")

                    if pose != "03":
                        continue
                    if view not in self.allowed_views:
                        continue

                    sid = person_id
                    is_naked = cloth in self.naked_codes

                    self.samples.append({
                        "img_path": p,
                        "bfp": bfp,
                        "sid": sid,
                        "cloth_code": cloth,
                        "view": view,
                        "is_naked": is_naked
                    })
        if verbose:
            n_subj = len({s["sid"] for s in self.samples})
            n_naked = sum(1 for s in self.samples if s["is_naked"])
            n_cloth = len(self.samples) - n_naked
            print(f"[VAL] total images={len(self.samples)} | subjects={n_subj} | naked={n_naked} | clothed={n_cloth}")

    def _read_bfp(self, csv_path: str):
        """
        CSV에서 BFP 읽기.
        기본: encoding='utf-8-sig', header=1, '체지방율' 우선
        예비: header=0 또는 'BFP' 등의 대체 컬럼 시도
        """
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", header=1)
        except Exception:
            df = pd.read_csv(csv_path, encoding="utf-8-sig", header=0)
        for col in ["체지방율", "BFP", "body_fat", "BodyFat", "bodyfat"]:
            if col in df.columns:
                v = str(df[col].values[0]).replace("%", "")
                try:
                    return float(v)
                except Exception:
                    pass
        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]
        img = Image.open(rec["img_path"]).convert("RGB")
        img = self.transform(img)

        bfp = torch.tensor([rec["bfp"]], dtype=torch.float32)

        # clothing_id = torch.tensor(int(rec["cloth_code"]), dtype=torch.long)
        # camera_id   = torch.tensor(int(rec["view"]), dtype=torch.long)
        is_naked = torch.tensor(rec["is_naked"], dtype=torch.bool)
        sid = rec["sid"]

        return img, bfp, is_naked, sid


# if __name__ == '__main__':
#     ROOT = r"E:/BFP/BodyMeasurement/data/Training/orig_data"
#
#     allowed = {f"{i:02d}" for i in [1,2,3,4]}
#
#     # --- TRAIN: TS_F* 만 사용 ---
#     train_ds = TposeBFPDataset(
#         root_dir=ROOT,
#         mode="train",              # → TS_F* 폴더만 스캔
#         image_size=416,
#         allowed_views=allowed,
#         normalize=True,
#         naked_code="00",           # 나체 코드
#         verbose=True
#     )
#     print('train_ds.clothing2id',train_ds.clothing2id)
#     # --- VALID: VS_F* 만 사용 ---
#     valid_ds = TPoseValidDataset(
#         root_dir=ROOT.replace("Training", "Validation"),  # 유효셋 루트가 다르면 경로만 바꿔줘
#         image_size=416,
#         allowed_views=allowed,
#         normalize=True,
#         naked_codes="00",
#         verbose=True
#     )
#
#
#     a = TposeBFPDataset(
#         root_dir=ROOT,
#         mode="train",              # → TS_F* 폴더만 스캔
#         image_size=416,
#         allowed_views=allowed,
#         normalize=True,
#         naked_code="00",           # 나체 코드
#         verbose=True
#     ).__getitem__(777)
#     dl = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)
#     x_n, x_c, bfp, cloth_id, cam_id, sid = next(iter(dl))
