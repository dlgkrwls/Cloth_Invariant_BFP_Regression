import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34
# -----------------------------
# Gradient Reversal Layer (for adversarial invariance)
# -----------------------------
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None

def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)

# -----------------------------
# ResNet34 encoder (feature extractor up to layer4)
# -----------------------------
class ResNet34Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        try:
            from torchvision.models import ResNet34_Weights
            weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = resnet34(weights=weights)
        except ImportError:
            backbone = resnet34(pretrained=pretrained)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.out_channels = 512  # 마지막 채널 수

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

# -----------------------------
# Decoder: up-conv to reconstruct naked RGB (3xH x W)
# -----------------------------
class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )
    def forward(self, x):
        return self.block(x)

class NakedDecoder(nn.Module):
    def __init__(self, in_ch=512, out_ch=3, num_ups=5):
        super().__init__()
        # 13->26->52->104->208->416 (for 5 up-sampling steps)
        ch = in_ch
        layers = []
        for _ in range(num_ups):
            layers.append(UpBlock(ch, max(ch // 2, 32)))
            ch = max(ch // 2, 32)
        layers.append(nn.Conv2d(ch, out_ch, 3, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


# -----------------------------
# Heads: projection for contrastive, BFP regression, adversaries
# -----------------------------
class ProjectionHead(nn.Module):
    def __init__(self, in_ch=512, hid=512, out=128):
        super().__init__()
        # Conv1x1 기반 MLP (GN/BN 사용 가능)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch, hid, 1, bias=False),
            nn.LayerNorm([hid, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, out, 1, bias=True),
        )
    def forward(self, feat):
        x = self.pool(feat)
        x = self.mlp(x).squeeze(-1).squeeze(-1)  # (B, out)
        return x

class BFPHead(nn.Module):
    def __init__(self, in_ch=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(in_ch) ## 추가
        self.fc = nn.Linear(in_ch, 1)
    def forward(self, feat):
        x = self.pool(feat).flatten(1)
        x = self.norm(x)  ## 추가
        return self.fc(x)

class AdvClassifier(nn.Module):
    def __init__(self, in_ch=512, n_classes=6):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_ch, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_classes),
        )
    def forward(self, feat):
        x = self.pool(feat).flatten(1)
        return self.mlp(x)
    

class DarknetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DarknetBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels * 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels * 2)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x += residual
        return x
class Darknet53(nn.Module):
    def __init__(self):
        super(Darknet53, self).__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1),

            # Downsample
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1),
            DarknetBlock(64, 32),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1),
            *[DarknetBlock(128, 64) for _ in range(2)],

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1),
            *[DarknetBlock(256, 128) for _ in range(8)],

            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1),
            *[DarknetBlock(512, 256) for _ in range(8)],

            nn.Conv2d(512, 1024, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1),
            *[DarknetBlock(1024, 512) for _ in range(4)]
        )

    def forward(self, x):
        return self.layers(x)  # 출력: (B, 1024, 13, 13)

# class AdvClassifier(nn.Module):
#     def __init__(self, in_ch=512, n_classes=5):
#         super().__init__()
#         self.pool = nn.AdaptiveAvgPool2d(1)
#         self.mlp = nn.Sequential(
#             nn.Linear(in_ch, 256),
#             nn.ReLU(inplace=True),
#             nn.Linear(256, n_classes),
#         )
#     def forward(self, feat):
#         x = self.pool(feat).flatten(1)
#         return self.mlp(x)

# -----------------------------
# Full model (Darknet53 backbone)
# -----------------------------
class ClothInvariantBFP_Darknet53(nn.Module):
    """
    공유 인코더(Darknet53)로부터:
      - 나체 복원 디코더: D(E(x)) -> naked image
      - 대비학습용 프로젝션: z_proj = Proj(E(x))
      - BFP 회귀: bfp = g(E(x))
      - (옵션) 의복/카메라 분류기: Adv heads via GRL
    forward_single / forward_pair 제공 (학습 루프/손실은 외부에서 구성)
    """
    def __init__(self, n_clothes=6, n_cameras=30, use_camera_adv=False, exp_cfg=None):
        super().__init__()

        self.cfg = exp_cfg
        self.encoder = Darknet53()  # 1024 channels, 13x13
        C = 1024  # Darknet53 output channels
        
        self.decoder = NakedDecoder(in_ch=C)
        self.proj = ProjectionHead(in_ch=C, hid=512, out=128)
        self.bfp_head = BFPHead(in_ch=C)

        if self.cfg["use_decoder"]:
            self.decoder = NakedDecoder(C)
        else:
            self.decoder = None

        if self.cfg["use_nce"]:
            self.proj = ProjectionHead(C, hid=512, out=128)
        else:
            self.proj = None

        if self.cfg["use_adv"]:
            self.cloth_adv = AdvClassifier(C, n_clothes)
        else:
            self.cloth_adv = None

    @torch.no_grad()
    def feature_shape(self, H=416, W=416):
        return (1024, H // 32, W // 32)

    def forward_single(self, x, grl_lambda=1.0, clothing_id=None, camera_id=None, adv_train=False):
        feat = self.encoder(x)  # (B, 1024, ~13, ~13)

        out = {
            "feat": feat,
            "bfp": self.bfp_head(feat),
        }

        if self.cfg["use_decoder"]:
            out["recon_naked"] = self.decoder(feat)

        if self.cfg["use_nce"]:
            out["proj"] = self.proj(feat)

        if self.cfg["use_adv"] and adv_train:
            z = self.cloth_adv.pool(feat)
            z_rev = grad_reverse(z, grl_lambda)
            out["cloth_logits"] = self.cloth_adv.mlp(z_rev.flatten(1))

        return out

    def forward_pair(self, x_n, x_c, **kwargs):
        assert self.cfg["use_pair"], "Pair forward disabled in baseline"
        return (
            self.forward_single(x_n, **kwargs),
            self.forward_single(x_c, **kwargs)
        )


# -----------------------------
# Full model (ResNet34 backbone)
# -----------------------------
class ClothInvariantBFP_ResNet34(nn.Module):
    """
    공유 인코더(ResNet34)로부터:
      - 나체 복원 디코더: D(E(x)) -> naked image
      - 대비학습용 프로젝션: z_proj = Proj(E(x))
      - BFP 회귀: bfp = g(E(x))
      - (옵션) 의복/카메라 분류기: Adv heads via GRL
    forward_single / forward_pair 제공 (학습 루프/손실은 외부에서 구성)
    """
    def __init__(self, n_clothes=6, n_cameras=30, use_camera_adv=False, exp_cfg = None, pretrained=True):
        super().__init__()

        self.cfg = exp_cfg
        self.encoder = ResNet34Encoder(pretrained=pretrained)
        C = self.encoder.out_channels  # 512
        self.decoder = NakedDecoder(in_ch=C)
        self.proj = ProjectionHead(in_ch=C, hid=512, out=128)
        self.bfp_head = BFPHead(in_ch=C)

        if self.cfg["use_decoder"]:
            self.decoder = NakedDecoder(C)
        else:
            self.decoder = None

        if self.cfg["use_nce"]:
            self.proj = ProjectionHead(C)
        else:
            self.proj = None

        if self.cfg["use_adv"]:
            self.cloth_adv = AdvClassifier(C, n_clothes)
        else:
            self.cloth_adv = None

        # adversarial heads (optional)
        # self.cloth_adv = AdvClassifier(in_ch=C, n_classes=n_clothes)
        # self.use_camera_adv = use_camera_adv
        # if use_camera_adv:
        #     self.cam_adv = AdvClassifier(in_ch=C, n_classes=n_cameras)

    @torch.no_grad()
    def feature_shape(self, H=416, W=416):
        return (self.encoder.out_channels, H // 32, W // 32)

    def forward_single(self, x, grl_lambda=1.0, clothing_id=None, camera_id=None, adv_train=False):
        feat = self.encoder(x)                 # (B, 512, ~13, ~13)

        out = {
            "feat" : feat,
            "bfp" : self.bfp_head(feat),
        }

        if self.cfg["use_decoder"]:
            out["recon_naked"] = self.decoder(feat)

        if self.cfg["use_nce"]:
            out["proj"] = self.proj(feat)

        if self.cfg["use_adv"] and adv_train:
            z = self.cloth_adv.pool(feat)
            z_rev = grad_reverse(z, grl_lambda)
            out["cloth_logits"] = self.cloth_adv.mlp(z_rev.flatten(1))

        # z_proj = self.proj(feat)               # (B, 128)
        # bfp = self.bfp_head(feat)              # (B, 1)
        # recon_naked = self.decoder(feat)       # (B, 3, H, W)
        #
        # out = {
        #     "feat": feat,
        #     "proj": z_proj,
        #     "bfp": bfp,
        #     "recon_naked": recon_naked,
        # }
        #
        # if adv_train:
        #     z = self.cloth_adv.pool(feat)  # (B,512,1,1)
        #     z_rev = grad_reverse(z, grl_lambda)
        #     logits = self.cloth_adv.mlp(z_rev.flatten(1))  # 직접 mlp 호출
        #     out["cloth_logits"] = logits
        #     # if self.use_camera_adv and camera_id is not None:
        #     #     out["cam_logits"] = self.cam_adv(z_rev)
        return out

    # def forward_pair(self, x_naked, x_cloth, grl_lambda=1.0, adv_train=True, clothing_id=None, camera_id=None):
    #     out_n = self.forward_single(x_naked, grl_lambda, clothing_id, camera_id, adv_train)
    #     out_c = self.forward_single(x_cloth, grl_lambda, clothing_id, camera_id, adv_train)
    #     return out_n, out_c

    def forward_pair(self, x_n, x_c, **kwargs):
        assert self.cfg["use_pair"], "Pair forward disabled in baseline"
        return (
            self.forward_single(x_n, **kwargs),
            self.forward_single(x_c, **kwargs)
        )