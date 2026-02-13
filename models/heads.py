"""
Prediction heads for BFP, projection, and adversarial classifiers
"""
import torch.nn as nn


class ProjectionHead(nn.Module):
    """Projection head for contrastive learning"""
    def __init__(self, in_ch=512, hid=512, out=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch, hid, 1, bias=False),
            nn.LayerNorm([hid, 1, 1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, out, 1, bias=True),
        )
    
    def forward(self, feat):
        x = self.pool(feat)
        x = self.mlp(x).squeeze(-1).squeeze(-1)
        return x


class BFPHead(nn.Module):
    """BFP regression head"""
    def __init__(self, in_ch=512):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(in_ch)
        self.fc = nn.Linear(in_ch, 1)
    
    def forward(self, feat):
        x = self.pool(feat).flatten(1)
        x = self.norm(x)
        return self.fc(x)


class AdvClassifier(nn.Module):
    """Adversarial classifier for domain adaptation"""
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
