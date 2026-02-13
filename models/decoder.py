"""
Decoder for reconstructing naked images
"""
import torch.nn as nn


class UpBlock(nn.Module):
    """Upsampling block for decoder"""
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
    """Decoder to reconstruct naked RGB image"""
    def __init__(self, in_ch=512, out_ch=3, num_ups=5):
        super().__init__()
        ch = in_ch
        layers = []
        for _ in range(num_ups):
            layers.append(UpBlock(ch, max(ch // 2, 32)))
            ch = max(ch // 2, 32)
        layers.append(nn.Conv2d(ch, out_ch, 3, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)
