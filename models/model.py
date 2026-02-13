"""
Main model combining encoder, decoder, and prediction heads
"""
import torch
import torch.nn as nn

from .encoder import ResNet34Encoder, Darknet53Encoder
from .decoder import NakedDecoder
from .heads import ProjectionHead, BFPHead, AdvClassifier
from .layers import grad_reverse


class ClothInvariantBFP(nn.Module):
    """
    Cloth-Invariant BFP Estimation Model
    
    Features:
    - Shared encoder (ResNet34 or Darknet53)
    - Naked image reconstruction decoder
    - Contrastive learning projection head
    - BFP regression head
    - Optional adversarial clothing/camera classifiers
    """
    def __init__(
        self,
        encoder_type="darknet53",
        n_clothes=6,
        n_cameras=30,
        use_camera_adv=False,
        exp_cfg=None,
        pretrained=True
    ):
        super().__init__()
        
        self.cfg = exp_cfg or {}
        
        # Select encoder
        if encoder_type.lower() == "resnet34":
            self.encoder = ResNet34Encoder(pretrained=pretrained)
        elif encoder_type.lower() == "darknet53":
            self.encoder = Darknet53Encoder()
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")
        
        C = self.encoder.out_channels
        
        # Core heads
        self.bfp_head = BFPHead(in_ch=C)
        
        # Optional components based on experiment configuration
        if self.cfg.get("use_decoder", False):
            self.decoder = NakedDecoder(in_ch=C)
        else:
            self.decoder = None
        
        if self.cfg.get("use_nce", False):
            self.proj = ProjectionHead(in_ch=C, hid=512, out=128)
        else:
            self.proj = None
        
        if self.cfg.get("use_adv", False):
            self.cloth_adv = AdvClassifier(C, n_clothes)
            if use_camera_adv:
                self.cam_adv = AdvClassifier(C, n_cameras)
            else:
                self.cam_adv = None
        else:
            self.cloth_adv = None
            self.cam_adv = None

    @torch.no_grad()
    def feature_shape(self, H=416, W=416):
        """Get feature map shape"""
        return (self.encoder.out_channels, H // 32, W // 32)

    def forward_single(
        self,
        x,
        grl_lambda=1.0,
        clothing_id=None,
        camera_id=None,
        adv_train=False
    ):
        """Forward pass for a single image"""
        feat = self.encoder(x)
        
        out = {
            "feat": feat,
            "bfp": self.bfp_head(feat),
        }
        
        if self.cfg.get("use_decoder", False) and self.decoder is not None:
            out["recon_naked"] = self.decoder(feat)
        
        if self.cfg.get("use_nce", False) and self.proj is not None:
            out["proj"] = self.proj(feat)
        
        if self.cfg.get("use_adv", False) and adv_train and self.cloth_adv is not None:
            z = self.cloth_adv.pool(feat)
            z_rev = grad_reverse(z, grl_lambda)
            out["cloth_logits"] = self.cloth_adv.mlp(z_rev.flatten(1))
            
            if self.cam_adv is not None and camera_id is not None:
                out["cam_logits"] = self.cam_adv.mlp(z_rev.flatten(1))
        
        return out

    def forward_pair(self, x_n, x_c, **kwargs):
        """Forward pass for paired naked and clothed images"""
        assert self.cfg.get("use_pair", True), "Pair forward disabled in baseline mode"
        return (
            self.forward_single(x_n, **kwargs),
            self.forward_single(x_c, **kwargs)
        )
