"""
Loss functions for training
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HuberLoss(nn.Module):
    """Huber loss for robust regression"""
    def __init__(self, delta=1.0):
        super().__init__()
        self.delta = delta
    
    def forward(self, pred, target):
        return F.huber_loss(pred, target, delta=self.delta)


def info_nce(z1, z2, temp=0.2, sid=None):
    """
    Multi-positive supervised InfoNCE loss
    
    Args:
        z1, z2: Feature vectors (B, D)
        temp: Temperature parameter
        sid: Subject IDs (B,) for grouping positives
    
    Returns:
        InfoNCE loss value
    """
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = (z1 @ z2.t()) / temp  # (B, B)
    
    if sid is not None:
        sid = sid.to(z1.device)
        pos_mask = (sid.unsqueeze(1) == sid.unsqueeze(0))  # (B, B)
    else:
        # Default: diagonal as positives
        pos_mask = torch.eye(z1.size(0), device=z1.device, dtype=torch.bool)
    
    # Log-softmax
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    
    # Average positive log probabilities
    pos_log_prob = (log_prob * pos_mask).sum(dim=1) / pos_mask.sum(dim=1).clamp_min(1)
    
    return -pos_log_prob.mean()
