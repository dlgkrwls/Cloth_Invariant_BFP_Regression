"""
Training utilities and helper functions
"""
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def grl_lambda_schedule(step, total_steps, max_lambda=1.0):
    """
    Gradient Reversal Layer lambda scheduling
    Gradually increases from 0 to max_lambda
    """
    p = step / float(total_steps)
    return max_lambda * (2.0 / (1.0 + np.exp(-5 * p)) - 1.0)


def mae(pred, target):
    """Mean Absolute Error"""
    return (pred - target).abs().mean().item()


def mape(pred, target):
    """Mean Absolute Percentage Error"""
    return ((pred - target).abs() / (target.abs().clamp_min(1e-6))).mean().item() * 100.0


def msd(pred, target):
    """Mean Signed Difference"""
    return (pred - target).mean().item()
