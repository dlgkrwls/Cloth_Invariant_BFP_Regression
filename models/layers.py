"""
Gradient Reversal Layer for adversarial domain adaptation
"""
import torch


class GradReverse(torch.autograd.Function):
    """Gradient Reversal Layer"""
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd=1.0):
    """Apply gradient reversal"""
    return GradReverse.apply(x, lambd)
