import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    alpha: Tensor | None

    def __init__(self, gamma: float = 2.0, alpha: Tensor | None = None) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(self, logits: Tensor, labels: Tensor) -> Tensor:
        log_pt = (
            F.log_softmax(logits.float(), dim=1).gather(1, labels[:, None]).squeeze(1)
        )
        pt = log_pt.exp()
        w = torch.ones_like(pt) if self.alpha is None else self.alpha[labels]
        loss: Tensor = (
            -w * (1.0 - pt).pow(self.gamma) * log_pt
        ).sum() / w.sum().clamp_min(1e-12)
        return loss


def masked_recon_mse(reconstruction: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    # Sum over the two die channels, then average over valid die positions.
    error = (reconstruction.float() - target.float()).square().sum(dim=1)
    valid = mask.to(dtype=error.dtype)
    return (error * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp_min(1)
