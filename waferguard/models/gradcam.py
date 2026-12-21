import torch
from torch import Tensor
from torch.nn import functional as F

from waferguard.models.network import WaferNetHybrid


def heatmap_from_maps(maps: Tensor, gradients: Tensor) -> Tensor:
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    raw = (maps * weights).sum(dim=1, keepdim=True).relu()
    resized = F.interpolate(raw, (64, 64), mode="bilinear", align_corners=False)
    lo = resized.amin(dim=(2, 3), keepdim=True)
    hi = resized.amax(dim=(2, 3), keepdim=True)
    return ((resized - lo) / (hi - lo).clamp_min(1e-12)).squeeze(1)


@torch.enable_grad()
def gradcam(model: WaferNetHybrid, x: Tensor) -> tuple[Tensor, Tensor]:
    model.eval()
    maps = model.encode(x)
    logits = model.classify(maps)
    predicted = logits.argmax(dim=1)
    selected = logits.gather(1, predicted[:, None]).sum()
    gradient = torch.autograd.grad(selected, maps)[0]
    heatmap = heatmap_from_maps(maps.detach(), gradient.detach())
    return heatmap, predicted.detach()


def peak_hits(heatmap: Tensor, failures: Tensor) -> Tensor:
    peak = heatmap.flatten(1).argmax(dim=1)
    hits = failures.flatten(1).gather(1, peak[:, None]).squeeze(1) > 0
    return hits & (heatmap.flatten(1).amax(dim=1) > 0)
