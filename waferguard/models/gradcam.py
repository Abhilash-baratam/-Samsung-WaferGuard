import torch
from torch import Tensor
from torch.nn import functional as F

from waferguard.models.network import WaferNetHybrid, WaferOutput


def heatmap_from_maps(maps: Tensor, gradients: Tensor) -> Tensor:
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    raw = (maps * weights).sum(dim=1, keepdim=True).relu()
    resized = F.interpolate(raw, (64, 64), mode="bilinear", align_corners=False)
    lo = resized.amin(dim=(2, 3), keepdim=True)
    hi = resized.amax(dim=(2, 3), keepdim=True)
    return ((resized - lo) / (hi - lo).clamp_min(1e-12)).squeeze(1)


@torch.inference_mode()
def gradcam(model: WaferNetHybrid, x: Tensor) -> tuple[Tensor, Tensor]:
    model.eval()
    maps = model.encode(x)
    logits = model.classify(maps)
    predicted = logits.argmax(dim=1)
    spatial_area = maps.shape[2] * maps.shape[3]
    classifier_weights = model.classifier.weight.index_select(0, predicted)
    gradient = classifier_weights[:, :, None, None] / spatial_area
    heatmap = heatmap_from_maps(maps, gradient)
    return heatmap, predicted


@torch.inference_mode()
def forward_with_gradcam(
    model: WaferNetHybrid,
    x: Tensor,
    sensors: Tensor,
    cam_indices: Tensor | None = None,
) -> tuple[WaferOutput, Tensor, Tensor]:
    model.eval()
    maps = model.encode(x)
    logits = model.classify(maps)
    predicted = logits.argmax(dim=1)
    if cam_indices is None:
        selected_indices = torch.arange(maps.shape[0], device=maps.device)
    else:
        selected_indices = cam_indices.to(device=maps.device, dtype=torch.long)
        if (
            selected_indices.ndim != 1
            or ((selected_indices < 0) | (selected_indices >= maps.shape[0])).any()
        ):
            raise ValueError("CAM indices must identify rows in the input batch")
    selected_maps = maps.index_select(0, selected_indices)
    selected_predictions = predicted.index_select(0, selected_indices)
    spatial_area = maps.shape[2] * maps.shape[3]
    classifier_weights = model.classifier.weight.index_select(0, selected_predictions)
    gradient = classifier_weights[:, :, None, None] / spatial_area
    heatmap = heatmap_from_maps(selected_maps, gradient)

    z = maps.mean(dim=(2, 3))
    recon = model.decoder(maps)
    severity = model.fusion(torch.cat((z, sensors), dim=1)).squeeze(1)
    return WaferOutput(logits, recon, severity, z), heatmap, selected_predictions


@torch.enable_grad()
def gradcam_autograd_reference(
    model: WaferNetHybrid, x: Tensor
) -> tuple[Tensor, Tensor]:
    model.eval()
    maps = model.encode(x)
    logits = model.classify(maps)
    predicted = logits.argmax(dim=1)
    selected = logits.gather(1, predicted[:, None]).sum()
    gradients = torch.autograd.grad(selected, maps)[0]
    heatmap = heatmap_from_maps(maps.detach(), gradients.detach())
    return heatmap, predicted.detach()


def peak_hits(heatmap: Tensor, failures: Tensor) -> Tensor:
    peak = heatmap.flatten(1).argmax(dim=1)
    hits = failures.flatten(1).gather(1, peak[:, None]).squeeze(1) > 0
    return hits & (heatmap.flatten(1).amax(dim=1) > 0)
