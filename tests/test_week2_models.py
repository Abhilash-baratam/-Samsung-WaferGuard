import numpy as np
import pytest
import torch
from torch.nn import functional as F

from waferguard.models.gradcam import gradcam, heatmap_from_maps, peak_hits
from waferguard.models.losses import FocalLoss, masked_recon_mse
from waferguard.models.network import WaferNetHybrid, conv_out, transpose_out
from waferguard.models.novelty import (
    bh_mask,
    combined_score,
    empirical_p,
    mahalanobis,
    rank_normalize,
    thresholds,
)
from waferguard.models.trainer import experiment_plan


@pytest.fixture(autouse=True)
def threads() -> None:
    torch.set_num_threads(1)


@pytest.mark.parametrize("attention", [True, False])
def test_shape_table(attention: bool) -> None:
    model = WaferNetHybrid(attention).eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        stem = model.stem(x)
        b1 = model.block1(stem)
        b2 = model.block2(b1)
        att = model.attention(b2)
        b3 = model.block3(att)
        d1 = model.decoder[:3](b3)
        d2 = model.decoder[3:6](d1)
        d3 = model.decoder[6:](d2)
        out = model(x, torch.zeros(2, 48))
    assert stem.shape == (2, 32, 64, 64)
    assert b1.shape == (2, 64, 32, 32)
    assert b2.shape == att.shape == (2, 128, 16, 16)
    assert b3.shape == (2, 256, 8, 8)
    assert d1.shape == (2, 128, 16, 16)
    assert d2.shape == (2, 64, 32, 32)
    assert d3.shape == (2, 2, 64, 64)
    assert out.logits.shape == (2, 7)
    assert out.recon.shape == (2, 2, 64, 64)
    assert out.z.shape == (2, 256)
    assert out.severity.shape == (2,)
    assert conv_out(64, 3, 1, 1) == 64
    assert [conv_out(w, 3, 2, 1) for w in (64, 32, 16)] == [32, 16, 8]
    assert conv_out(16, 7, 1, 3) == 16
    assert [transpose_out(w, 4, 2, 1) for w in (8, 16, 32)] == [16, 32, 64]


def test_focal_gamma_zero_matches_weighted_ce() -> None:
    logits = torch.tensor([[3.0, 1.0, 0.0], [0.0, 1.0, 2.0], [1.0, 2.0, 0.0]])
    y = torch.tensor([0, 1, 2])
    alpha = torch.tensor([1.0, 2.0, 4.0])
    assert torch.allclose(
        FocalLoss(0, alpha)(logits, y), F.cross_entropy(logits, y, weight=alpha)
    )


def test_focal_easy_vs_hard_gradient() -> None:
    logits = torch.tensor([[8.0, 0.0], [0.0, 8.0]], requires_grad=True)
    loss = FocalLoss(2)(logits, torch.tensor([0, 0]))
    loss.backward()
    assert logits.grad is not None
    assert logits.grad[0].abs().sum() < logits.grad[1].abs().sum()
    tiny = FocalLoss(2)(torch.tensor([[-18.42068, 0.0]]), torch.tensor([0]))
    assert torch.isfinite(tiny)
    with pytest.raises(ValueError):
        FocalLoss(-1)


def test_masked_loss_ignores_outside() -> None:
    target = torch.zeros(1, 2, 64, 64)
    target[:, 0, 20:40, 20:40] = 1
    mask = target.sum(1) > 0
    prediction = target.clone()
    prediction[:, :, 0, 0] = 100
    assert masked_recon_mse(prediction, target, mask).item() == 0
    prediction[:, 0, 20:40, 20:40] = 0
    assert masked_recon_mse(prediction, target, mask).item() == 1
    assert masked_recon_mse(prediction, target, torch.zeros_like(mask)).item() == 0


def test_novelty_math() -> None:
    reference = np.array([0.0, 1.0, 2.0, 3.0])
    assert np.allclose(rank_normalize(np.array([0.0, 5.0]), reference), [0.25, 1.0])
    assert np.allclose(empirical_p(np.array([4.0, 0.0]), reference), [0.2, 1.0])
    assert bh_mask(np.array([0.001, 0.02, 0.9])).tolist() == [True, True, False]
    assert not bh_mask(np.array([0.2, 0.9])).any()
    assert len(bh_mask(np.array([]))) == 0
    with pytest.raises(ValueError):
        bh_mask(reference, 0)
    assert np.allclose(
        mahalanobis(np.array([[2.0, 3.0]]), np.zeros(2), np.eye(2)), [13.0]
    )
    assert np.allclose(
        combined_score(reference, reference, reference, reference),
        [0.25, 0.5, 0.75, 1.0],
    )
    assert len(thresholds(reference)) == 6


def test_gradcam_quadrant_and_real_model() -> None:
    maps = torch.zeros(1, 2, 8, 8)
    maps[:, :, 1:3, 1:3] = 3
    heat = heatmap_from_maps(maps, torch.ones_like(maps))
    failure = torch.zeros(1, 64, 64)
    failure[:, :32, :32] = 1
    assert peak_hits(heat, failure).item()
    assert not peak_hits(torch.zeros_like(heat), failure).item()
    actual, prediction = gradcam(WaferNetHybrid(), torch.rand(1, 3, 64, 64))
    assert actual.shape == (1, 64, 64)
    assert prediction.shape == (1,)
    assert torch.isfinite(actual).all()


def test_experiment_plan() -> None:
    plan = experiment_plan()
    assert len(plan) == len({x.name for x in plan}) == 12
    assert {x.gamma for x in plan} == {0, 1, 2, 3}
    assert {x.attention for x in plan} == {True, False}
    assert {x.augmentation for x in plan} == {True, False}
    assert len({x.lambda_r for x in plan}) >= 5
