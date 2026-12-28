import numpy as np
import pandas as pd
import pytest

from waferguard.agent.physical_ranker import align_phase, details
from waferguard.agent.physical_rules import supported_by_physical
from waferguard.agent.state import PhysicalEvidence, PhysicalSignal


def evidence() -> PhysicalEvidence:
    return PhysicalEvidence(
        signals={
            "center": PhysicalSignal(
                coverage=1.0,
                active_fraction=0.4,
                active_count=80.0,
                near_center_fraction=0.5,
                episode_distance_min=None,
                ramp_center_10min=None,
                ramp_center_30min=None,
                ramp_center_q10_min=None,
                ramp_support=0.0,
            )
        },
        mechanism_probs={"center": 0.7},
        novel_fraction=0.0,
        peer_n=3,
        peer_gt1_count=2,
        observation_minutes=60.0,
        prior_status="INCONCLUSIVE",
    )


def test_physical_support_requires_corroboration():
    p = evidence()
    assert supported_by_physical(p)
    assert not supported_by_physical(p.model_copy(update={"peer_gt1_count": 1}))
    assert not supported_by_physical(p.model_copy(update={"observation_minutes": 10}))
    assert not supported_by_physical(p.model_copy(update={"mechanism_probs": {}}))


def test_missing_signal_is_not_support():
    p = evidence()
    for update in ({"coverage": 0.2}, {"active_count": 0}, {"near_center_fraction": 0}):
        q = p.model_copy(
            update={
                "signals": {"center": p.signals["center"].model_copy(update=update)}
            }
        )
        assert not supported_by_physical(q)


def test_phase_recovery():
    ref = np.random.default_rng(8).normal(size=(200, 3))
    seen = ref[(np.arange(128) + 47) % len(ref)]
    phase, match = align_phase(seen, ref)
    assert phase == 47
    assert match == pytest.approx(1.0)
    with pytest.raises(ValueError):
        align_phase(np.zeros((128, 3)), np.zeros((200, 3)))


def test_details_excludes_future():
    start = pd.Timestamp("2026-01-01")
    ts = pd.date_range(start, periods=720, freq="10s").to_numpy()
    valid = np.ones(720, dtype=bool)
    active = np.zeros(720, dtype=bool)
    active[360:] = True
    output = details(
        ts,
        (valid, active, None, None),
        start,
        start + pd.Timedelta(hours=2),
        start + pd.Timedelta(minutes=59),
    )
    assert output["active_count"] == 0
    assert output["near_center_fraction"] == 0
