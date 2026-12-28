"""Numerical rules scoped to the simulated fault mechanism."""

from __future__ import annotations

from waferguard.agent.state import PhysicalEvidence

# Minimum active fractions reflect continuous versus intermittent mechanisms.
MIN_FRACTION = {
    "edge": 0.10,
    "center": 0.10,
    "donut": 0.10,
    "scratch": 0.05,
    "loc": 0.025,
}


def supported_by_physical(p: PhysicalEvidence) -> bool:
    """Measured signature + aligned visit + corroborating other-lot outcome."""
    if p.peer_n < 2 or p.peer_gt1_count < 2 or p.observation_minutes < 30:
        return False
    return any(
        s.coverage >= 0.80
        and s.active_count >= 20
        and s.active_fraction >= MIN_FRACTION[name]
        and s.near_center_fraction >= MIN_FRACTION[name]
        and (p.novel_fraction >= 0.5 or p.mechanism_probs.get(name, 0.0) >= 0.10)
        for name, s in p.signals.items()
    )
