"""Documented, configurable preliminary visual severity triage for blade defects."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

PRELIMINARY_DISCLAIMER = (
    "PRELIMINARY VISUAL ASSESSMENT ONLY: Generated from uncalibrated 2D camera imagery. "
    "Requires certified wind-turbine inspector review. Does NOT certify structural integrity, "
    "crack depth, delamination thickness, or remaining useful life."
)

# Structural criticality weights per canonical class
CATEGORY_BASE_WEIGHT: Dict[str, int] = {
    "crack": 3,
    "delamination": 3,
    "trailing_edge_damage": 2,
    "leading_edge_erosion": 2,
    "other_visible_damage": 1,
    "surface_scratches": 0,
    "healthy_surface": -1,
}


@dataclass
class SeverityAssessment:
    severity: str  # Low | Medium | High | Critical | None
    score: float
    requires_expert_review: bool
    rationale: str
    disclaimer: str = PRELIMINARY_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def assess_preliminary_severity(
    class_name: str,
    area_ratio: float,
    confidence: float,
    observation_count: int = 1,
) -> SeverityAssessment:
    """Compute preliminary severity using transparent, non-certified triage rules."""
    if class_name == "healthy_surface":
        return SeverityAssessment(
            severity="Low",
            score=0.0,
            requires_expert_review=False,
            rationale="Healthy composite surface observation.",
        )

    base = CATEGORY_BASE_WEIGHT.get(class_name, 1)
    # Visible extent factor (fraction of frame occupied by bounding box / mask)
    extent_pts = 0
    if area_ratio >= 0.08:
        extent_pts = 2
    elif area_ratio >= 0.02:
        extent_pts = 1

    # Multi-frame persistence factor
    persist_pts = 1 if observation_count >= 5 else 0

    total = base + extent_pts + persist_pts
    if total >= 5:
        sev = "Critical"
    elif total >= 4:
        sev = "High"
    elif total >= 2:
        sev = "Medium"
    else:
        sev = "Low"

    rationale = (
        f"Category '{class_name}' (base={base}), visible extent={area_ratio * 100:.2f}% "
        f"(+{extent_pts}), confirmed across {observation_count} frame(s) (+{persist_pts}), "
        f"model confidence={confidence:.2f}."
    )
    return SeverityAssessment(
        severity=sev,
        score=round(float(total), 2),
        requires_expert_review=(sev in ("Medium", "High", "Critical")),
        rationale=rationale,
    )
