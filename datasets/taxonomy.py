"""Canonical 7-class wind turbine blade defect taxonomy and label mapping."""

from __future__ import annotations

from typing import Dict, List, Optional

CANONICAL_CLASSES: List[str] = [
    "crack",
    "delamination",
    "leading_edge_erosion",
    "trailing_edge_damage",
    "surface_scratches",
    "other_visible_damage",
    "healthy_surface",
]

CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}

# Conservative mapping of external dataset labels to canonical taxonomy.
# Ambiguous or unknown labels return None so they are flagged for review rather
# than forced into an incorrect class.
LABEL_ALIASES: Dict[str, str] = {
    "crack": "crack",
    "cracks": "crack",
    "surface_crack": "crack",
    "blade_crack": "crack",
    "vg_crack": "crack",
    "le;cr": "crack",
    "le_cr": "crack",
    "delamination": "delamination",
    "spalling": "delamination",
    "blister": "delamination",
    "leading_edge_erosion": "leading_edge_erosion",
    "le_erosion": "leading_edge_erosion",
    "erosion": "leading_edge_erosion",
    "leading edge erosion": "leading_edge_erosion",
    "le;er": "leading_edge_erosion",
    "le_er": "leading_edge_erosion",
    "trailing_edge_damage": "trailing_edge_damage",
    "trailing_edge_split": "trailing_edge_damage",
    "trailing edge damage": "trailing_edge_damage",
    "surface_scratches": "surface_scratches",
    "scratch": "surface_scratches",
    "scratches": "surface_scratches",
    "paint_off": "surface_scratches",
    "paint_damage": "surface_scratches",
    "sf;po": "surface_scratches",
    "sf_po": "surface_scratches",
    "other_visible_damage": "other_visible_damage",
    "damage": "other_visible_damage",
    "lightning": "other_visible_damage",
    "lightning_damage": "other_visible_damage",
    "lr;da": "other_visible_damage",
    "lr_da": "other_visible_damage",
    "burn": "other_visible_damage",
    "hole": "other_visible_damage",
    "missing_vg": "other_visible_damage",
    "vg;mt": "other_visible_damage",
    "vg_mt": "other_visible_damage",
    "dirt": "other_visible_damage",
    "healthy_surface": "healthy_surface",
    "healthy": "healthy_surface",
    "no_damage": "healthy_surface",
    "normal": "healthy_surface",
    "intact": "healthy_surface",
}


def normalize_label(raw_label: str) -> Optional[str]:
    """Map an external class string to a canonical class, or None if uncertain."""
    cleaned = raw_label.strip().lower().replace("-", "_")
    return LABEL_ALIASES.get(cleaned)
