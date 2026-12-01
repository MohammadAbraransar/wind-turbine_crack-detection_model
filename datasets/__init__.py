"""Dataset acquisition, validation, annotation, and preprocessing package."""

from datasets.taxonomy import CANONICAL_CLASSES, CLASS_TO_ID, ID_TO_CLASS, normalize_label

__all__ = ["CANONICAL_CLASSES", "CLASS_TO_ID", "ID_TO_CLASS", "normalize_label"]
