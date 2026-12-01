"""PyTorch Dataset loaders for COCO JSON, YOLO labels, and split manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.taxonomy import CANONICAL_CLASSES, CLASS_TO_ID, normalize_label


class WindBladeInspectionDataset(Dataset):
    """Loads wind turbine blade images + bounding boxes + instance/semantic masks."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        image_size: int = 640,
        mode: str = "detection",  # detection | segmentation
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.mode = mode

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Any]:
        rec = self.samples[idx]
        img_path = Path(rec["image_path"])
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            orig_w, orig_h = im.size
            im_resized = im.resize((self.image_size, self.image_size), Image.BILINEAR)
            img_np = np.asarray(im_resized, dtype=np.float32) / 255.0

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
        sx = self.image_size / max(1, orig_w)
        sy = self.image_size / max(1, orig_h)

        boxes: List[List[float]] = []
        labels: List[int] = []
        masks: List[np.ndarray] = []

        for ann in rec.get("annotations", []):
            cid = int(ann["class_id"]) + 1  # Shift +1 so 0 is background
            x1, y1, x2, y2 = ann["bbox_xyxy"]
            nx1 = max(0.0, min(float(self.image_size - 1), x1 * sx))
            ny1 = max(0.0, min(float(self.image_size - 1), y1 * sy))
            nx2 = max(nx1 + 1.0, min(float(self.image_size), x2 * sx))
            ny2 = max(ny1 + 1.0, min(float(self.image_size), y2 * sy))
            boxes.append([nx1, ny1, nx2, ny2])
            labels.append(cid)

            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
            poly = ann.get("polygon")
            if poly and len(poly) >= 3:
                pts = np.array([[int(round(px * sx)), int(round(py * sy))] for px, py in poly], dtype=np.int32)
                cv2.fillPoly(mask, [pts], 1)
            else:
                cv2.rectangle(mask, (int(nx1), int(ny1)), (int(nx2), int(ny2)), 1, thickness=-1)
            masks.append(mask)

        if self.mode == "segmentation":
            sem_mask = np.zeros((self.image_size, self.image_size), dtype=np.int64)
            for lbl, m in zip(labels, masks):
                sem_mask[m > 0] = lbl
            return img_tensor, torch.from_numpy(sem_mask)

        if len(boxes) == 0:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            masks_t = torch.zeros((0, self.image_size, self.image_size), dtype=torch.uint8)
        else:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            masks_t = torch.from_numpy(np.stack(masks, axis=0))

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }
        return img_tensor, target


def detection_collate_fn(batch):
    return tuple(zip(*batch))


def discover_yolo_samples(dataset_root: Path) -> List[Dict[str, Any]]:
    """Discover real images + YOLO .txt labels (or data.yaml class names) inside a downloaded dataset."""
    dataset_root = Path(dataset_root)
    class_names_map: Dict[int, str] = {}

    # Check if data.yaml exists to map dataset-specific class indices to canonical taxonomy
    for yaml_path in dataset_root.rglob("data.yaml"):
        try:
            import yaml

            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            names = cfg.get("names")
            if isinstance(names, list):
                for idx, n in enumerate(names):
                    canon = normalize_label(str(n))
                    if canon:
                        class_names_map[idx] = canon
            elif isinstance(names, dict):
                for idx, n in names.items():
                    canon = normalize_label(str(n))
                    if canon:
                        class_names_map[int(idx)] = canon
        except Exception:
            pass

    samples: List[Dict[str, Any]] = []
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for img_path in sorted(dataset_root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in image_exts:
            continue
        # Locate corresponding YOLO label file
        candidate_labels = [
            img_path.with_suffix(".txt"),
            Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt"),
        ]
        lbl_path = next((p for p in candidate_labels if p.exists()), None)
        if lbl_path is None:
            continue
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            continue

        anns: List[Dict[str, Any]] = []
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            raw_cls = int(float(parts[0]))
            canon_name = class_names_map.get(raw_cls)
            if canon_name is None:
                # Default fallback if label index matches canonical order directly
                canon_name = CANONICAL_CLASSES[raw_cls] if 0 <= raw_cls < len(CANONICAL_CLASSES) else "other_visible_damage"
            cid = CLASS_TO_ID[canon_name]
            vals = [float(v) for v in parts[1:]]
            if len(vals) == 4:
                cx, cy, bw, bh = vals
                x1 = (cx - bw / 2.0) * w
                y1 = (cy - bh / 2.0) * h
                x2 = (cx + bw / 2.0) * w
                y2 = (cy + bh / 2.0) * h
                anns.append({"class_name": canon_name, "class_id": cid, "bbox_xyxy": [x1, y1, x2, y2]})
            elif len(vals) >= 6 and len(vals) % 2 == 0:
                poly = [[vals[i] * w, vals[i + 1] * h] for i in range(0, len(vals), 2)]
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                anns.append(
                    {
                        "class_name": canon_name,
                        "class_id": cid,
                        "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                        "polygon": poly,
                    }
                )

        group_id = img_path.parent.parent.name + "_" + img_path.stem.split("_aug")[0]
        samples.append(
            {
                "file_name": img_path.name,
                "image_path": str(img_path),
                "width": w,
                "height": h,
                "group_id": group_id,
                "source_type": "real_drone_inspection",
                "annotations": anns,
            }
        )
    return samples
