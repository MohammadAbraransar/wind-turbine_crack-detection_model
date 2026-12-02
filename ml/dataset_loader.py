"""PyTorch Dataset loaders for COCO JSON, Pascal VOC XML, YOLO labels, and split manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.annotations import parse_coco_json, parse_voc_xml
from datasets.preprocess import apply_interior_clahe, augment_blade_image
from datasets.taxonomy import CANONICAL_CLASSES, CLASS_TO_ID, normalize_label


class WindBladeInspectionDataset(Dataset):
    """Loads wind turbine blade images + bounding boxes + instance/semantic masks."""

    def __init__(
        self,
        samples: List[Dict[str, Any]],
        image_size: int = 640,
        mode: str = "detection",  # detection | segmentation
        augment: bool = False,
        interior_clahe: bool = True,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.mode = mode
        self.augment = augment
        self.interior_clahe = interior_clahe

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Any]:
        rec = self.samples[idx]
        img_path = Path(rec["image_path"])
        img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            with Image.open(img_path) as im:
                im = im.convert("RGB")
                orig_w, orig_h = im.size
                img_rgb = np.asarray(im, dtype=np.uint8)
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        else:
            orig_h, orig_w = img_bgr.shape[:2]

        raw_anns = rec.get("annotations", [])
        raw_boxes = [list(ann["bbox_xyxy"]) for ann in raw_anns]
        raw_labels = [int(ann["class_id"]) + 1 for ann in raw_anns]
        raw_polys = [ann.get("polygon") for ann in raw_anns]

        if self.augment:
            # Apply geometry-preserving blade surface augmentations before resizing
            # Note: if horizontal flip happens inside augment_blade_image, polygons aren't flipped
            # unless we keep polygons consistent; only flip polygons when boxes are flipped or skip poly on flip.
            old_boxes = [list(b) for b in raw_boxes]
            img_bgr, raw_boxes = augment_blade_image(img_bgr, raw_boxes)
            if old_boxes and raw_boxes and abs((old_boxes[0][0] + raw_boxes[0][2]) - orig_w) < 1e-2:
                raw_polys = [
                    [[orig_w - px, py] for px, py in p] if p else None
                    for p in raw_polys
                ]

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if (orig_w > self.image_size or orig_h > self.image_size) else cv2.INTER_LINEAR
        im_resized = cv2.resize(img_rgb, (self.image_size, self.image_size), interpolation=interp)
        if self.interior_clahe:
            im_resized = cv2.cvtColor(
                apply_interior_clahe(cv2.cvtColor(im_resized, cv2.COLOR_RGB2BGR)),
                cv2.COLOR_BGR2RGB,
            )
        img_np = im_resized.astype(np.float32) / 255.0

        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).contiguous()
        sx = self.image_size / max(1, orig_w)
        sy = self.image_size / max(1, orig_h)

        boxes: List[List[float]] = []
        labels: List[int] = []
        masks: List[np.ndarray] = []

        for box_xyxy, cid, poly in zip(raw_boxes, raw_labels, raw_polys):
            x1, y1, x2, y2 = box_xyxy
            nx1 = max(0.0, min(float(self.image_size - 1), x1 * sx))
            ny1 = max(0.0, min(float(self.image_size - 1), y1 * sy))
            nx2 = max(nx1 + 1.0, min(float(self.image_size), x2 * sx))
            ny2 = max(ny1 + 1.0, min(float(self.image_size), y2 * sy))
            boxes.append([nx1, ny1, nx2, ny2])
            labels.append(cid)

            mask = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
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


def _infer_source_type(path: Path) -> str:
    s = str(path).lower()
    if "wtb_surface_defect_github" in s or "supplementary_synthetic" in s:
        return "supplementary_synthetic"
    if "wtb_surfaces_highres" in s or "cai_swtb" in s:
        return "real_ground_dslr"
    return "real_drone_inspection"


def _load_yaml_class_maps(dataset_root: Path) -> Dict[Path, Dict[int, str]]:
    """Map each data.yaml / labels.txt / classes.txt directory to local class index -> canonical name."""
    import yaml

    maps: Dict[Path, Dict[int, str]] = {}
    for yaml_path in dataset_root.rglob("*.yaml"):
        try:
            cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            if not isinstance(cfg, dict) or "names" not in cfg:
                continue
            names = cfg["names"]
            cmap: Dict[int, str] = {}
            if isinstance(names, list):
                for idx, n in enumerate(names):
                    canon = normalize_label(str(n))
                    if canon:
                        cmap[idx] = canon
            elif isinstance(names, dict):
                for idx, n in names.items():
                    canon = normalize_label(str(n))
                    if canon:
                        cmap[int(idx)] = canon
            if cmap:
                maps[yaml_path.parent.resolve()] = cmap
        except Exception:
            pass

    for txt_name in ("classes.txt", "labels.txt"):
        for txt_path in dataset_root.rglob(txt_name):
            try:
                lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                cmap = {}
                for idx, raw_name in enumerate(lines):
                    canon = normalize_label(raw_name)
                    if canon:
                        cmap[idx] = canon
                if cmap:
                    # Map both the labels dir and its parent dataset dir (e.g. labels/ + images/)
                    maps[txt_path.parent.resolve()] = cmap
                    maps.setdefault(txt_path.parent.parent.resolve(), cmap)
            except Exception:
                pass
    return maps


def _find_class_map_for_file(file_path: Path, yaml_maps: Dict[Path, Dict[int, str]]) -> Dict[int, str]:
    resolved = file_path.resolve()
    best_parent: Optional[Path] = None
    for ydir in yaml_maps:
        try:
            resolved.relative_to(ydir)
            if best_parent is None or len(ydir.parts) > len(best_parent.parts):
                best_parent = ydir
        except ValueError:
            continue
    return yaml_maps.get(best_parent, {}) if best_parent else {}


def discover_all_samples(dataset_root: Path) -> List[Dict[str, Any]]:
    """Discover real annotated samples across YOLO .txt, COCO .json, and Pascal VOC .xml formats.

    Supports both co-located labels and cross-directory paired labels (e.g. DTU-annotations paired
    with DTU Nordtank raw images by filename stem).
    """
    dataset_root = Path(dataset_root)
    yaml_maps = _load_yaml_class_maps(dataset_root)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    # 1. Index all image files by full path and by stem
    all_images: List[Path] = []
    images_by_stem: Dict[str, List[Path]] = {}
    for p in sorted(dataset_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in image_exts:
            all_images.append(p)
            images_by_stem.setdefault(p.stem.lower(), []).append(p)

    # 2. Index COCO JSON annotations (including DTU 1024x1024 slice -> full-image reconstruction)
    import re

    coco_anns_by_name: Dict[str, List[Dict[str, Any]]] = {}
    coco_hr_by_stem: Dict[str, List[Dict[str, Any]]] = {}
    for jp in sorted(dataset_root.rglob("*.json")):
        if "manifest" in jp.name.lower() or "version" in jp.name.lower() or "re-annotation" in str(jp).lower():
            continue
        try:
            parsed = parse_coco_json(jp)
            for rec in parsed.get("images", []):
                if not rec.get("annotations"):
                    continue
                fname = Path(rec["file_name"]).name.lower()
                coco_anns_by_name.setdefault(fname, []).extend(rec["annotations"])
                # Reconstruct DJI_XXXX_r_c.JPG (1024x1024 slice at x0=c*1024, y0=r*1024) onto DJI_XXXX
                m = re.match(r"^(.+)_(\d+)_(\d+)\.[^.]+$", fname)
                if m and int(rec.get("width", 0)) == 1024 and int(rec.get("height", 0)) == 1024:
                    base_stem = m.group(1)
                    row_idx, col_idx = int(m.group(2)), int(m.group(3))
                    x_off, y_off = col_idx * 1024.0, row_idx * 1024.0
                    for ann in rec["annotations"]:
                        bx1, by1, bx2, by2 = ann["bbox_xyxy"]
                        reconstructed = {
                            "type": ann.get("type", "bbox"),
                            "class_name": ann["class_name"],
                            "class_id": ann["class_id"],
                            "bbox_xyxy": [bx1 + x_off, by1 + y_off, bx2 + x_off, by2 + y_off],
                        }
                        coco_hr_by_stem.setdefault(base_stem, []).append(reconstructed)
        except Exception:
            continue

    # 3. Index standalone Pascal VOC XML & YOLO .txt files by stem for cross-dir matching
    voc_by_stem: Dict[str, Path] = {}
    for xp in sorted(dataset_root.rglob("*.xml")):
        voc_by_stem.setdefault(xp.stem.lower(), xp)

    yolo_by_stem: Dict[str, Path] = {}
    for tp in sorted(dataset_root.rglob("*.txt")):
        if tp.name.lower() in {"readme.txt", "classes.txt", "labels.txt", "license.txt", "requirements.txt"}:
            continue
        yolo_by_stem.setdefault(tp.stem.lower(), tp)

    samples: List[Dict[str, Any]] = []
    for img_path in all_images:
        # Locate local YOLO label first, then cross-dir YOLO/VOC/COCO
        candidate_labels = [
            img_path.with_suffix(".txt"),
            Path(str(img_path).replace("\\images\\", "\\labels\\").replace("/images/", "/labels/")).with_suffix(".txt"),
        ]
        lbl_path = next((p for p in candidate_labels if p.is_file()), None)
        voc_path = img_path.with_suffix(".xml")
        if not voc_path.is_file():
            voc_path = voc_by_stem.get(img_path.stem.lower())
        if lbl_path is None and img_path.stem.lower() in yolo_by_stem:
            # Match cross-directory YOLO file only if it's from an annotation repo (e.g., dtu_nordtank_annotations)
            cand = yolo_by_stem[img_path.stem.lower()]
            if "annotations" in str(cand).lower() or cand.parent == img_path.parent:
                lbl_path = cand

        coco_anns = coco_anns_by_name.get(img_path.name.lower()) or coco_hr_by_stem.get(img_path.stem.lower())
        if lbl_path is None and voc_path is None and not coco_anns:
            continue

        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            continue

        anns: List[Dict[str, Any]] = []
        if lbl_path is not None:
            class_names_map = _find_class_map_for_file(lbl_path, yaml_maps)
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    raw_cls = int(float(parts[0]))
                    vals = [float(v) for v in parts[1:]]
                except ValueError:
                    continue
                canon_name = class_names_map.get(raw_cls)
                if canon_name is None:
                    canon_name = (
                        CANONICAL_CLASSES[raw_cls]
                        if 0 <= raw_cls < len(CANONICAL_CLASSES)
                        else "other_visible_damage"
                    )
                cid = CLASS_TO_ID[canon_name]
                if len(vals) == 4:
                    cx, cy, bw, bh = vals
                    x1 = (cx - bw / 2.0) * w
                    y1 = (cy - bh / 2.0) * h
                    x2 = (cx + bw / 2.0) * w
                    y2 = (cy + bh / 2.0) * h
                    if x2 > x1 and y2 > y1:
                        anns.append({"class_name": canon_name, "class_id": cid, "bbox_xyxy": [x1, y1, x2, y2]})
                elif len(vals) >= 6 and len(vals) % 2 == 0:
                    poly = [[vals[i] * w, vals[i + 1] * h] for i in range(0, len(vals), 2)]
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    if max(xs) > min(xs) and max(ys) > min(ys):
                        anns.append(
                            {
                                "class_name": canon_name,
                                "class_id": cid,
                                "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                                "polygon": poly,
                            }
                        )
        elif voc_path is not None and voc_path.is_file():
            try:
                parsed_voc = parse_voc_xml(voc_path)
                if parsed_voc.get("images"):
                    anns = parsed_voc["images"][0].get("annotations", [])
            except Exception:
                anns = []
        elif coco_anns:
            anns = coco_anns

        if not anns:
            continue

        group_id = img_path.parent.parent.name + "_" + img_path.stem.split("_aug")[0]
        samples.append(
            {
                "file_name": img_path.name,
                "image_path": str(img_path),
                "width": w,
                "height": h,
                "group_id": group_id,
                "source_type": _infer_source_type(img_path),
                "annotations": anns,
            }
        )
    return samples


def discover_yolo_samples(dataset_root: Path) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper returning all discovered annotated samples."""
    return discover_all_samples(dataset_root)
