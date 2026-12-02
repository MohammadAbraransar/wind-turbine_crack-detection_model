"""Annotation parsers, CVAT/COCO/YOLO converters, quality checks, and dataset versioning."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets.taxonomy import CANONICAL_CLASSES, CLASS_TO_ID, normalize_label


def parse_cvat_xml(xml_path: Path) -> Dict[str, Any]:
    """Parse CVAT for Images 1.1 XML into canonical unified annotation records."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    records: List[Dict[str, Any]] = []
    unmapped_labels: Counter[str] = Counter()
    quality_issues: List[Dict[str, Any]] = []

    for img_el in root.findall("image"):
        name = img_el.attrib.get("name", "")
        width = int(float(img_el.attrib.get("width", 0)))
        height = int(float(img_el.attrib.get("height", 0)))
        annotations: List[Dict[str, Any]] = []

        for box in img_el.findall("box"):
            raw_lbl = box.attrib.get("label", "")
            canon = normalize_label(raw_lbl)
            if canon is None:
                unmapped_labels[raw_lbl] += 1
                quality_issues.append({"image": name, "issue": f"unmapped_label:{raw_lbl}"})
                continue
            xtl = float(box.attrib["xtl"])
            ytl = float(box.attrib["ytl"])
            xbr = float(box.attrib["xbr"])
            ybr = float(box.attrib["ybr"])
            if xbr <= xtl or ybr <= ytl or width <= 0 or height <= 0:
                quality_issues.append({"image": name, "issue": "degenerate_box"})
                continue
            annotations.append(
                {
                    "type": "bbox",
                    "class_name": canon,
                    "class_id": CLASS_TO_ID[canon],
                    "bbox_xyxy": [xtl, ytl, xbr, ybr],
                }
            )

        for poly in img_el.findall("polygon"):
            raw_lbl = poly.attrib.get("label", "")
            canon = normalize_label(raw_lbl)
            if canon is None:
                unmapped_labels[raw_lbl] += 1
                quality_issues.append({"image": name, "issue": f"unmapped_label:{raw_lbl}"})
                continue
            pts_raw = poly.attrib.get("points", "").strip().split(";")
            pts: List[List[float]] = []
            for pair in pts_raw:
                if "," in pair:
                    x_s, y_s = pair.split(",", 1)
                    pts.append([float(x_s), float(y_s)])
            if len(pts) < 3:
                quality_issues.append({"image": name, "issue": "invalid_polygon"})
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            annotations.append(
                {
                    "type": "polygon",
                    "class_name": canon,
                    "class_id": CLASS_TO_ID[canon],
                    "bbox_xyxy": [min(xs), min(ys), max(xs), max(ys)],
                    "polygon": pts,
                }
            )

        records.append(
            {
                "file_name": name,
                "width": width,
                "height": height,
                "annotations": annotations,
            }
        )

    return {
        "format": "cvat_xml_1.1",
        "images": records,
        "unmapped_labels": dict(unmapped_labels),
        "quality_issues": quality_issues,
    }


def parse_voc_xml(xml_path: Path) -> Dict[str, Any]:
    """Parse a Pascal VOC XML annotation file into canonical unified records."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    filename = (root.findtext("filename") or xml_path.with_suffix(".jpg").name).strip()
    size_el = root.find("size")
    width = int(float(size_el.findtext("width", "0"))) if size_el is not None else 0
    height = int(float(size_el.findtext("height", "0"))) if size_el is not None else 0

    annotations: List[Dict[str, Any]] = []
    unmapped_labels: Counter[str] = Counter()
    quality_issues: List[Dict[str, Any]] = []

    for obj in root.findall("object"):
        raw_lbl = (obj.findtext("name") or "").strip()
        canon = normalize_label(raw_lbl)
        if canon is None:
            unmapped_labels[raw_lbl] += 1
            quality_issues.append({"image": filename, "issue": f"unmapped_label:{raw_lbl}"})
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        xtl = float(box.findtext("xmin", "0"))
        ytl = float(box.findtext("ymin", "0"))
        xbr = float(box.findtext("xmax", "0"))
        ybr = float(box.findtext("ymax", "0"))
        if xbr <= xtl or ybr <= ytl:
            quality_issues.append({"image": filename, "issue": "degenerate_box"})
            continue
        annotations.append(
            {
                "type": "bbox",
                "class_name": canon,
                "class_id": CLASS_TO_ID[canon],
                "bbox_xyxy": [xtl, ytl, xbr, ybr],
            }
        )

    return {
        "format": "pascal_voc",
        "images": [{"file_name": filename, "width": width, "height": height, "annotations": annotations}],
        "unmapped_labels": dict(unmapped_labels),
        "quality_issues": quality_issues,
    }


def parse_coco_json(coco_path: Path) -> Dict[str, Any]:
    """Parse a COCO JSON annotation file into canonical unified records."""
    payload = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    cat_map: Dict[int, str] = {}
    unmapped_labels: Counter[str] = Counter()
    for cat in payload.get("categories", []):
        raw_name = str(cat.get("name", ""))
        canon = normalize_label(raw_name)
        if canon is None:
            unmapped_labels[raw_name] += 1
        else:
            cat_map[int(cat["id"])] = canon

    anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
    quality_issues: List[Dict[str, Any]] = []
    for ann in payload.get("annotations", []):
        cid_raw = int(ann["category_id"])
        canon = cat_map.get(cid_raw)
        if canon is None:
            continue
        bx, by, bw, bh = [float(v) for v in ann.get("bbox", [0, 0, 0, 0])]
        if bw <= 0 or bh <= 0:
            quality_issues.append({"image_id": ann.get("image_id"), "issue": "degenerate_box"})
            continue
        rec_ann: Dict[str, Any] = {
            "type": "bbox",
            "class_name": canon,
            "class_id": CLASS_TO_ID[canon],
            "bbox_xyxy": [bx, by, bx + bw, by + bh],
        }
        seg = ann.get("segmentation")
        if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
            pts = [[float(seg[0][i]), float(seg[0][i + 1])] for i in range(0, len(seg[0]), 2)]
            rec_ann["type"] = "polygon"
            rec_ann["polygon"] = pts
        anns_by_img.setdefault(int(ann["image_id"]), []).append(rec_ann)

    images = []
    for im in payload.get("images", []):
        iid = int(im["id"])
        images.append(
            {
                "file_name": str(im.get("file_name", "")),
                "width": int(im.get("width", 0)),
                "height": int(im.get("height", 0)),
                "group_id": im.get("group_id"),
                "annotations": anns_by_img.get(iid, []),
            }
        )

    return {
        "format": "coco_json",
        "images": images,
        "unmapped_labels": dict(unmapped_labels),
        "quality_issues": quality_issues,
    }


def export_to_coco_json(unified_records: List[Dict[str, Any]], out_path: Path) -> Dict[str, Any]:
    """Export canonical annotation records to COCO JSON format (supports bboxes + masks)."""
    categories = [
        {"id": idx + 1, "name": cls_name, "supercategory": "wind_turbine_blade"}
        for idx, cls_name in enumerate(CANONICAL_CLASSES)
    ]
    images_json = []
    annotations_json = []
    ann_id = 1

    for img_id, rec in enumerate(unified_records, start=1):
        w = int(rec["width"])
        h = int(rec["height"])
        images_json.append(
            {
                "id": img_id,
                "file_name": rec["file_name"],
                "width": w,
                "height": h,
                "group_id": rec.get("group_id", rec["file_name"]),
            }
        )
        for ann in rec.get("annotations", []):
            x1, y1, x2, y2 = ann["bbox_xyxy"]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            seg = []
            if ann.get("polygon"):
                flat = []
                for px, py in ann["polygon"]:
                    flat.extend([round(px, 2), round(py, 2)])
                seg = [flat]
            annotations_json.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(ann["class_id"]) + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "segmentation": seg,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    coco = {
        "info": {
            "description": "Wind Turbine Blade Inspection Canonical Dataset",
            "version": "1.0.0",
            "date_created": datetime.now(timezone.utc).isoformat(),
        },
        "categories": categories,
        "images": images_json,
        "annotations": annotations_json,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")
    return coco


def export_to_yolo_labels(unified_records: List[Dict[str, Any]], labels_dir: Path) -> int:
    """Export canonical annotation records to YOLO .txt label files (polygon if present, else bbox)."""
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for rec in unified_records:
        w = max(1.0, float(rec["width"]))
        h = max(1.0, float(rec["height"]))
        stem = Path(rec["file_name"]).stem
        lines: List[str] = []
        for ann in rec.get("annotations", []):
            cid = int(ann["class_id"])
            poly = ann.get("polygon")
            if poly and len(poly) >= 3:
                coords = " ".join(f"{min(1.0, max(0.0, px / w)):.6f} {min(1.0, max(0.0, py / h)):.6f}" for px, py in poly)
                lines.append(f"{cid} {coords}")
            else:
                x1, y1, x2, y2 = ann["bbox_xyxy"]
                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (labels_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        count += 1
    return count


def create_dataset_version_snapshot(
    annotated_dir: Path,
    version_tag: str,
    notes: str = "",
) -> Path:
    """Record an immutable dataset version metadata file."""
    annotated_dir = Path(annotated_dir)
    annotated_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": version_tag,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "classes": CANONICAL_CLASSES,
        "notes": notes,
    }
    out = annotated_dir / f"dataset_version_{version_tag}.json"
    out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
