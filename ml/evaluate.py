"""Independent test-set evaluation, metrics, confusion matrix, and benchmarking."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from datasets.taxonomy import CANONICAL_CLASSES
from ml.dataset_loader import WindBladeInspectionDataset
from ml.hardware import detect_compute_profile
from ml.models import NUM_DETECTION_CLASSES, create_model


def _box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _compute_ap(recalls: List[float], precisions: List[float]) -> float:
    if not recalls:
        return 0.0
    mrec = np.concatenate(([0.0], np.array(recalls, dtype=np.float64), [1.0]))
    mpre = np.concatenate(([0.0], np.array(precisions, dtype=np.float64), [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_model(
    weights_path: Path,
    test_split_json: Path,
    output_dir: Path,
    conf_threshold: float = 0.25,
    requested_device: str = "auto",
) -> Dict[str, Any]:
    """Evaluate a trained model on independent held-out test data."""
    weights_path = Path(weights_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = detect_compute_profile(requested_device=requested_device)
    device = torch.device(profile.device_str)

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    arch = ckpt["architecture"]
    image_size = int(ckpt["image_size"])
    num_classes = int(ckpt.get("num_classes", NUM_DETECTION_CLASSES))

    model = create_model(arch, image_size=image_size, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    split_data = json.loads(Path(test_split_json).read_text(encoding="utf-8"))
    test_samples = split_data["samples"]
    mode = "segmentation" if arch == "blade_crack_unet" else "detection"
    ds = WindBladeInspectionDataset(test_samples, image_size=image_size, mode=mode)

    num_fg = len(CANONICAL_CLASSES)
    conf_matrix = np.zeros((num_fg + 1, num_fg + 1), dtype=np.int64)  # Last index = background
    latencies_ms: List[float] = []
    seg_ious: List[float] = []
    seg_dices: List[float] = []
    frame_correct = 0
    frame_total = 0

    # Per-class prediction records for AP calculation
    iou_thresholds = [0.5 + 0.05 * i for i in range(10)]
    gt_counts = np.zeros(num_fg, dtype=np.int64)
    preds_by_class: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(num_fg)}

    if profile.backend == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for idx in range(len(ds)):
            img_t, target = ds[idx]
            t0 = time.perf_counter()

            if mode == "segmentation":
                logits = model(img_t.unsqueeze(0).to(device))
                pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
                gt_mask = target.numpy()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                for c in range(1, num_fg + 1):
                    p_c = pred_mask == c
                    g_c = gt_mask == c
                    inter = np.logical_and(p_c, g_c).sum()
                    union = np.logical_or(p_c, g_c).sum()
                    if union > 0:
                        seg_ious.append(float(inter / union))
                        seg_dices.append(float((2 * inter) / (p_c.sum() + g_c.sum())))
                # Vectorized pixel confusion matrix (remapped: class 1..num_fg -> 0..num_fg-1, 0(bg) -> num_fg)
                gi = np.where(gt_mask > 0, gt_mask - 1, num_fg).ravel()
                pi = np.where(pred_mask > 0, pred_mask - 1, num_fg).ravel()
                n_cls_cm = num_fg + 1
                conf_matrix += np.bincount(gi * n_cls_cm + pi, minlength=n_cls_cm * n_cls_cm).reshape(n_cls_cm, n_cls_cm)

                # Frame-level defect presence agreement (excluding healthy_surface class 7)
                healthy_id = CANONICAL_CLASSES.index("healthy_surface") + 1 if "healthy_surface" in CANONICAL_CLASSES else -1
                gt_has_def = bool(((gt_mask > 0) & (gt_mask != healthy_id)).any())
                pred_has_def = bool(((pred_mask > 0) & (pred_mask != healthy_id)).sum() >= 16)
                frame_total += 1
                if gt_has_def == pred_has_def:
                    frame_correct += 1
            else:
                out = model([img_t.to(device)])[0]
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                gt_boxes = target["boxes"].numpy()
                gt_labels = target["labels"].numpy() - 1  # 0..6
                for gl in gt_labels:
                    if 0 <= gl < num_fg:
                        gt_counts[int(gl)] += 1

                p_boxes = out["boxes"].cpu().numpy()
                p_scores = out["scores"].cpu().numpy()
                p_labels = out["labels"].cpu().numpy() - 1
                keep = p_scores >= conf_threshold
                p_boxes, p_scores, p_labels = p_boxes[keep], p_scores[keep], p_labels[keep]

                matched_gt = set()
                # Sort predictions by confidence descending for greedy COCO/VOC matching
                order = np.argsort(-p_scores)
                for p_idx in order:
                    pb, ps, pl = p_boxes[p_idx], p_scores[p_idx], int(p_labels[p_idx])
                    if not (0 <= pl < num_fg):
                        continue
                    # First look for unmatched same-class GT box; fallback to any unmatched GT for confusion matrix
                    best_same_iou = 0.0
                    best_same_g = -1
                    best_any_iou = 0.0
                    best_any_g = -1
                    for gi, (gb, gl) in enumerate(zip(gt_boxes, gt_labels)):
                        if gi in matched_gt:
                            continue
                        iou = _box_iou(pb, gb)
                        if iou > best_any_iou:
                            best_any_iou = iou
                            best_any_g = gi
                        if int(gl) == pl and iou > best_same_iou:
                            best_same_iou = iou
                            best_same_g = gi
                    if best_same_g >= 0 and best_same_iou >= 0.5:
                        matched_gt.add(best_same_g)
                        conf_matrix[pl, pl] += 1
                        is_tp = True
                        matched_iou = best_same_iou
                    elif best_any_g >= 0 and best_any_iou >= 0.5:
                        matched_gt.add(best_any_g)
                        gl = int(gt_labels[best_any_g])
                        conf_matrix[gl, pl] += 1
                        is_tp = False
                        matched_iou = 0.0
                    else:
                        conf_matrix[num_fg, pl] += 1  # FP on background
                        is_tp = False
                        matched_iou = 0.0

                    preds_by_class[pl].append(
                        {"score": float(ps), "tp50": is_tp, "iou": matched_iou}
                    )

                for gi, gl in enumerate(gt_labels):
                    if gi not in matched_gt and 0 <= gl < num_fg:
                        conf_matrix[int(gl), num_fg] += 1  # FN missed

                # Mask IoU / Dice if Mask R-CNN
                if "masks" in out and "masks" in target and len(out["masks"]) > 0 and len(target["masks"]) > 0:
                    pred_bin = (out["masks"][keep, 0].cpu().numpy() > 0.5).any(axis=0) if keep.any() else np.zeros((image_size, image_size), dtype=bool)
                    gt_bin = (target["masks"].numpy() > 0).any(axis=0)
                    inter = np.logical_and(pred_bin, gt_bin).sum()
                    union = np.logical_or(pred_bin, gt_bin).sum()
                    if union > 0:
                        seg_ious.append(float(inter / union))
                        seg_dices.append(float((2 * inter) / (pred_bin.sum() + gt_bin.sum())))

    # Per-class precision, recall, F1, AP50, AP50-95
    per_class: Dict[str, Dict[str, Any]] = {}
    ap50_list: List[float] = []
    ap50_95_list: List[float] = []

    for cid, cname in enumerate(CANONICAL_CLASSES):
        tp = int(conf_matrix[cid, cid])
        fp = int(conf_matrix[:, cid].sum() - tp)
        fn = int(conf_matrix[cid, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # AP50 & AP50-95
        cls_preds = sorted(preds_by_class[cid], key=lambda x: x["score"], reverse=True)
        n_gt = int(gt_counts[cid])
        ap50 = 0.0
        ap_all = []
        if n_gt > 0 and cls_preds:
            for thr in iou_thresholds:
                tp_cum = 0
                fp_cum = 0
                recs, precs = [], []
                for p in cls_preds:
                    if p["iou"] >= thr:
                        tp_cum += 1
                    else:
                        fp_cum += 1
                    recs.append(tp_cum / n_gt)
                    precs.append(tp_cum / (tp_cum + fp_cum))
                ap_t = _compute_ap(recs, precs)
                ap_all.append(ap_t)
                if abs(thr - 0.5) < 1e-6:
                    ap50 = ap_t
            ap50_list.append(ap50)
            ap50_95_list.append(float(np.mean(ap_all)))

        per_class[cname] = {
            "support_gt": n_gt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "ap50": round(ap50, 4),
        }

    total_tp = sum(v["tp"] for v in per_class.values())
    total_fp = sum(v["fp"] for v in per_class.values())
    total_fn = sum(v["fn"] for v in per_class.values())
    macro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    macro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    macro_f1 = (2 * macro_prec * macro_rec / (macro_prec + macro_rec)) if (macro_prec + macro_rec) > 0 else 0.0

    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_lat = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = (1000.0 / mean_lat) if mean_lat > 0 else 0.0
    model_size_mb = round(weights_path.stat().st_size / (1024**2), 3)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
        if profile.backend == "cuda"
        else 0.0
    )

    # Save Confusion Matrix Plot
    labels_plot = CANONICAL_CLASSES + ["background"]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(conf_matrix, cmap="Blues")
    ax.set_xticks(range(len(labels_plot)))
    ax.set_yticks(range(len(labels_plot)))
    ax.set_xticklabels(labels_plot, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels_plot, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(f"Confusion Matrix ({arch} — {ckpt.get('version', 'unknown')})")
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    cm_total = int(conf_matrix.sum())
    overall_accuracy = (float(np.trace(conf_matrix)) / cm_total) if cm_total > 0 else 0.0
    frame_accuracy = (frame_correct / frame_total) if frame_total > 0 else None

    report = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": ckpt.get("version"),
        "architecture": arch,
        "device": profile.device_str,
        "test_image_count": len(ds),
        "confidence_threshold": conf_threshold,
        "overall_accuracy": round(overall_accuracy, 4),
        "frame_detection_accuracy": round(frame_accuracy, 4) if frame_accuracy is not None else None,
        "precision": round(macro_prec, 4),
        "recall": round(macro_rec, 4),
        "f1_score": round(macro_f1, 4),
        "mAP50": round(float(np.mean(ap50_list)) if ap50_list else 0.0, 4),
        "mAP50_95": round(float(np.mean(ap50_95_list)) if ap50_95_list else 0.0, 4),
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "segmentation_iou": round(float(np.mean(seg_ious)), 4) if seg_ious else None,
        "dice_score": round(float(np.mean(seg_dices)), 4) if seg_dices else None,
        "fps": round(fps, 2),
        "latency_mean_ms": round(mean_lat, 2),
        "latency_p95_ms": round(p95_lat, 2),
        "model_size_mb": model_size_mb,
        "peak_gpu_memory_mb": peak_vram_mb,
        "per_class": per_class,
        "confusion_matrix": conf_matrix.tolist(),
        "confusion_matrix_labels": labels_plot,
        "confusion_matrix_plot": str(cm_path),
    }

    (output_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained wind turbine blade model.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--test-split", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    res = evaluate_model(
        Path(args.weights),
        Path(args.test_split),
        Path(args.output_dir),
        conf_threshold=args.conf,
        requested_device=args.device,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
