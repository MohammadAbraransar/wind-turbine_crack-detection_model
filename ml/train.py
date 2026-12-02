"""Custom PyTorch training pipeline (from scratch, resumable, AMP, early stopping, versioned)."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from datasets.preprocess import grouped_leakage_free_split, tile_high_res_records
from datasets.taxonomy import CANONICAL_CLASSES
from ml.dataset_loader import (
    WindBladeInspectionDataset,
    detection_collate_fn,
    discover_all_samples,
)
from ml.hardware import detect_compute_profile
from ml.models import NUM_DETECTION_CLASSES, create_model


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Foreground-weighted Focal Cross-Entropy + Foreground Soft Dice for thin interior cracks."""
    num_cls = logits.shape[1]
    cls_weights = torch.ones(num_cls, device=logits.device, dtype=logits.dtype)
    cls_weights[0] = 0.25  # Background down-weighted so thin cracks are not drowned out
    if num_cls > 1:
        cls_weights[1:] = 2.5
        cls_weights[1] = 3.5  # Extra weight on canonical class 0 ('crack')

    log_probs = F.log_softmax(logits, dim=1)
    ce_per_px = F.nll_loss(log_probs, targets, weight=cls_weights, reduction="none")
    pt = torch.exp(-F.nll_loss(log_probs, targets, reduction="none"))
    focal_ce = (((1.0 - pt) ** 2.0) * ce_per_px).mean()

    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=num_cls).permute(0, 3, 1, 2).float()
    # Compute Soft Dice over foreground classes present in batch (skip background channel 0)
    fg_probs = probs[:, 1:]
    fg_targets = one_hot[:, 1:]
    intersection = (fg_probs * fg_targets).sum(dim=(0, 2, 3))
    union = (fg_probs + fg_targets).sum(dim=(0, 2, 3))
    present = fg_targets.sum(dim=(0, 2, 3)) > 0
    if present.any():
        dice_per_cls = (2.0 * intersection[present] + 1e-6) / (union[present] + 1e-6)
        dice_loss = 1.0 - dice_per_cls.mean()
    else:
        dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (union + 1e-6)).mean()
    return 0.45 * focal_ce + 0.55 * dice_loss


def train_model(
    dataset_root: Path,
    storage_root: Path,
    architecture: str = "blade_mask_rcnn",
    epochs: int = 10,
    lr: float = 5e-4,
    image_size: int = 512,
    seed: int = 42,
    batch_size_cfg: str = "auto",
    num_workers_cfg: str = "auto",
    requested_device: str = "auto",
    enable_amp: bool = True,
    early_stopping_patience: int = 5,
    max_samples: Optional[int] = None,
    resume_checkpoint: Optional[Path] = None,
    model_version: Optional[str] = None,
    tile_high_res: bool = True,
    tile_size: Optional[int] = None,
    grad_accum_steps: int = 1,
) -> Dict[str, Any]:
    """Train a brand-new wind turbine defect model from scratch with full experiment logging."""
    set_deterministic_seed(seed)
    profile = detect_compute_profile(
        requested_device=requested_device,
        enable_amp=enable_amp,
        batch_size_cfg=batch_size_cfg,
        num_workers_cfg=num_workers_cfg,
    )
    device = torch.device(profile.device_str)

    all_samples = discover_all_samples(Path(dataset_root))
    if not all_samples:
        raise RuntimeError(f"No annotated samples discovered under '{dataset_root}'.")
    if tile_high_res:
        t_sz = tile_size or image_size
        tiles_dir = Path(storage_root) / "datasets" / "processed" / f"tiles_{t_sz}"
        all_samples = tile_high_res_records(
            all_samples,
            tiles_output_dir=tiles_dir,
            tile_size=t_sz,
            overlap=0.15,
            seed=seed,
        )

    if max_samples is not None and len(all_samples) > max_samples:
        # Stratified selection: preserve all rare-class samples (crack, erosion, scratches) first
        rare_classes = {"crack", "delamination", "leading_edge_erosion", "trailing_edge_damage", "surface_scratches"}
        rare_samples = [
            s for s in all_samples if any(a["class_name"] in rare_classes for a in s.get("annotations", []))
        ]
        other_samples = [
            s for s in all_samples if not any(a["class_name"] in rare_classes for a in s.get("annotations", []))
        ]
        rng_sel = random.Random(seed)
        rng_sel.shuffle(rare_samples)
        rng_sel.shuffle(other_samples)
        keep_rare = rare_samples[:max_samples]
        rem = max(0, max_samples - len(keep_rare))
        all_samples = keep_rare + other_samples[:rem]

    split_res = grouped_leakage_free_split(all_samples, seed=seed)
    train_samples = split_res["splits"]["train"]
    val_samples = split_res["splits"]["val"] or train_samples[: max(1, len(train_samples) // 5)]
    test_samples = split_res["splits"]["test"] or val_samples

    mode = "segmentation" if architecture == "blade_crack_unet" else "detection"
    train_ds = WindBladeInspectionDataset(train_samples, image_size=image_size, mode=mode, augment=True)
    val_ds = WindBladeInspectionDataset(val_samples, image_size=image_size, mode=mode, augment=False)

    collate = None if mode == "segmentation" else detection_collate_fn
    loader_kwargs: Dict[str, Any] = {
        "batch_size": profile.recommended_batch_size,
        "num_workers": profile.recommended_num_workers,
        "collate_fn": collate,
        "pin_memory": (profile.backend == "cuda"),
    }
    if profile.recommended_num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    # Class-balanced sampler so rare classes (e.g. hairline crack) are not drowned out
    cls_counts: Counter[int] = Counter()
    for s in train_samples:
        for ann in s.get("annotations", []):
            cls_counts[int(ann["class_id"])] += 1
    if cls_counts:
        max_c = max(cls_counts.values())
        sample_weights = []
        for s in train_samples:
            anns = s.get("annotations", [])
            if not anns:
                sample_weights.append(1.0)
            else:
                w_best = max(min(20.0, (max_c / max(1, cls_counts[int(a["class_id"])])) ** 0.5) for a in anns)
                sample_weights.append(float(w_best))
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_samples), replacement=True)
        train_loader = DataLoader(train_ds, sampler=sampler, **loader_kwargs)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    # Auto gradient accumulation to maintain stable gradients on small batch sizes
    eff_accum = max(1, grad_accum_steps)
    if grad_accum_steps == 1 and profile.recommended_batch_size < 4:
        eff_accum = max(1, 4 // profile.recommended_batch_size)

    model = create_model(architecture=architecture, image_size=image_size, num_classes=NUM_DETECTION_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(profile.backend == "cuda" and profile.amp_enabled))

    version_tag = model_version or f"v1.0.0-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
    ckpt_dir = Path(storage_root) / "checkpoints" / version_tag
    model_dir = Path(storage_root) / "models" / version_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save test manifest for independent evaluation
    (model_dir / "test_split.json").write_text(
        json.dumps({"samples": test_samples, "split_info": {k: v for k, v in split_res.items() if k != "splits"}}, indent=2),
        encoding="utf-8",
    )

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    history: List[Dict[str, Any]] = []

    if resume_checkpoint and Path(resume_checkpoint).is_file():
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    log_path = Path(storage_root) / "logs" / f"train_{version_tag}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if profile.backend == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, epochs):
        ep_t0 = time.perf_counter()
        model.train()
        train_losses: List[float] = []
        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader, start=1):
            with torch.amp.autocast(
                device_type=profile.backend if profile.backend in ("cuda", "cpu") else "cpu",
                enabled=(profile.backend == "cuda" and profile.amp_enabled),
            ):
                if mode == "segmentation":
                    imgs, masks = batch
                    imgs = imgs.to(device)
                    masks = masks.to(device)
                    logits = model(imgs)
                    loss = _segmentation_loss(logits, masks)
                else:
                    imgs, targets = batch
                    imgs = [im.to(device) for im in imgs]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(imgs, targets)
                    loss = sum(loss_dict.values())

            scaled_loss = loss / eff_accum
            scaler.scale(scaled_loss).backward()
            if step_idx % eff_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_losses.append(float(loss.detach().cpu().item()))

        scheduler.step()

        # Validation loss pass
        val_losses: List[float] = []
        if mode == "segmentation":
            model.eval()
            with torch.no_grad():
                for imgs, masks in val_loader:
                    imgs, masks = imgs.to(device), masks.to(device)
                    val_losses.append(float(_segmentation_loss(model(imgs), masks).item()))
        else:
            # Torchvision detection models return losses only in train() mode with targets
            model.train()
            with torch.no_grad():
                for imgs, targets in val_loader:
                    imgs = [im.to(device) for im in imgs]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(imgs, targets)
                    val_losses.append(float(sum(loss_dict.values()).item()))

        avg_train = sum(train_losses) / max(1, len(train_losses))
        avg_val = sum(val_losses) / max(1, len(val_losses))
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
            if profile.backend == "cuda"
            else 0.0
        )

        rec = {
            "epoch": epoch + 1,
            "train_loss": round(avg_train, 5),
            "val_loss": round(avg_val, 5),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "peak_vram_mb": peak_vram_mb,
            "epoch_sec": round(time.perf_counter() - ep_t0, 2),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        history.append(rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        ckpt_payload = {
            "epoch": epoch,
            "architecture": architecture,
            "image_size": image_size,
            "num_classes": NUM_DETECTION_CLASSES,
            "classes": CANONICAL_CLASSES,
            "pretrained_crack_weights": False,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "version": version_tag,
        }
        torch.save(ckpt_payload, ckpt_dir / "last.pt")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            ckpt_payload["best_val_loss"] = best_val_loss
            torch.save(ckpt_payload, ckpt_dir / "best.pt")
            torch.save(ckpt_payload, model_dir / "weights.pt")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                break

    metadata = {
        "model_version": version_tag,
        "architecture": architecture,
        "pretrained_crack_weights": False,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "classes": CANONICAL_CLASSES,
        "image_size": image_size,
        "seed": seed,
        "compute_profile": profile.to_dict(),
        "dataset_root": str(dataset_root),
        "split_counts": split_res["counts"],
        "epochs_completed": len(history),
        "best_val_loss": round(best_val_loss, 5),
        "weights_path": str(model_dir / "weights.pt"),
        "last_checkpoint_path": str(ckpt_dir / "last.pt"),
        "training_log_path": str(log_path),
        "history": history,
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom wind turbine blade defect model from scratch.")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--storage-root", required=True)
    parser.add_argument("--architecture", default="blade_mask_rcnn", choices=["blade_mask_rcnn", "blade_crack_unet", "blade_faster_rcnn"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--num-workers", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--no-tile", action="store_true", help="Disable high-res tiling before training.")
    parser.add_argument("--tile-size", type=int, default=None, help="Optional tile crop size (defaults to image_size).")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    args = parser.parse_args()

    meta = train_model(
        dataset_root=Path(args.dataset_root),
        storage_root=Path(args.storage_root),
        architecture=args.architecture,
        epochs=args.epochs,
        lr=args.lr,
        image_size=args.image_size,
        seed=args.seed,
        batch_size_cfg=args.batch_size,
        num_workers_cfg=args.num_workers,
        requested_device=args.device,
        max_samples=args.max_samples,
        resume_checkpoint=Path(args.resume) if args.resume else None,
        model_version=args.version,
        tile_high_res=not args.no_tile,
        tile_size=args.tile_size,
        grad_accum_steps=args.grad_accum_steps,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
