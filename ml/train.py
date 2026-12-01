"""Custom PyTorch training pipeline (from scratch, resumable, AMP, early stopping, versioned)."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.preprocess import grouped_leakage_free_split
from datasets.taxonomy import CANONICAL_CLASSES
from ml.dataset_loader import (
    WindBladeInspectionDataset,
    detection_collate_fn,
    discover_yolo_samples,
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
    """Combined Cross-Entropy + Soft Dice loss for thin crack segmentation."""
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    intersection = (probs * one_hot).sum(dim=(0, 2, 3))
    union = (probs + one_hot).sum(dim=(0, 2, 3))
    dice_loss = 1.0 - ((2.0 * intersection + 1e-6) / (union + 1e-6)).mean()
    return 0.5 * ce + 0.5 * dice_loss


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

    all_samples = discover_yolo_samples(Path(dataset_root))
    if not all_samples:
        raise RuntimeError(f"No annotated samples discovered under '{dataset_root}'.")
    if max_samples is not None:
        all_samples = all_samples[:max_samples]

    split_res = grouped_leakage_free_split(all_samples, seed=seed)
    train_samples = split_res["splits"]["train"]
    val_samples = split_res["splits"]["val"] or train_samples[: max(1, len(train_samples) // 5)]
    test_samples = split_res["splits"]["test"] or val_samples

    mode = "segmentation" if architecture == "blade_crack_unet" else "detection"
    train_ds = WindBladeInspectionDataset(train_samples, image_size=image_size, mode=mode)
    val_ds = WindBladeInspectionDataset(val_samples, image_size=image_size, mode=mode)

    collate = None if mode == "segmentation" else detection_collate_fn
    train_loader = DataLoader(
        train_ds,
        batch_size=profile.recommended_batch_size,
        shuffle=True,
        num_workers=profile.recommended_num_workers,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=profile.recommended_batch_size,
        shuffle=False,
        num_workers=profile.recommended_num_workers,
        collate_fn=collate,
    )

    model = create_model(architecture=architecture, image_size=image_size, num_classes=NUM_DETECTION_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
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
        model.train()
        train_losses: List[float] = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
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

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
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
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
