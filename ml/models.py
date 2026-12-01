"""Brand-new custom Computer Vision architectures for wind turbine blade defect detection & segmentation.

STRICT COMPLIANCE:
- Zero dependency on, import of, or fine-tuning from any previous crack-detection model or weights.
- Trained strictly from scratch (`weights=None`) on newly acquired & verified datasets.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import FasterRCNN, MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from datasets.taxonomy import CANONICAL_CLASSES

# Background (0) + 7 canonical classes (1..7) for torchvision detection/mask models
NUM_DETECTION_CLASSES = len(CANONICAL_CLASSES) + 1


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for fine hairline crack contrast."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, mid, kernel_size=1)
        self.fc2 = nn.Conv2d(mid, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ConvResBlock(nn.Module):
    """Residual convolutional block with GroupNorm and SE attention."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = min(8, out_ch) if out_ch % min(8, out_ch) == 0 else 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        self.se = SEBlock(out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        out = self.se(out)
        return F.silu(out + residual)


class BladeCrackUNet(nn.Module):
    """Custom lightweight Attention-Residual U-Net for pixel-level blade defect segmentation.

    Built from scratch specifically to preserve thin crack topology and edge erosion masks.
    """

    def __init__(self, num_classes: int = NUM_DETECTION_CLASSES, base_ch: int = 32) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.enc1 = ConvResBlock(3, base_ch)
        self.enc2 = ConvResBlock(base_ch, base_ch * 2)
        self.enc3 = ConvResBlock(base_ch * 2, base_ch * 4)
        self.bottleneck = ConvResBlock(base_ch * 4, base_ch * 8)

        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ConvResBlock(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ConvResBlock(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ConvResBlock(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.up3(b)
        if d3.shape[-2:] != e3.shape[-2:]:
            d3 = F.interpolate(d3, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        if d2.shape[-2:] != e2.shape[-2:]:
            d2 = F.interpolate(d2, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


def build_mask_rcnn_from_scratch(
    num_classes: int = NUM_DETECTION_CLASSES,
    backbone_name: str = "resnet18",
    min_size: int = 480,
    max_size: int = 800,
) -> MaskRCNN:
    """Create a brand-new Mask R-CNN instance segmentation + detection model with random init."""
    backbone = resnet_fpn_backbone(
        backbone_name=backbone_name,
        weights=None,  # Strictly zero pre-trained weights imported
        trainable_layers=5,
    )
    anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.25, 0.5, 1.0, 2.0, 4.0),) * 5,  # Wide aspect ratios for thin cracks
    )
    model = MaskRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def build_faster_rcnn_from_scratch(
    num_classes: int = NUM_DETECTION_CLASSES,
    backbone_name: str = "resnet18",
    min_size: int = 480,
    max_size: int = 800,
) -> FasterRCNN:
    """Create a brand-new Faster R-CNN detection baseline with random initialization."""
    backbone = resnet_fpn_backbone(
        backbone_name=backbone_name,
        weights=None,
        trainable_layers=5,
    )
    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


SUPPORTED_ARCHITECTURES: Dict[str, str] = {
    "blade_mask_rcnn": "Instance Segmentation + Bounding Box (ResNet-FPN, wide crack anchors, from scratch)",
    "blade_crack_unet": "Pixel-Level Attention-Residual U-Net Segmentation (from scratch)",
    "blade_faster_rcnn": "Bounding-Box Detection Baseline (ResNet-FPN, from scratch)",
}


def create_model(architecture: str, image_size: int = 640, num_classes: int = NUM_DETECTION_CLASSES) -> nn.Module:
    """Instantiate a new custom model strictly without pre-existing crack weights."""
    if architecture == "blade_mask_rcnn":
        return build_mask_rcnn_from_scratch(num_classes=num_classes, min_size=image_size, max_size=max(image_size, 800))
    if architecture == "blade_crack_unet":
        return BladeCrackUNet(num_classes=num_classes)
    if architecture == "blade_faster_rcnn":
        return build_faster_rcnn_from_scratch(num_classes=num_classes, min_size=image_size, max_size=max(image_size, 800))
    raise ValueError(f"Unsupported architecture '{architecture}'. Choose from: {list(SUPPORTED_ARCHITECTURES)}")
