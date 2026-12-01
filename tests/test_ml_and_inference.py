"""Tests for brand-new CV model construction, multi-frame tracking, severity, and inference."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from inference_service.engine import LiveStreamInferencePipeline
from inference_service.severity import PRELIMINARY_DISCLAIMER, assess_preliminary_severity
from inference_service.tracker import DefectTracker
from ml.models import create_model


def test_models_instantiate_from_scratch():
    for arch in ("blade_crack_unet", "blade_faster_rcnn", "blade_mask_rcnn"):
        model = create_model(arch, image_size=256)
        model.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            if arch == "blade_crack_unet":
                out = model(x)
                assert out.shape == (1, 8, 256, 256)
            else:
                out = model([x[0]])
                assert isinstance(out, list) and "boxes" in out[0]


def test_defect_tracker_and_preliminary_severity():
    tracker = DefectTracker(iou_threshold=0.3, max_missed_frames=3)
    f1 = tracker.update([{"class_name": "crack", "bbox_xyxy": [100, 100, 160, 180], "confidence": 0.82, "area_ratio": 0.03}])
    f2 = tracker.update([{"class_name": "crack", "bbox_xyxy": [104, 102, 162, 182], "confidence": 0.85, "area_ratio": 0.03}])
    assert f1[0]["tracking_id"] == f2[0]["tracking_id"]
    assert f2[0]["observation_count"] == 2
    assert len(tracker.all_unique_tracks) == 1

    sev = assess_preliminary_severity("crack", area_ratio=0.09, confidence=0.85, observation_count=6)
    assert sev.severity == "Critical"
    assert sev.requires_expert_review is True
    assert PRELIMINARY_DISCLAIMER in sev.disclaimer


def test_inference_pipeline_single_frame_processing():
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    pipe = LiveStreamInferencePipeline(stream_url="http://127.0.0.1:9999/cam_feed", predictor=None)
    res = pipe.process_single_jpeg(buf.tobytes(), fps=12.5)
    assert "annotated_jpeg" in res and len(res["annotated_jpeg"]) > 0
