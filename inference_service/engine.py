"""Real-time GPU/CPU inference engine consuming live Rover MJPEG stream."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
import requests
import torch

from datasets.preprocess import apply_interior_clahe
from datasets.taxonomy import CANONICAL_CLASSES
from inference_service.severity import assess_preliminary_severity
from inference_service.tracker import DefectTracker
from ml.hardware import detect_compute_profile
from ml.models import NUM_DETECTION_CLASSES, create_model

logger = logging.getLogger("inference_engine")

CLASS_COLORS_BGR: Dict[str, tuple[int, int, int]] = {
    "crack": (68, 82, 255),
    "delamination": (0, 165, 255),
    "leading_edge_erosion": (0, 215, 255),
    "trailing_edge_damage": (255, 140, 0),
    "surface_scratches": (255, 213, 0),
    "other_visible_damage": (200, 80, 220),
    "healthy_surface": (160, 229, 32),
}


class ModelPredictor:
    """Loads newly trained model weights and runs inference on BGR frames."""

    def __init__(
        self,
        weights_path: Path,
        conf_threshold: float = 0.35,
        requested_device: str = "auto",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.profile = detect_compute_profile(requested_device=requested_device)
        self.device = torch.device(self.profile.device_str)

        ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=False)
        self.architecture = ckpt["architecture"]
        self.image_size = int(ckpt["image_size"])
        self.model_version = str(ckpt.get("version", "unknown"))
        self.classes = list(ckpt.get("classes", CANONICAL_CLASSES))
        self.num_classes = int(ckpt.get("num_classes", NUM_DETECTION_CLASSES))

        self.model = create_model(self.architecture, image_size=self.image_size, num_classes=self.num_classes)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device).eval()

    def predict_frame(self, frame_bgr: np.ndarray, interior_clahe: bool = True) -> Dict[str, Any]:
        """Run inference on a single BGR frame, returning detections + overlay BGR image."""
        t0 = time.perf_counter()
        orig_h, orig_w = frame_bgr.shape[:2]
        resized_bgr = cv2.resize(frame_bgr, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        if interior_clahe:
            resized_bgr = apply_interior_clahe(resized_bgr)
        resized = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1)

        detections: List[Dict[str, Any]] = []
        overlay = frame_bgr.copy()

        with torch.no_grad():
            if self.architecture == "blade_crack_unet":
                logits = self.model(tensor.unsqueeze(0).to(self.device))
                probs = torch.softmax(logits, dim=1).squeeze(0)
                pred_cls = torch.argmax(probs, dim=0).cpu().numpy().astype(np.uint8)
                max_prob = torch.max(probs, dim=0).values.cpu().numpy()

                for cid in range(1, len(self.classes) + 1):
                    cname = self.classes[cid - 1]
                    if cname == "healthy_surface":
                        continue
                    binary = (pred_cls == cid).astype(np.uint8)
                    if binary.sum() < 20:
                        continue
                    resized_mask = cv2.resize(binary, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                    num_lbl, labels_cc, stats, _ = cv2.connectedComponentsWithStats(resized_mask)
                    for cc_idx in range(1, num_lbl):
                        x, y, bw, bh, area = stats[cc_idx]
                        if area < 25:
                            continue
                        conf = float(max_prob[pred_cls == cid].mean())
                        if conf < self.conf_threshold:
                            continue
                        color = CLASS_COLORS_BGR.get(cname, (0, 213, 255))
                        cc_mask = (labels_cc == cc_idx)
                        overlay[cc_mask] = (0.55 * overlay[cc_mask] + 0.45 * np.array(color)).astype(np.uint8)
                        detections.append(
                            {
                                "class_name": cname,
                                "confidence": round(conf, 4),
                                "bbox_xyxy": [float(x), float(y), float(x + bw), float(y + bh)],
                                "area_ratio": round(float(area) / max(1, orig_w * orig_h), 5),
                                "has_mask": True,
                            }
                        )
            else:
                out = self.model([tensor.to(self.device)])[0]
                sx = orig_w / self.image_size
                sy = orig_h / self.image_size
                boxes = out["boxes"].cpu().numpy()
                scores = out["scores"].cpu().numpy()
                labels = out["labels"].cpu().numpy()
                masks = out.get("masks")
                masks_np = masks.cpu().numpy() if masks is not None else None

                for idx, (box, score, lbl) in enumerate(zip(boxes, scores, labels)):
                    if score < self.conf_threshold:
                        continue
                    cls_idx = int(lbl) - 1
                    if not (0 <= cls_idx < len(self.classes)):
                        continue
                    cname = self.classes[cls_idx]
                    x1, y1, x2, y2 = box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy
                    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                    has_mask = False
                    if masks_np is not None and idx < len(masks_np):
                        m_raw = (masks_np[idx, 0] > 0.5).astype(np.uint8)
                        m_orig = cv2.resize(m_raw, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST) > 0
                        if m_orig.any():
                            has_mask = True
                            color = CLASS_COLORS_BGR.get(cname, (0, 213, 255))
                            overlay[m_orig] = (0.55 * overlay[m_orig] + 0.45 * np.array(color)).astype(np.uint8)
                            area = float(m_orig.sum())

                    detections.append(
                        {
                            "class_name": cname,
                            "confidence": round(float(score), 4),
                            "bbox_xyxy": [round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1)],
                            "area_ratio": round(area / max(1, orig_w * orig_h), 5),
                            "has_mask": has_mask,
                        }
                    )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detections": detections,
            "overlay_bgr": overlay,
            "inference_latency_ms": round(latency_ms, 2),
        }


def draw_detections_overlay(
    overlay_bgr: np.ndarray,
    tracked_detections: List[Dict[str, Any]],
    fps: float,
    latency_ms: float,
) -> np.ndarray:
    """Draw bounding boxes, tracking IDs, severity tags, and live telemetry onto frame."""
    canvas = overlay_bgr.copy()
    for det in tracked_detections:
        cname = det["class_name"]
        color = CLASS_COLORS_BGR.get(cname, (0, 213, 255))
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        sev = det.get("preliminary_severity", "Low")
        tid = det.get("tracking_id", "")
        label = f"{tid} {cname} {det['confidence']:.2f} [{sev}]"
        cv2.rectangle(canvas, (x1, max(0, y1 - 20)), (min(canvas.shape[1], x1 + len(label) * 7 + 8), y1), color, -1)
        cv2.putText(canvas, label, (x1 + 4, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (10, 15, 22), 1, cv2.LINE_AA)

    hud = f"FPS: {fps:.1f} | Latency: {latency_ms:.1f}ms | Detections: {len(tracked_detections)}"
    cv2.rectangle(canvas, (8, 8), (420, 32), (8, 13, 22), -1)
    cv2.putText(canvas, hud, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 213, 255), 1, cv2.LINE_AA)
    return canvas


class LiveStreamInferencePipeline:
    """Bounded latest-frame MJPEG consumer + GPU inference worker + dual-feed publisher."""

    def __init__(
        self,
        stream_url: str,
        predictor: Optional[ModelPredictor] = None,
        queue_maxsize: int = 2,
        tracker_iou: float = 0.30,
        tracker_max_missed: int = 15,
        on_detection_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.stream_url = stream_url
        self.predictor = predictor
        self.frame_queue: queue.Queue[bytes] = queue.Queue(maxsize=max(1, queue_maxsize))
        self.tracker = DefectTracker(iou_threshold=tracker_iou, max_missed_frames=tracker_max_missed)
        self.on_detection_callback = on_detection_callback

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None

        self.connection_status = "DISCONNECTED"
        self.last_error: Optional[str] = None
        self.latest_original_jpeg: Optional[bytes] = None
        self.latest_annotated_jpeg: Optional[bytes] = None
        self.latest_telemetry: Dict[str, Any] = {
            "fps": 0.0,
            "inference_latency_ms": 0.0,
            "detections": [],
            "unique_defects_count": 0,
            "connection_status": "DISCONNECTED",
        }

    def start(self) -> None:
        if self._reader_thread and self._reader_thread.is_alive():
            return
        self._stop_event.clear()
        self._reader_thread = threading.Thread(target=self._capture_loop, daemon=True, name="mjpeg-reader")
        self._worker_thread = threading.Thread(target=self._inference_loop, daemon=True, name="gpu-infer")
        self._reader_thread.start()
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._reader_thread:
            self._reader_thread.join(timeout=2.0)
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
        self.connection_status = "STOPPED"

    def _push_latest_frame(self, jpg_bytes: bytes) -> None:
        while self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.frame_queue.put_nowait(jpg_bytes)
        except queue.Full:
            pass

    def _capture_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                self.connection_status = "CONNECTING"
                with requests.get(self.stream_url, stream=True, timeout=(3.0, 5.0)) as resp:
                    resp.raise_for_status()
                    self.connection_status = "CONNECTED"
                    self.last_error = None
                    backoff = 1.0
                    buf = bytearray()
                    for chunk in resp.iter_content(chunk_size=16384):
                        if self._stop_event.is_set():
                            break
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        start = buf.find(b"\xff\xd8")
                        end = buf.find(b"\xff\xd9", start + 2) if start != -1 else -1
                        while start != -1 and end != -1:
                            jpg = bytes(buf[start : end + 2])
                            del buf[: end + 2]
                            with self._lock:
                                self.latest_original_jpeg = jpg
                            self._push_latest_frame(jpg)
                            start = buf.find(b"\xff\xd8")
                            end = buf.find(b"\xff\xd9", start + 2) if start != -1 else -1
            except Exception as exc:
                self.connection_status = "RECONNECTING"
                self.last_error = str(exc)
                time.sleep(min(backoff, 8.0))
                backoff = min(8.0, backoff * 2.0)

    def process_single_jpeg(self, jpg_bytes: bytes, fps: float = 0.0) -> Dict[str, Any]:
        """Decode JPEG, run model + tracker + severity, and encode annotated JPEG."""
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            raise ValueError("Failed to decode JPEG frame.")

        if self.predictor is None:
            overlay = frame_bgr.copy()
            cv2.putText(overlay, "MODEL NOT LOADED", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            ok, enc = cv2.imencode(".jpg", overlay)
            return {
                "detections": [],
                "inference_latency_ms": 0.0,
                "annotated_jpeg": enc.tobytes() if ok else jpg_bytes,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        pred = self.predictor.predict_frame(frame_bgr)
        tracked = self.tracker.update(pred["detections"])
        for det in tracked:
            sev = assess_preliminary_severity(
                class_name=det["class_name"],
                area_ratio=det["area_ratio"],
                confidence=det["confidence"],
                observation_count=det["observation_count"],
            )
            det["preliminary_severity"] = sev.severity
            det["requires_expert_review"] = sev.requires_expert_review
            det["severity_rationale"] = sev.rationale

        final_img = draw_detections_overlay(pred["overlay_bgr"], tracked, fps=fps, latency_ms=pred["inference_latency_ms"])
        ok, enc = cv2.imencode(".jpg", final_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return {
            "detections": tracked,
            "inference_latency_ms": pred["inference_latency_ms"],
            "annotated_jpeg": enc.tobytes() if ok else jpg_bytes,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def _inference_loop(self) -> None:
        fps_ema = 0.0
        last_ts = time.monotonic()
        while not self._stop_event.is_set():
            try:
                jpg = self.frame_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            now = time.monotonic()
            dt = max(1e-4, now - last_ts)
            last_ts = now
            fps_ema = (1.0 / dt) if fps_ema == 0 else (0.85 * fps_ema + 0.15 * (1.0 / dt))
            try:
                res = self.process_single_jpeg(jpg, fps=fps_ema)
                with self._lock:
                    self.latest_annotated_jpeg = res["annotated_jpeg"]
                    self.latest_telemetry = {
                        "fps": round(fps_ema, 2),
                        "inference_latency_ms": res["inference_latency_ms"],
                        "detections": res["detections"],
                        "unique_defects_count": len(self.tracker.all_unique_tracks),
                        "connection_status": self.connection_status,
                        "last_error": self.last_error,
                        "timestamp": res["timestamp"],
                    }
                if self.on_detection_callback and res["detections"]:
                    self.on_detection_callback(self.latest_telemetry)
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("Inference frame error: %s", exc)
