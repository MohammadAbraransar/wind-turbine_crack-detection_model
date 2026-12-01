"""Multi-frame IoU & centroid defect tracker to separate unique defects from frame detections."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List


def _iou_xyxy(a: List[float], b: List[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class TrackedDefect:
    tracking_id: str
    class_name: str
    bbox_xyxy: List[float]
    max_confidence: float
    last_confidence: float
    max_area_ratio: float
    observation_count: int = 1
    missed_frames: int = 0
    first_seen_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_seen_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    persisted_to_db: bool = False


class DefectTracker:
    """Assigns stable tracking IDs across consecutive live video frames."""

    def __init__(self, iou_threshold: float = 0.30, max_missed_frames: int = 15) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._next_seq = 1
        self.active_tracks: Dict[str, TrackedDefect] = {}
        self.completed_tracks: Dict[str, TrackedDefect] = {}

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Match current frame detections to active tracks and return annotated detections."""
        now_iso = datetime.now(timezone.utc).isoformat()
        matched_track_ids = set()
        enriched: List[Dict[str, Any]] = []

        for det in detections:
            cname = det["class_name"]
            bbox = det["bbox_xyxy"]
            conf = float(det["confidence"])
            area_ratio = float(det.get("area_ratio", 0.0))

            best_tid = None
            best_iou = self.iou_threshold
            for tid, trk in self.active_tracks.items():
                if tid in matched_track_ids or trk.class_name != cname:
                    continue
                iou = _iou_xyxy(bbox, trk.bbox_xyxy)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None:
                trk = self.active_tracks[best_tid]
                trk.bbox_xyxy = bbox
                trk.last_confidence = conf
                trk.max_confidence = max(trk.max_confidence, conf)
                trk.max_area_ratio = max(trk.max_area_ratio, area_ratio)
                trk.observation_count += 1
                trk.missed_frames = 0
                trk.last_seen_at = now_iso
                matched_track_ids.add(best_tid)
                tid = best_tid
            else:
                tid = f"TRK-{self._next_seq:04d}"
                self._next_seq += 1
                trk = TrackedDefect(
                    tracking_id=tid,
                    class_name=cname,
                    bbox_xyxy=bbox,
                    max_confidence=conf,
                    last_confidence=conf,
                    max_area_ratio=area_ratio,
                    first_seen_at=now_iso,
                    last_seen_at=now_iso,
                )
                self.active_tracks[tid] = trk
                matched_track_ids.add(tid)

            det_copy = dict(det)
            det_copy["tracking_id"] = tid
            det_copy["observation_count"] = trk.observation_count
            enriched.append(det_copy)

        # Age unmatched tracks
        to_close = []
        for tid, trk in self.active_tracks.items():
            if tid not in matched_track_ids:
                trk.missed_frames += 1
                if trk.missed_frames > self.max_missed_frames:
                    to_close.append(tid)
        for tid in to_close:
            self.completed_tracks[tid] = self.active_tracks.pop(tid)

        return enriched

    @property
    def all_unique_tracks(self) -> List[TrackedDefect]:
        return list(self.completed_tracks.values()) + list(self.active_tracks.values())
