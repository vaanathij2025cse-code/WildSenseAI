"""Lightweight IoU-based multi-object tracker for sampled video frames."""

from __future__ import annotations

from dataclasses import dataclass

from backend.schemas.detection import BoundingBox, DetectionEvent
from backend.schemas.vision import TrackSummary


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes in the same coordinate space."""
    inter_x1 = max(box_a.x_min, box_b.x_min)
    inter_y1 = max(box_a.y_min, box_b.y_min)
    inter_x2 = min(box_a.x_max, box_b.x_max)
    inter_y2 = min(box_a.y_max, box_b.y_max)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a.x_max - box_a.x_min) * max(0.0, box_a.y_max - box_a.y_min)
    area_b = max(0.0, box_b.x_max - box_b.x_min) * max(0.0, box_b.y_max - box_b.y_min)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


@dataclass
class _ActiveTrack:
    track_id: int
    label: str
    species: str | None
    last_box: BoundingBox
    first_frame: int
    last_frame: int
    hits: int
    confidence_sum: float
    max_confidence: float
    missed_steps: int = 0


class SimpleIOUTracker:
    """Deterministic class-aware IoU tracker requiring no extra tracking packages."""

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 5) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_track_id = 1
        self._active_tracks: dict[int, _ActiveTrack] = {}
        self._archived_tracks: list[_ActiveTrack] = []

    def update(self, frame_index: int, detections: list[DetectionEvent]) -> list[DetectionEvent]:
        """Assign persistent track IDs to detections in the current sampled frame."""
        candidate_pairs: list[tuple[float, int, int]] = []
        for det_idx, det in enumerate(detections):
            if not det.bounding_boxes:
                continue
            det_box = det.bounding_boxes[0]
            for track_id, track in self._active_tracks.items():
                if track.label != det.label:
                    continue
                iou = compute_iou(det_box, track.last_box)
                if iou >= self.iou_threshold:
                    candidate_pairs.append((iou, track_id, det_idx))

        # Greedy assignment ordered by highest IoU first.
        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: dict[int, int] = {}

        for _iou, track_id, det_idx in candidate_pairs:
            if track_id in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(track_id)
            matched_dets[det_idx] = track_id

        # Age unmatched tracks and archive stale ones.
        stale_ids: list[int] = []
        for track_id, track in self._active_tracks.items():
            if track_id not in matched_tracks:
                track.missed_steps += 1
                if track.missed_steps > self.max_age:
                    stale_ids.append(track_id)

        for track_id in stale_ids:
            self._archived_tracks.append(self._active_tracks.pop(track_id))

        # Update matched tracks or spawn new tracks for unmatched detections.
        for det_idx, det in enumerate(detections):
            if not det.bounding_boxes:
                continue
            det_box = det.bounding_boxes[0]
            if det_idx in matched_dets:
                track_id = matched_dets[det_idx]
                track = self._active_tracks[track_id]
                track.last_box = det_box
                track.last_frame = frame_index
                track.hits += 1
                track.confidence_sum += det.confidence
                track.max_confidence = max(track.max_confidence, det.confidence)
                track.missed_steps = 0
                if det.species and not track.species:
                    track.species = det.species
            else:
                track_id = self._next_track_id
                self._next_track_id += 1
                self._active_tracks[track_id] = _ActiveTrack(
                    track_id=track_id,
                    label=det.label,
                    species=det.species,
                    last_box=det_box,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    hits=1,
                    confidence_sum=det.confidence,
                    max_confidence=det.confidence,
                )

            det.metadata["track_id"] = track_id

        return detections

    def summaries(self) -> list[TrackSummary]:
        """Return summaries for all tracks observed during the video run."""
        all_tracks = [*self._archived_tracks, *self._active_tracks.values()]
        all_tracks.sort(key=lambda t: t.track_id)
        return [
            TrackSummary(
                track_id=t.track_id,
                label=t.label,
                species=t.species,
                first_frame=t.first_frame,
                last_frame=t.last_frame,
                frame_hits=t.hits,
                max_confidence=round(t.max_confidence, 4),
                avg_confidence=round(t.confidence_sum / t.hits, 4),
            )
            for t in all_tracks
        ]
