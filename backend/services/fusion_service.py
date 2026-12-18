"""Multimodal evidence fusion orchestration service."""

from __future__ import annotations

import logging
from typing import Any

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InvalidMediaError
from backend.engines.fusion_engine import MultimodalFusionEngine, get_fusion_engine
from backend.schemas.detection import DetectionEvent
from backend.schemas.fusion import FusionRequest, FusionResponse, ObservationContext
from backend.services.audio_service import AudioService
from backend.services.vision_service import VisionService

logger = logging.getLogger("wildsense.services.fusion")


class FusionService:
    """Reuses cached VisionService and AudioService pipelines and fuses their outputs."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        vision_service: VisionService | None = None,
        audio_service: AudioService | None = None,
        fusion_engine: MultimodalFusionEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vision_service = vision_service or VisionService(settings=self.settings)
        self.audio_service = audio_service or AudioService(settings=self.settings)
        self.fusion_engine = fusion_engine or get_fusion_engine(self.settings)

    def fuse_events(self, request: FusionRequest) -> FusionResponse:
        """Fuse precomputed standardized DetectionEvent items and optional signal context."""
        return self.fusion_engine.fuse(request)

    def analyze_and_fuse(
        self,
        *,
        image_bytes: bytes | None = None,
        image_filename: str | None = None,
        video_bytes: bytes | None = None,
        video_filename: str | None = None,
        audio_bytes: bytes | None = None,
        audio_filename: str | None = None,
        context: ObservationContext | None = None,
        vision_context: ObservationContext | None = None,
        audio_context: ObservationContext | None = None,
        time_window_sec: float | None = None,
        max_distance_meters: float | None = None,
        min_model_score: float | None = None,
        vision_confidence_threshold: float | None = None,
        audio_confidence_threshold: float | None = None,
        audio_top_k: int | None = None,
        audio_analysis_mode: str | None = None,
        frame_stride: int | None = None,
        max_frames: int | None = None,
        save_annotated_vision: bool = False,
        include_audio_embeddings: bool = True,
    ) -> FusionResponse:
        """Run vision and/or audio pipelines using cached models and fuse all evidence."""
        if image_bytes is None and video_bytes is None and audio_bytes is None:
            raise InvalidMediaError(
                "At least one media upload ('image', 'video', or 'audio') must be provided."
            )

        events: list[DetectionEvent] = []
        audio_signal_summary: dict[str, Any] | None = None
        preserved_embedding: dict[str, Any] | None = None

        if image_bytes is not None:
            img_res = self.vision_service.analyze_image_bytes(
                image_bytes,
                filename=image_filename or "upload.jpg",
                confidence_threshold=vision_confidence_threshold,
                save_annotated=save_annotated_vision,
            )
            events.extend(img_res.detections)

        if video_bytes is not None:
            vid_res = self.vision_service.analyze_video_bytes(
                video_bytes,
                filename=video_filename or "upload.mp4",
                confidence_threshold=vision_confidence_threshold,
                frame_stride=frame_stride,
                max_frames=max_frames,
                save_annotated=save_annotated_vision,
            )
            events.extend(vid_res.detections)

        if audio_bytes is not None:
            aud_res = self.audio_service.analyze_audio_bytes(
                audio_bytes,
                filename=audio_filename or "upload.wav",
                analysis_mode=audio_analysis_mode,
                confidence_threshold=audio_confidence_threshold,
                top_k=audio_top_k,
                include_embeddings=include_audio_embeddings,
            )
            events.extend(aud_res.predictions)
            audio_signal_summary = {
                "analysis_mode": aud_res.analysis_mode,
                "duration_sec": aud_res.summary_features.duration_sec,
                "rms_mean": aud_res.summary_features.rms_mean,
                "rms_max": aud_res.summary_features.rms_max,
                "spectral_centroid_mean_hz": aud_res.summary_features.spectral_centroid_mean_hz,
                "is_silent": aud_res.summary_features.is_silent,
            }
            if aud_res.recording_summary.embedding_dim is not None:
                preserved_embedding = {
                    "model_name": aud_res.model_status.engine_name,
                    "embedding_dim": aud_res.recording_summary.embedding_dim,
                    "mean_embedding": aud_res.recording_summary.mean_embedding,
                    "note": (
                        "1024-D YAMNet audio embeddings preserved separately for downstream "
                        "ML modules; not averaged with visual features."
                    ),
                }

        fusion_req = FusionRequest(
            events=events,
            context=context,
            vision_context=vision_context,
            audio_context=audio_context,
            audio_signal_summary=audio_signal_summary,
            time_window_sec=time_window_sec,
            max_distance_meters=max_distance_meters,
            min_model_score=min_model_score,
        )
        response = self.fusion_engine.fuse(fusion_req)
        response.audio_embedding_preserved = preserved_embedding
        return response
