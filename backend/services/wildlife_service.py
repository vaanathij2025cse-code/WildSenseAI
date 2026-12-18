"""Standalone wildlife recognition service powered by local Google SpeciesNet."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from backend.core.config import Settings, get_settings
from backend.core.exceptions import InvalidMediaError
from backend.engines.speciesnet_adapter import SpeciesNetEngine, get_speciesnet_engine
from backend.preprocessing.vision import (
    decode_image_bytes,
    draw_detections,
    load_image_file,
    save_annotated_image,
    validate_image_extension,
)
from backend.schemas.wildlife import WildlifeAnalysisResponse, WildlifeModelStatus


def _format_output_path(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return str(path)


class WildlifeService:
    """Coordinates image validation, SpeciesNet + MegaDetector inference, and annotation."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: SpeciesNetEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_speciesnet_engine(self.settings)

    def get_status(self) -> WildlifeModelStatus:
        """Return local SpeciesNet asset and runtime availability status."""
        return self.engine.get_status()

    def _run_on_file_and_bgr(
        self,
        image_path: Path,
        image_bgr: np.ndarray,
        *,
        source_name: str,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        country: str | None = None,
        admin1_region: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> WildlifeAnalysisResponse:
        if (latitude is None) != (longitude is None):
            raise InvalidMediaError("Both 'latitude' and 'longitude' must be provided together.")

        conf = (
            self.settings.speciesnet_confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )
        k = self.settings.speciesnet_top_k if top_k is None else top_k

        run_res = self.engine.predict_image_file(
            image_path,
            source_name=source_name,
            confidence_threshold=conf,
            top_k=k,
            country=country,
            admin1_region=admin1_region,
            latitude=latitude,
            longitude=longitude,
        )

        annotated_path_str: str | None = None
        if save_annotated:
            annotated_bgr = draw_detections(image_bgr, run_res.detection_events)
            target_dir = output_dir or (self.settings.outputs_dir / "wildlife")
            saved_path = save_annotated_image(annotated_bgr, target_dir, source_name)
            annotated_path_str = _format_output_path(saved_path, self.settings.project_root)

        geo_ctx: dict[str, object] = {}
        if country:
            geo_ctx["country"] = country
        if admin1_region:
            geo_ctx["admin1_region"] = admin1_region
        if latitude is not None and longitude is not None:
            geo_ctx["latitude"] = latitude
            geo_ctx["longitude"] = longitude

        return WildlifeAnalysisResponse(
            source=source_name,
            model_status=self.engine.get_status(),
            device=run_res.device_used,
            confidence_threshold=conf,
            top_k=k,
            inference_latency_ms=run_res.inference_latency_ms,
            geographic_context=geo_ctx,
            total_detections=len(run_res.wildlife_detections),
            wildlife_detections=run_res.wildlife_detections,
            detections=run_res.detection_events,
            annotated_image_path=annotated_path_str,
            model_provenance=run_res.model_provenance,
        )

    def analyze_image_bytes(
        self,
        data: bytes,
        filename: str,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        country: str | None = None,
        admin1_region: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> WildlifeAnalysisResponse:
        """Validate uploaded image bytes, run SpeciesNet offline, and return structured detections."""
        ext = validate_image_extension(filename)
        image_bgr = decode_image_bytes(data, filename=filename)

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp_file:
            tmp_file.write(data)
            tmp_path = Path(tmp_file.name)

        try:
            return self._run_on_file_and_bgr(
                tmp_path,
                image_bgr,
                source_name=source or Path(filename).name,
                confidence_threshold=confidence_threshold,
                top_k=top_k,
                country=country,
                admin1_region=admin1_region,
                latitude=latitude,
                longitude=longitude,
                save_annotated=save_annotated,
                output_dir=output_dir,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    def analyze_image_file(
        self,
        image_path: Path,
        *,
        source: str | None = None,
        confidence_threshold: float | None = None,
        top_k: int | None = None,
        country: str | None = None,
        admin1_region: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        save_annotated: bool = True,
        output_dir: Path | None = None,
    ) -> WildlifeAnalysisResponse:
        """Run SpeciesNet offline on a local JPG, JPEG, or PNG image file."""
        image_bgr = load_image_file(image_path)
        return self._run_on_file_and_bgr(
            image_path,
            image_bgr,
            source_name=source or image_path.name,
            confidence_threshold=confidence_threshold,
            top_k=top_k,
            country=country,
            admin1_region=admin1_region,
            latitude=latitude,
            longitude=longitude,
            save_annotated=save_annotated,
            output_dir=output_dir,
        )
