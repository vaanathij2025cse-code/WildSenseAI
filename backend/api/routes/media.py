"""Safe local media listing & serving routes for generated outputs and licensed sample assets."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from backend.core.config import Settings, get_settings

router = APIRouter(prefix="/v1/media", tags=["Media Assets & Samples"])

_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac"}


def _get_settings(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def _safe_resolve_under(base_dir: Path, raw_subpath: str) -> Path:
    cleaned = raw_subpath.replace("\\", "/").lstrip("/")
    root = base_dir.resolve()
    candidate = (root / cleaned).resolve()
    if not candidate.is_relative_to(root):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid media path.")
    if not candidate.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media file not found.")
    return candidate


@router.get(
    "/samples",
    summary="List local licensed sample images and audio clips for offline testing",
)
def list_sample_media(request: Request) -> dict[str, Any]:
    """Enumerate available files inside sample_inputs/ safely without raw host paths."""
    settings = _get_settings(request)
    samples_root = settings.sample_inputs_dir.resolve()
    items: list[dict[str, Any]] = []
    if samples_root.is_dir():
        for path in sorted(samples_root.rglob("*")):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext in _IMAGE_EXTS:
                modality = "image"
            elif ext in _VIDEO_EXTS:
                modality = "video"
            elif ext in _AUDIO_EXTS:
                modality = "audio"
            else:
                continue
            rel = path.relative_to(samples_root).as_posix()
            items.append(
                {
                    "name": path.name,
                    "relative_path": rel,
                    "category": path.parent.name if path.parent != samples_root else "general",
                    "modality": modality,
                    "size_bytes": path.stat().st_size,
                    "url": f"{settings.api_prefix}/v1/media/samples/{rel}",
                    "demonstration_only": True,
                }
            )
    return {"total": len(items), "items": items}


@router.get(
    "/samples/{asset_path:path}",
    summary="Serve a licensed local demonstration file safely from sample_inputs/",
)
def serve_sample_asset(asset_path: str, request: Request) -> FileResponse:
    settings = _get_settings(request)
    target = _safe_resolve_under(settings.sample_inputs_dir, asset_path)
    media_type, _ = mimetypes.guess_type(target.name)
    return FileResponse(path=target, media_type=media_type or "application/octet-stream")


@router.get(
    "/outputs/{asset_path:path}",
    summary="Serve generated annotated vision/wildlife media safely from outputs/",
)
def serve_output_asset(asset_path: str, request: Request) -> FileResponse:
    settings = _get_settings(request)
    cleaned = asset_path.replace("\\", "/").lstrip("/")
    if cleaned.startswith("outputs/"):
        cleaned = cleaned[len("outputs/") :]
    target = _safe_resolve_under(settings.outputs_dir, cleaned)
    media_type, _ = mimetypes.guess_type(target.name)
    return FileResponse(path=target, media_type=media_type or "application/octet-stream")
