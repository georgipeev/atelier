from __future__ import annotations

import threading
from pathlib import Path
import httpx

from .catalog import StyleDefinition

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_download_locks: dict[str, threading.Lock] = {}
_registry_lock = threading.Lock()


def _get_lock(filename: str) -> threading.Lock:
    with _registry_lock:
        if filename not in _download_locks:
            _download_locks[filename] = threading.Lock()
        return _download_locks[filename]


def get_model_path(style: StyleDefinition) -> Path | None:
    if not style.filename:
        return None
    return MODELS_DIR / style.filename


def is_model_cached(style: StyleDefinition) -> bool:
    path = get_model_path(style)
    if path is None:
        return True
    return path.is_file() and path.stat().st_size > 100_000


def ensure_model_downloaded(style: StyleDefinition) -> Path | None:
    """Download model weights once into models/ using an atomic temp-file swap."""
    path = get_model_path(style)
    if path is None:
        return None
    if is_model_cached(style):
        return path
    if not style.url:
        raise ValueError(f"Style {style.id} is missing a download URL.")

    lock = _get_lock(style.filename)
    with lock:
        if is_model_cached(style):
            return path

        tmp_path = path.with_suffix(path.suffix + ".part")
        try:
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                with client.stream(
                    "GET",
                    style.url,
                    headers={"User-Agent": "photo-style-studio/1.0"},
                ) as response:
                    response.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in response.iter_bytes(chunk_size=1024 * 256):
                            if chunk:
                                fh.write(chunk)
            if tmp_path.stat().st_size < 100_000:
                raise RuntimeError(
                    f"Downloaded file for {style.name} looks incomplete "
                    f"({tmp_path.stat().st_size} bytes)."
                )
            tmp_path.replace(path)
            return path
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
