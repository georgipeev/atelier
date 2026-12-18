from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .catalog import CATEGORIES, STYLE_BY_ID, STYLES, serialize_style
from .downloader import ensure_model_downloaded, is_model_cached
from .engine import stylize_image_bytes

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

app = FastAPI(title="Atelier — Local Photo Style Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/styles")
async def list_styles() -> JSONResponse:
    items = [serialize_style(s, cached=is_model_cached(s)) for s in STYLES]
    return JSONResponse({"categories": CATEGORIES, "styles": items})


@app.post("/api/styles/{style_id}/download")
async def download_style(style_id: str) -> JSONResponse:
    style = STYLE_BY_ID.get(style_id)
    if not style:
        raise HTTPException(status_code=404, detail="Style not found.")
    try:
        await asyncio.to_thread(ensure_model_downloaded, style)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Model download failed: {exc}") from exc
    return JSONResponse({"ok": True, "style_id": style_id, "cached": True})


@app.post("/api/stylize")
async def stylize(
    image: UploadFile = File(...),
    style_id: str = Form(...),
    strength: float = Form(1.0),
    preserve_color: bool = Form(False),
    max_dim: int = Form(640),
) -> Response:
    if style_id not in STYLE_BY_ID:
        raise HTTPException(status_code=404, detail=f"Unknown style '{style_id}'.")

    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit.")

    try:
        png_bytes, meta = await asyncio.to_thread(
            stylize_image_bytes,
            raw,
            style_id,
            strength,
            preserve_color,
            max_dim,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Stylization failed: {exc}") from exc

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Style-Id": meta["style_id"],
            "X-Output-Width": str(meta["width"]),
            "X-Output-Height": str(meta["height"]),
            "X-Elapsed-Ms": str(meta["elapsed_ms"]),
            "X-Inference-Ms": str(meta["inference_ms"]),
        },
    )
