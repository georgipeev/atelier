from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from .catalog import STYLE_BY_ID, StyleDefinition
from .downloader import ensure_model_downloaded
from .torch7_to_onnx import convert_torch7_to_onnx

_model_cache: dict[str, Any] = {}
_result_cache: OrderedDict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_MAX_RESULT_CACHE = 12
_cache_lock = threading.Lock()
_inference_lock = threading.Lock()


def _create_ort_session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # Suppress verbose graph warnings
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cpu_count = os.cpu_count() or 4
    opts.intra_op_num_threads = max(1, min(cpu_count, 8))
    opts.inter_op_num_threads = 1

    cpu_sess = ort.InferenceSession(
        str(path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )

    # On Apple Silicon macOS, CoreML accelerates fixed-shape ONNX models on the
    # Neural Engine / GPU, whereas dynamic-shape graphs incur recompilation overhead.
    available = ort.get_available_providers()
    if "CoreMLExecutionProvider" in available:
        inp_shape = cpu_sess.get_inputs()[0].shape
        is_static = all(isinstance(d, int) and d > 0 for d in inp_shape)
        if is_static:
            try:
                return ort.InferenceSession(
                    str(path),
                    sess_options=opts,
                    providers=[
                        ("CoreMLExecutionProvider", {"MLComputeUnits": "ALL"}),
                        "CPUExecutionProvider",
                    ],
                )
            except Exception:
                return cpu_sess

    return cpu_sess


def _get_loaded_model(style: StyleDefinition) -> Any:
    if style.engine == "algorithmic":
        return None
    with _cache_lock:
        if style.id in _model_cache:
            return _model_cache[style.id]

    path = ensure_model_downloaded(style)
    if path is None:
        return None

    if style.engine == "torch7":
        onnx_path = path.with_suffix(".onnx")
        try:
            if not (onnx_path.is_file() and onnx_path.stat().st_size > 100_000):
                convert_torch7_to_onnx(path, onnx_path)
            loaded: Any = _create_ort_session(onnx_path)
        except Exception:
            loaded = cv2.dnn.readNetFromTorch(str(path))
            loaded.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            loaded.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    else:
        loaded = _create_ort_session(path)

    with _cache_lock:
        _model_cache[style.id] = loaded
    return loaded


def _resize_to_max(rgb: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return rgb
    scale = max_dim / float(longest)
    new_w = max(64, int(round(w * scale)))
    new_h = max(64, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _run_torch7(model: Any, rgb: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    # Pad to multiple of 4 so 2x down/upsampling keeps exact spatial alignment
    pad_h = (4 - (h % 4)) % 4
    pad_w = (4 - (w % 4)) % 4
    if pad_h or pad_w:
        bgr_in = cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    else:
        bgr_in = bgr
    ih, iw = bgr_in.shape[:2]

    blob = cv2.dnn.blobFromImage(
        bgr_in,
        scalefactor=1.0,
        size=(iw, ih),
        mean=(103.939, 116.779, 123.680),
        swapRB=False,
        crop=False,
    )

    if isinstance(model, ort.InferenceSession):
        inp_name = model.get_inputs()[0].name
        out = model.run(None, {inp_name: blob})[0]
    else:
        model.setInput(blob)
        out = model.forward()

    out = out.reshape((3, out.shape[2], out.shape[3]))
    out[0] += 103.939
    out[1] += 116.779
    out[2] += 123.680
    out = out.transpose(1, 2, 0)
    out = np.clip(out, 0, 255).astype(np.uint8)
    result_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    result_rgb = result_rgb[:h, :w]
    if result_rgb.shape[:2] != (h, w):
        result_rgb = cv2.resize(result_rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    return result_rgb


def _make_blend_window(tile_size: int, overlap: int) -> np.ndarray:
    """Create a smooth 2D raised-cosine feather window for seamless tiling."""
    w1d = np.ones(tile_size, dtype=np.float32)
    if overlap > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap, dtype=np.float32)))
        w1d[:overlap] = np.maximum(ramp, 1e-3)
        w1d[-overlap:] = np.maximum(ramp[::-1], 1e-3)
    return np.outer(w1d, w1d)[:, :, None]


def _run_onnx_fns_tile(session: ort.InferenceSession, tile_rgb: np.ndarray) -> np.ndarray:
    inp_name = session.get_inputs()[0].name
    x = np.transpose(tile_rgb.astype(np.float32), (2, 0, 1))[None, ...]  # (1, 3, H, W), 0..255
    out = session.run(None, {inp_name: x})[0]
    out = np.squeeze(out, axis=0)
    out = np.transpose(out, (1, 2, 0))
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _run_onnx_fns(session: ort.InferenceSession, rgb: np.ndarray) -> np.ndarray:
    """Run ONNX Model Zoo Fast Neural Style (fixed 224x224) with seamless overlapping tiles."""
    inp_shape = session.get_inputs()[0].shape
    tile_h = inp_shape[2] if isinstance(inp_shape[2], int) else 224
    tile_w = inp_shape[3] if isinstance(inp_shape[3], int) else 224

    h, w = rgb.shape[:2]
    # Keep tiling brisk on laptop CPUs while preserving crisp brushwork
    work_max = min(max(h, w), 512)
    if max(h, w) > work_max:
        work = _resize_to_max(rgb, work_max)
    else:
        work = rgb

    wh, ww = work.shape[:2]
    # Ensure canvas is at least tile size using reflection padding
    pad_b = max(0, tile_h - wh)
    pad_r = max(0, tile_w - ww)
    if pad_b > 0 or pad_r > 0:
        padded = cv2.copyMakeBorder(work, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
    else:
        padded = work

    ph, pw = padded.shape[:2]
    overlap = 32
    stride_y = tile_h - overlap
    stride_x = tile_w - overlap

    ys = list(range(0, max(1, ph - tile_h + 1), stride_y))
    if ys[-1] != ph - tile_h:
        ys.append(ph - tile_h)
    xs = list(range(0, max(1, pw - tile_w + 1), stride_x))
    if xs[-1] != pw - tile_w:
        xs.append(pw - tile_w)

    window = _make_blend_window(tile_h, overlap)
    acc = np.zeros((ph, pw, 3), dtype=np.float32)
    weight_sum = np.zeros((ph, pw, 1), dtype=np.float32)

    for y in ys:
        for x in xs:
            tile = padded[y : y + tile_h, x : x + tile_w]
            styled_tile = _run_onnx_fns_tile(session, tile)
            acc[y : y + tile_h, x : x + tile_w] += styled_tile * window
            weight_sum[y : y + tile_h, x : x + tile_w] += window

    merged = (acc / np.maximum(weight_sum, 1e-6))[:wh, :ww]
    out_u8 = np.clip(merged, 0, 255).astype(np.uint8)
    if (wh, ww) != (h, w):
        out_u8 = cv2.resize(out_u8, (w, h), interpolation=cv2.INTER_CUBIC)
    return out_u8


def _to_mult32(val: int, minimum: int = 256) -> int:
    if val < minimum:
        return minimum
    return max(minimum, (val // 32) * 32)


def _run_onnx_animegan(session: ort.InferenceSession, rgb: np.ndarray) -> np.ndarray:
    inp = session.get_inputs()[0]
    shape = inp.shape  # either [B, H, W, 3] or [B, 3, H, W]
    is_nchw = len(shape) == 4 and shape[1] == 3
    h, w = rgb.shape[:2]

    if is_nchw and isinstance(shape[2], int) and isinstance(shape[3], int):
        # Fixed square NCHW model (e.g., face_paint_512_v2_0.onnx): pad to square so aspect ratio never distorts
        target_h, target_w = shape[2], shape[3]
        side = max(h, w)
        pad_top = (side - h) // 2
        pad_bottom = side - h - pad_top
        pad_left = (side - w) // 2
        pad_right = side - w - pad_left
        sq = cv2.copyMakeBorder(
            rgb, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_REFLECT_101
        )
        resized = cv2.resize(sq, (target_w, target_h), interpolation=cv2.INTER_AREA)
        x = (resized.astype(np.float32) / 127.5) - 1.0
        x = np.transpose(x, (2, 0, 1))[None, ...]
        out = session.run(None, {inp.name: x})[0]
        out = np.squeeze(out, axis=0)
        if out.shape[0] == 3:
            out = np.transpose(out, (1, 2, 0))
        out_u8 = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
        restored = cv2.resize(out_u8, (side, side), interpolation=cv2.INTER_CUBIC)
        return restored[pad_top : pad_top + h, pad_left : pad_left + w]

    # Dynamic NHWC (AnimeGANv2/v3) or dynamic NCHW
    new_h = _to_mult32(h)
    new_w = _to_mult32(w)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x = (resized.astype(np.float32) / 127.5) - 1.0
    if is_nchw:
        x = np.transpose(x, (2, 0, 1))[None, ...]
    else:
        x = x[None, ...]

    out = session.run(None, {inp.name: x})[0]
    out = np.squeeze(out, axis=0)
    if out.ndim == 3 and out.shape[0] == 3 and out.shape[2] != 3:
        out = np.transpose(out, (1, 2, 0))
    out_u8 = np.clip((out + 1.0) * 127.5, 0, 255).astype(np.uint8)
    if out_u8.shape[:2] != (h, w):
        out_u8 = cv2.resize(out_u8, (w, h), interpolation=cv2.INTER_CUBIC)
    return out_u8


def _run_algorithmic(style_id: str, rgb: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if style_id == "studio_watercolor":
        # Smooth pigment washes while keeping soft edges
        smooth = bgr.copy()
        for _ in range(3):
            smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=55, sigmaSpace=55)
        stylized = cv2.stylization(smooth, sigma_s=60, sigma_r=0.42)
        # Subtle warm vibrance boost
        hsv = cv2.cvtColor(stylized, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.15, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.04, 0, 255)
        out_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

    if style_id == "studio_comic_book":
        # Cel-shaded color regions + crisp India-ink contours
        color = bgr.copy()
        for _ in range(4):
            color = cv2.bilateralFilter(color, d=9, sigmaColor=75, sigmaSpace=75)
        # Mild color quantization for flat comic plates
        step = 24
        quant = (color // step) * step + step // 2
        color = cv2.addWeighted(color, 0.45, quant, 0.55, 0)

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(
            gray_blur,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            blockSize=9,
            C=6,
        )
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        comic = cv2.bitwise_and(color, edges_bgr)
        # Boost comic saturation slightly
        hsv = cv2.cvtColor(comic, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.25, 0, 255)
        out_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

    if style_id == "studio_charcoal":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (25, 25), sigmaX=0, sigmaY=0)
        dodge = cv2.divide(gray, np.maximum(255 - blur, 1), scale=256.0)
        # Deepen blacks for fine-art charcoal weight
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 1.35) * 255.0, 0, 255).astype(np.uint8)
        charcoal = cv2.LUT(dodge, lut)
        # Subtle warm paper tint
        paper = np.stack(
            [
                np.clip(charcoal.astype(np.float32) * 0.99, 0, 255),
                np.clip(charcoal.astype(np.float32) * 0.98, 0, 255),
                np.clip(charcoal.astype(np.float32) * 0.95, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        return paper

    if style_id == "studio_film_noir":
        # Rich red-weighted B&W conversion + cinema S-curve + radial vignette + fine silver grain
        r, g, b = rgb[:, :, 0].astype(np.float32), rgb[:, :, 1].astype(np.float32), rgb[:, :, 2].astype(np.float32)
        mono = 0.42 * r + 0.46 * g + 0.12 * b
        # S-curve contrast
        norm = np.clip(mono / 255.0, 0.0, 1.0)
        curved = 0.5 - 0.5 * np.cos(np.pi * np.clip((norm - 0.05) / 0.90, 0.0, 1.0))
        mono = (0.35 * norm + 0.65 * curved) * 255.0

        # Radial vignette
        h, w = mono.shape
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        dist2 = ((xx - cx) / (cx + 1e-6)) ** 2 + ((yy - cy) / (cy + 1e-6)) ** 2
        vignette = np.clip(1.0 - 0.32 * dist2, 0.48, 1.0)
        mono *= vignette

        # Deterministic subtle film grain
        rng = np.random.default_rng(42)
        grain = rng.normal(0.0, 5.5, size=mono.shape).astype(np.float32)
        mono = np.clip(mono + grain, 0, 255).astype(np.uint8)
        return np.stack([mono, mono, mono], axis=-1)

    raise ValueError(f"Unknown algorithmic style: {style_id}")


def _preserve_original_colors(original_rgb: np.ndarray, styled_rgb: np.ndarray) -> np.ndarray:
    """Apply luminance/texture from styled image while retaining original photo colors."""
    orig_lab = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2LAB)
    styl_lab = cv2.cvtColor(styled_rgb, cv2.COLOR_RGB2LAB)
    merged_lab = np.stack([styl_lab[:, :, 0], orig_lab[:, :, 1], orig_lab[:, :, 2]], axis=-1)
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)


def stylize_image_bytes(
    image_bytes: bytes,
    style_id: str,
    strength: float = 1.0,
    preserve_color: bool = False,
    max_dim: int = 640,
) -> tuple[bytes, dict[str, Any]]:
    if style_id not in STYLE_BY_ID:
        raise ValueError(f"Unknown style '{style_id}'.")

    style = STYLE_BY_ID[style_id]
    strength = float(np.clip(strength, 0.0, 1.0))
    max_dim = int(np.clip(max_dim, 320, 1600))

    t0 = time.perf_counter()
    img_hash = hashlib.sha256(image_bytes).hexdigest()[:16]
    cache_key = (img_hash, style_id, max_dim)

    cached_entry: tuple[np.ndarray, np.ndarray] | None = None
    with _cache_lock:
        if cache_key in _result_cache:
            _result_cache.move_to_end(cache_key)
            cached_entry = _result_cache[cache_key]

    if cached_entry is not None:
        work_rgb, raw_styled_rgb = cached_entry
        t_model = time.perf_counter()
        styled_rgb = raw_styled_rgb
    else:
        # Load and fix EXIF orientation
        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.array(img, dtype=np.uint8)

        work_rgb = _resize_to_max(rgb, max_dim)

        model = _get_loaded_model(style)
        t_model = time.perf_counter()

        with _inference_lock:
            if style.engine == "torch7":
                raw_styled_rgb = _run_torch7(model, work_rgb)
            elif style.engine == "onnx_fns":
                raw_styled_rgb = _run_onnx_fns(model, work_rgb)
            elif style.engine == "onnx_animegan":
                raw_styled_rgb = _run_onnx_animegan(model, work_rgb)
            elif style.engine == "algorithmic":
                raw_styled_rgb = _run_algorithmic(style.id, work_rgb)
            else:
                raise ValueError(f"Unsupported engine '{style.engine}'.")

        with _cache_lock:
            _result_cache[cache_key] = (work_rgb, raw_styled_rgb)
            _result_cache.move_to_end(cache_key)
            while len(_result_cache) > _MAX_RESULT_CACHE:
                _result_cache.popitem(last=False)

        styled_rgb = raw_styled_rgb

    if preserve_color:
        styled_rgb = _preserve_original_colors(work_rgb, styled_rgb)

    if strength < 0.999:
        styled_rgb = cv2.addWeighted(
            styled_rgb, strength, work_rgb, 1.0 - strength, 0.0
        )

    out_buf = io.BytesIO()
    Image.fromarray(styled_rgb).save(out_buf, format="PNG", compress_level=1)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    infer_ms = int((time.perf_counter() - t_model) * 1000)

    meta = {
        "style_id": style.id,
        "style_name": style.name,
        "width": int(styled_rgb.shape[1]),
        "height": int(styled_rgb.shape[0]),
        "elapsed_ms": elapsed_ms,
        "inference_ms": infer_ms,
    }
    return out_buf.getvalue(), meta
