from __future__ import annotations

"""Zero-dependency converter from Stanford Fast Neural Style (.t7) to ONNX.

Uses OpenCV's legacy Torch7 loader once to read layer weights, then serializes
an equivalent ONNX opset-13 graph directly via protobuf wire encoding so
inference runs through ONNX Runtime (fast ARM64 NEON / x86 AVX / CoreML)
instead of OpenCV's unaccelerated CPU DNN backend.
"""

import struct
from pathlib import Path

import cv2
import numpy as np


# ── Minimal ONNX Protobuf Wire Encoder ────────────────────────────────────────

def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _field_float(field_num: int, val: float) -> bytes:
    return _varint((field_num << 3) | 5) + struct.pack("<f", float(val))


def _field_bytes(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _field_str(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


# AttributeProto types
_ATTR_FLOAT = 1
_ATTR_INT = 2
_ATTR_STRING = 3
_ATTR_INTS = 7

# TensorProto data types
_TENSOR_FLOAT = 1
_TENSOR_INT64 = 7


def _attr_float(name: str, val: float) -> bytes:
    return _field_str(1, name) + _field_float(2, val) + _field_varint(20, _ATTR_FLOAT)


def _attr_int(name: str, val: int) -> bytes:
    return _field_str(1, name) + _field_varint(3, val) + _field_varint(20, _ATTR_INT)


def _attr_str(name: str, val: str) -> bytes:
    return _field_str(1, name) + _field_str(4, val) + _field_varint(20, _ATTR_STRING)


def _attr_ints(name: str, vals: list[int]) -> bytes:
    parts = [_field_str(1, name)]
    parts.extend(_field_varint(8, int(v)) for v in vals)
    parts.append(_field_varint(20, _ATTR_INTS))
    return b"".join(parts)


def _tensor(name: str, arr: np.ndarray) -> bytes:
    if arr.dtype == np.int64:
        dtype = _TENSOR_INT64
        raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
    else:
        dtype = _TENSOR_FLOAT
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()

    parts = [_field_varint(1, int(d)) for d in arr.shape]
    parts.append(_field_varint(2, dtype))
    parts.append(_field_str(8, name))
    parts.append(_field_bytes(9, raw))
    return b"".join(parts)


def _node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    attrs: list[bytes] | None = None,
    name: str = "",
) -> bytes:
    parts = [_field_str(1, inp) for inp in inputs]
    parts.extend(_field_str(2, out) for out in outputs)
    if name:
        parts.append(_field_str(3, name))
    parts.append(_field_str(4, op_type))
    if attrs:
        parts.extend(_field_bytes(5, a) for a in attrs)
    return b"".join(parts)


def _value_info_4d(name: str, elem_type: int, dims: list[int | str]) -> bytes:
    dim_msgs = []
    for d in dims:
        if isinstance(d, int):
            dim_msgs.append(_field_bytes(1, _field_varint(1, d)))
        else:
            dim_msgs.append(_field_bytes(1, _field_str(2, d)))
    tensor_shape = b"".join(dim_msgs)
    tensor_type = _field_varint(1, elem_type) + _field_bytes(2, tensor_shape)
    type_proto = _field_bytes(1, tensor_type)
    return _field_str(1, name) + _field_bytes(2, type_proto)


def _build_onnx_model(
    nodes: list[bytes],
    initializers: list[bytes],
    inputs: list[bytes],
    outputs: list[bytes],
    graph_name: str = "fast_neural_style",
    opset: int = 13,
) -> bytes:
    graph_parts = [_field_bytes(1, n) for n in nodes]
    graph_parts.append(_field_str(2, graph_name))
    graph_parts.extend(_field_bytes(5, init) for init in initializers)
    graph_parts.extend(_field_bytes(11, inp) for inp in inputs)
    graph_parts.extend(_field_bytes(12, out) for out in outputs)
    graph_bytes = b"".join(graph_parts)

    opset_import = _field_str(1, "") + _field_varint(2, opset)
    model_parts = [
        _field_varint(1, 7),  # ir_version = 7
        _field_str(2, "atelier-torch7-to-onnx"),
        _field_bytes(7, graph_bytes),
        _field_bytes(8, opset_import),
    ]
    return b"".join(model_parts)


# ── Torch7 Fast Neural Style Graph Extractor ──────────────────────────────────

def convert_torch7_to_onnx(t7_path: Path, onnx_path: Path) -> Path:
    """Convert a Stanford Fast Neural Style .t7 model (eccv16 or instance_norm) to .onnx."""
    net = cv2.dnn.readNetFromTorch(str(t7_path))
    layer_names = net.getLayerNames()

    # Collect ordered Conv/Deconv/Norm layers
    layers = [(n, net.getLayer(n)) for n in layer_names]
    is_instance_norm = any(l.type == "MVN" for _, l in layers)

    convs: list[tuple[str, cv2.dnn.Layer]] = []
    norms: list[tuple[str, cv2.dnn.Layer]] = []
    deconvs: list[tuple[str, cv2.dnn.Layer]] = []
    for n, l in layers:
        if l.type == "Convolution":
            convs.append((n, l))
        elif l.type == "BatchNorm":
            norms.append((n, l))
        elif l.type == "Deconvolution":
            deconvs.append((n, l))

    if len(convs) != 14 or len(deconvs) != 2 or len(norms) != 15:
        raise ValueError(
            f"Unexpected Torch7 topology in {t7_path.name}: "
            f"convs={len(convs)}, deconvs={len(deconvs)}, norms={len(norms)}"
        )

    nodes: list[bytes] = []
    inits: list[bytes] = []
    tensor_idx = 0

    def next_name(prefix: str) -> str:
        nonlocal tensor_idx
        tensor_idx += 1
        return f"{prefix}_{tensor_idx}"

    def add_init(name: str, arr: np.ndarray) -> str:
        inits.append(_tensor(name, arr))
        return name

    def add_norm(x: str, norm_layer: cv2.dnn.Layer, tag: str) -> str:
        mean = norm_layer.blobs[0].reshape(-1).astype(np.float32)
        var = norm_layer.blobs[1].reshape(-1).astype(np.float32)
        scale = norm_layer.blobs[2].reshape(-1).astype(np.float32)
        bias = norm_layer.blobs[3].reshape(-1).astype(np.float32)
        out = next_name(tag)
        if is_instance_norm:
            inv_std = 1.0 / np.sqrt(var + 1e-5)
            eff_scale = (scale * inv_std).astype(np.float32)
            eff_bias = (bias - mean * eff_scale).astype(np.float32)
            s_n = add_init(f"{tag}_s", eff_scale)
            b_n = add_init(f"{tag}_b", eff_bias)
            nodes.append(
                _node("InstanceNormalization", [x, s_n, b_n], [out], [_attr_float("epsilon", 1e-5)], tag)
            )
        else:
            s_n = add_init(f"{tag}_s", scale)
            b_n = add_init(f"{tag}_b", bias)
            m_n = add_init(f"{tag}_m", mean)
            v_n = add_init(f"{tag}_v", var)
            nodes.append(
                _node(
                    "BatchNormalization",
                    [x, s_n, b_n, m_n, v_n],
                    [out],
                    [_attr_float("epsilon", 1e-5)],
                    tag,
                )
            )
        return out

    def add_conv(x: str, conv_layer: cv2.dnn.Layer, stride: int, pad: int, tag: str) -> str:
        w = conv_layer.blobs[0].astype(np.float32)
        b = conv_layer.blobs[1].reshape(-1).astype(np.float32)
        w_n = add_init(f"{tag}_w", w)
        b_n = add_init(f"{tag}_b", b)
        out = next_name(tag)
        kh, kw = int(w.shape[2]), int(w.shape[3])
        attrs = [
            _attr_ints("kernel_shape", [kh, kw]),
            _attr_ints("strides", [stride, stride]),
            _attr_ints("pads", [pad, pad, pad, pad]),
        ]
        nodes.append(_node("Conv", [x, w_n, b_n], [out], attrs, tag))
        return out

    def add_deconv(x: str, deconv_layer: cv2.dnn.Layer, tag: str) -> str:
        w = deconv_layer.blobs[0].astype(np.float32)
        b = deconv_layer.blobs[1].reshape(-1).astype(np.float32)
        w_n = add_init(f"{tag}_w", w)
        b_n = add_init(f"{tag}_b", b)
        out = next_name(tag)
        attrs = [
            _attr_ints("kernel_shape", [3, 3]),
            _attr_ints("strides", [2, 2]),
            _attr_ints("pads", [1, 1, 1, 1]),
            _attr_ints("output_padding", [1, 1]),
        ]
        nodes.append(_node("ConvTranspose", [x, w_n, b_n], [out], attrs, tag))
        return out

    def add_relu(x: str, tag: str) -> str:
        out = next_name(tag)
        nodes.append(_node("Relu", [x], [out], name=tag))
        return out

    # 1. Reflection pad 40 on H, W
    pads_init = add_init("reflect_pads", np.array([0, 0, 40, 40, 0, 0, 40, 40], dtype=np.int64))
    x = next_name("pad")
    nodes.append(_node("Pad", ["input", pads_init], [x], [_attr_str("mode", "reflect")], "pad40"))

    # 2. Downsampling encoder (3 conv + norm + relu)
    norm_i = 0
    conv_i = 0
    for idx, (stride, pad) in enumerate([(1, 4), (2, 1), (2, 1)]):
        x = add_conv(x, convs[conv_i][1], stride=stride, pad=pad, tag=f"enc_conv{idx}")
        conv_i += 1
        x = add_norm(x, norms[norm_i][1], tag=f"enc_norm{idx}")
        norm_i += 1
        x = add_relu(x, tag=f"enc_relu{idx}")

    # 3. 5 residual blocks (each shrinks H, W by 4 via valid 3x3 convs + 2px center crop on skip)
    slice_starts = add_init("slice_starts", np.array([2, 2], dtype=np.int64))
    slice_ends = add_init("slice_ends", np.array([-2, -2], dtype=np.int64))
    slice_axes = add_init("slice_axes", np.array([2, 3], dtype=np.int64))

    for r in range(5):
        skip = x
        h = add_conv(x, convs[conv_i][1], stride=1, pad=0, tag=f"res{r}_conv1")
        conv_i += 1
        h = add_norm(h, norms[norm_i][1], tag=f"res{r}_norm1")
        norm_i += 1
        h = add_relu(h, tag=f"res{r}_relu1")

        h = add_conv(h, convs[conv_i][1], stride=1, pad=0, tag=f"res{r}_conv2")
        conv_i += 1
        h = add_norm(h, norms[norm_i][1], tag=f"res{r}_norm2")
        norm_i += 1

        cropped = next_name(f"res{r}_crop")
        nodes.append(
            _node("Slice", [skip, slice_starts, slice_ends, slice_axes], [cropped], name=f"res{r}_slice")
        )
        x = next_name(f"res{r}_add")
        nodes.append(_node("Add", [h, cropped], [x], name=f"res{r}_add"))

    # 4. Upsampling decoder (2 deconv + norm + relu)
    for idx in range(2):
        x = add_deconv(x, deconvs[idx][1], tag=f"dec_deconv{idx}")
        x = add_norm(x, norms[norm_i][1], tag=f"dec_norm{idx}")
        norm_i += 1
        x = add_relu(x, tag=f"dec_relu{idx}")

    # 5. Final 9x9 conv -> Tanh -> Mul(150.0)
    x = add_conv(x, convs[conv_i][1], stride=1, pad=4, tag="out_conv")
    t = next_name("out_tanh")
    nodes.append(_node("Tanh", [x], [t], name="out_tanh"))
    scale150 = add_init("scale_150", np.array([150.0], dtype=np.float32))
    nodes.append(_node("Mul", [t, scale150], ["output"], name="out_scale"))

    model_bytes = _build_onnx_model(
        nodes=nodes,
        initializers=inits,
        inputs=[_value_info_4d("input", _TENSOR_FLOAT, [1, 3, "height", "width"])],
        outputs=[_value_info_4d("output", _TENSOR_FLOAT, [1, 3, "out_height", "out_width"])],
        graph_name=t7_path.stem,
        opset=13,
    )

    tmp = onnx_path.with_suffix(".onnx.part")
    tmp.write_bytes(model_bytes)
    tmp.replace(onnx_path)
    return onnx_path
