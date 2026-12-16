"""GPU preprocessing: a tiny separate ONNX model turns the captured uint8 frame into the main model's input tensor.

CPU preprocessing (``cv2.dnn.blobFromImage``: BGR->RGB, /255, HWC->CHW, float32) cost ~3 ms per frame in the first
real Pipeline Timing reports and uploads 4x more data than the raw frame. Here the uint8 BGR(A) frame is uploaded as
is and the same maths runs on the GPU::

    frame uint8 [1,H,W,C] -> Gather(axis 3, [2,1,0])  (BGR(A) -> RGB; the alpha channel is simply dropped)
                          -> Cast float32 -> Mul 1/255 -> Transpose [0,3,1,2]  (-> Cast float16 when the model wants it)

The output stays on the device and is bound straight to the main session (``bind_ortvalue_input``), so the main
model, its TensorRT engine cache and the Convert tab are untouched (nothing to rebuild). The graph is encoded here
with a minimal protobuf writer because the ``onnx`` package is not part of the vendored environment.

Never raises into the frame loop: ``GpuPreprocessor.run`` returns ``None`` after a failure and ``available`` turns
False so the caller keeps using the CPU path.
"""
from __future__ import annotations

import logging
import struct
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── minimal protobuf writer (only what an ONNX ModelProto of this shape needs) ──────────────────────────────────


def _varint(n: int) -> bytes:
    if n < 0:
        n += 1 << 64
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _f_varint(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _f_bytes(field: int, data: bytes) -> bytes:
    return _key(field, 2) + _varint(len(data)) + data


def _f_str(field: int, s: str) -> bytes:
    return _f_bytes(field, s.encode("utf-8"))


# ONNX TensorProto.DataType
_FLOAT, _UINT8, _INT64, _FLOAT16 = 1, 2, 7, 10


def _tensor(name: str, dims: list, data_type: int, raw: bytes) -> bytes:
    body = b"".join(_f_varint(1, d) for d in dims) + _f_varint(2, data_type) + _f_str(8, name) + _f_bytes(9, raw)
    return body


def _attr_int(name: str, value: int) -> bytes:
    return _f_str(1, name) + _f_varint(3, value) + _f_varint(20, 2)          # type INT


def _attr_ints(name: str, values: list) -> bytes:
    return _f_str(1, name) + b"".join(_f_varint(8, v) for v in values) + _f_varint(20, 7)   # type INTS


def _node(op: str, inputs: list, outputs: list, attrs: list = ()) -> bytes:
    body = b"".join(_f_str(1, i) for i in inputs) + b"".join(_f_str(2, o) for o in outputs)
    body += _f_str(3, op.lower() + "_" + outputs[0]) + _f_str(4, op)
    body += b"".join(_f_bytes(5, a) for a in attrs)
    return body


def _value_info(name: str, elem_type: int, dims: list) -> bytes:
    dim_msgs = b""
    for d in dims:
        dim = _f_varint(1, d) if isinstance(d, int) else _f_str(2, d)
        dim_msgs += _f_bytes(1, dim)
    tensor_type = _f_varint(1, elem_type) + _f_bytes(2, dim_msgs)
    return _f_str(1, name) + _f_bytes(2, _f_bytes(1, tensor_type))


def build_preprocess_model(out_dtype: str = "float32") -> bytes:
    """Serialized ONNX model ``frame`` (uint8 NHWC, 3 or 4 channels) -> ``tensor`` (float NCHW RGB / 255)."""
    if out_dtype not in ("float32", "float16"):
        raise ValueError(f"unsupported dtype {out_dtype!r}")
    half = out_dtype == "float16"
    nodes = [
        _node("Gather", ["frame", "rgb_idx"], ["rgb_u8"], [_attr_int("axis", 3)]),
        _node("Cast", ["rgb_u8"], ["rgb_f"], [_attr_int("to", _FLOAT)]),
        _node("Mul", ["rgb_f", "scale"], ["scaled"]),
        _node("Transpose", ["scaled"], ["chw_f"] if half else ["tensor"], [_attr_ints("perm", [0, 3, 1, 2])]),
    ]
    if half:
        nodes.append(_node("Cast", ["chw_f"], ["tensor"], [_attr_int("to", _FLOAT16)]))
    initializers = [
        _tensor("rgb_idx", [3], _INT64, struct.pack("<3q", 2, 1, 0)),
        _tensor("scale", [], _FLOAT, struct.pack("<f", 1.0 / 255.0)),
    ]
    graph = b"".join(_f_bytes(1, n) for n in nodes)
    graph += _f_str(2, "axiom_gpu_preprocess")
    graph += b"".join(_f_bytes(5, i) for i in initializers)
    graph += _f_bytes(11, _value_info("frame", _UINT8, [1, "H", "W", "C"]))
    graph += _f_bytes(12, _value_info("tensor", _FLOAT16 if half else _FLOAT, [1, 3, "H", "W"]))
    opset = _f_str(1, "") + _f_varint(2, 13)
    model = _f_varint(1, 8) + _f_str(2, "axiom") + _f_bytes(7, graph) + _f_bytes(8, opset)
    return model


# ── decisions that don't need onnxruntime (pure, unit-tested) ────────────────────────────────────────────────────


def provider_supports_gpu_preprocess(provider_name: str) -> bool:
    """Only the CUDA / TensorRT execution providers keep the output on a device the main session can read."""
    p = str(provider_name or "")
    return "Tensorrt" in p or "CUDA" in p


def dtype_for_input_type(ort_type: str) -> str:
    """``tensor(float16)`` -> float16, everything else float32."""
    return "float16" if "float16" in str(ort_type or "") else "float32"


def tensor_spatial_size(t) -> int:
    """H of an NCHW tensor: a CPU ndarray or an OrtValue (``shape()`` is a method there)."""
    return int(t.shape[2]) if isinstance(t, np.ndarray) else int(t.shape()[2])


def gpu_pre_decide(config, has_io_binding: bool, state: dict) -> bool:
    """Whether this frame should try the GPU path. Switching the setting off clears a previous failure, so
    off/on retries; without IO binding on the main session the device tensor could not be handed over."""
    if not getattr(config, "gpu_preprocess_enabled", False):
        state["failed"] = False
        return False
    return bool(has_io_binding) and not state.get("failed", False)


def cpu_reference(frame: np.ndarray, out_dtype: str = "float32") -> np.ndarray:
    """What the graph computes, in numpy (used by tests and as documentation)."""
    rgb = frame[..., [2, 1, 0]].astype(np.float32) * np.float32(1.0 / 255.0)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]).astype(out_dtype)


class GpuPreprocessor:
    """Owns the preprocessing session. ``device='cuda'`` for the real thing; ``'cpu'`` exists for tests."""

    def __init__(self, out_dtype: str = "float32", device: str = "cuda", device_id: int = 0) -> None:
        import onnxruntime as ort
        self.out_dtype = out_dtype
        self.device = device
        self.device_id = device_id
        self.available = False
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        if device == "cuda":
            providers = [("CUDAExecutionProvider", {"device_id": device_id}), "CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self._ort = ort
        self._sess = ort.InferenceSession(build_preprocess_model(out_dtype), sess_options=so, providers=providers)
        if device == "cuda" and "CUDAExecutionProvider" not in self._sess.get_providers():
            raise RuntimeError("CUDAExecutionProvider is not active for the preprocessing session")
        self.available = True

    def run(self, frame: np.ndarray):
        """uint8 HxWxC frame -> OrtValue [1,3,H,W] on the device, or None after a failure."""
        if not self.available:
            return None
        try:
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] not in (3, 4):
                raise ValueError(f"unsupported frame {frame.shape} {frame.dtype}")
            arr = np.ascontiguousarray(frame)[None]
            iob = self._sess.io_binding()
            iob.bind_cpu_input("frame", arr)
            iob.bind_output("tensor", self.device, self.device_id)
            self._sess.run_with_iobinding(iob)
            return iob.get_outputs()[0]
        except Exception:
            self.available = False
            from .logging_config import log_throttled
            log_throttled(logger, "gpu_preprocess.run", logging.WARNING,
                          "[GPU preprocess] failed, falling back to CPU preprocessing", exc_info=True)
            return None


def create_preprocessor(session) -> Optional[GpuPreprocessor]:
    """Preprocessor for the main ORT session, or None when unsupported (wrong provider, no CUDA, any error)."""
    try:
        providers = session.get_providers()
        if not any(provider_supports_gpu_preprocess(p) for p in providers):
            return None
        out_dtype = dtype_for_input_type(session.get_inputs()[0].type)
        return GpuPreprocessor(out_dtype=out_dtype, device="cuda")
    except Exception:
        logger.warning("[GPU preprocess] unavailable: %s", "could not create the preprocessing session", exc_info=True)
        return None
