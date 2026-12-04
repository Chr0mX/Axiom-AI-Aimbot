import numpy as np
import pytest

from core import gpu_preprocess as g


def test_provider_and_dtype_decisions():
    assert g.provider_supports_gpu_preprocess("TensorrtExecutionProvider")
    assert g.provider_supports_gpu_preprocess("CUDAExecutionProvider")
    assert not g.provider_supports_gpu_preprocess("DmlExecutionProvider")
    assert not g.provider_supports_gpu_preprocess("CPUExecutionProvider") and not g.provider_supports_gpu_preprocess("")
    assert g.dtype_for_input_type("tensor(float16)") == "float16"
    assert g.dtype_for_input_type("tensor(float)") == "float32" and g.dtype_for_input_type(None) == "float32"


def test_decide_and_retry_semantics():
    class C:
        gpu_preprocess_enabled = True
    state = {"failed": False}
    assert g.gpu_pre_decide(C, True, state) is True
    assert g.gpu_pre_decide(C, False, state) is False            # no IO binding -> CPU path
    state["failed"] = True
    assert g.gpu_pre_decide(C, True, state) is False             # sticky after a failure
    C.gpu_preprocess_enabled = False
    assert g.gpu_pre_decide(C, True, state) is False and state["failed"] is False   # off clears it
    C.gpu_preprocess_enabled = True
    assert g.gpu_pre_decide(C, True, state) is True              # on again retries


def test_tensor_spatial_size_ndarray_and_ortvalue_like():
    assert g.tensor_spatial_size(np.zeros((1, 3, 640, 640), np.float32)) == 640

    class FakeOrt:
        def shape(self):
            return [1, 3, 320, 320]
    assert g.tensor_spatial_size(FakeOrt()) == 320


def test_model_bytes_are_deterministic_and_validated():
    assert g.build_preprocess_model("float32") == g.build_preprocess_model("float32")
    assert g.build_preprocess_model("float16") != g.build_preprocess_model("float32")
    with pytest.raises(ValueError):
        g.build_preprocess_model("int8")


def test_varint_and_known_bytes():
    assert g._varint(0) == b"\x00" and g._varint(300) == b"\xac\x02" and g._varint(1) == b"\x01"
    assert len(g._varint(-1)) == 10                               # negative int64 encodes as 10 bytes


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("channels", [3, 4])
def test_graph_matches_cv2_blob_on_cpu_provider(dtype, channels):
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    pre = g.GpuPreprocessor(out_dtype=dtype, device="cpu")
    rng = np.random.default_rng(1)
    frame = rng.integers(0, 256, (48, 64, channels), dtype=np.uint8)
    out = pre.run(frame).numpy()
    assert out.shape == (1, 3, 48, 64) and str(out.dtype) == dtype
    ref = cv2.dnn.blobFromImage(np.ascontiguousarray(frame[:, :, :3]), 1 / 255.0, (64, 48), swapRB=True, crop=False)
    tol = 0.0 if dtype == "float32" else 1e-3
    assert np.abs(out.astype(np.float32) - ref).max() <= tol
    assert np.array_equal(out, g.cpu_reference(frame, dtype))


def test_run_failure_disables_instead_of_raising():
    pytest.importorskip("onnxruntime")
    pre = g.GpuPreprocessor(device="cpu")
    assert pre.run(np.zeros((8, 8), np.uint8)) is None            # wrong rank
    assert pre.available is False and pre.run(np.zeros((8, 8, 3), np.uint8)) is None


def test_prepare_frame_u8_matches_preprocess_geometry():
    cv2 = pytest.importorskip("cv2")
    from core.inference import prepare_frame_u8, preprocess_image
    exact = np.zeros((64, 64, 4), np.uint8)
    out, s, px, py = prepare_frame_u8(exact, 64)
    assert out is exact and (s, px, py) == (1.0, 0, 0)
    sq = np.random.default_rng(0).integers(0, 255, (100, 100, 4), dtype=np.uint8)
    o2, s2, px2, py2 = prepare_frame_u8(sq, 64, fast_resize=True)
    assert o2.shape == (64, 64, 4) and (px2, py2) == (0, 0)
    wide = np.random.default_rng(0).integers(0, 255, (60, 120, 4), dtype=np.uint8)
    o3, s3, px3, py3 = prepare_frame_u8(wide, 64)
    blob, bs, bpx, bpy = preprocess_image(wide, 64)
    assert (s3, px3, py3) == (bs, bpx, bpy) and o3.shape == (64, 64, 3)
    ref = cv2.dnn.blobFromImage(o3, 1 / 255.0, (64, 64), swapRB=True, crop=False)
    assert np.array_equal(ref.astype(np.float32), blob)
