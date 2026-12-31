import hashlib
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from simcuda import (
    SimCudaRuntime, ExecutionBackend, OutOfMemoryError, SpillStore,
    LocalModelManifest, plan_llm_runtime, decode_gif, grayscale,
    encode_gif, transform_frames,
)
from simcuda.integrations import nullmoth_status, display_driver_status


def test_simulated_device_is_not_physical():
    rt=SimCudaRuntime(backend="simulated",memory_limit_bytes=4096)
    report=rt.report()
    assert report.active_backend is ExecutionBackend.SIMULATED_CUDA
    assert report.device.is_physical is False and report.network_used is False


def test_supported_tensor_ops():
    rt=SimCudaRuntime(backend="simulated")
    a=rt.from_array([[1.,-2.],[3.,4.]])
    b=rt.from_array([[2.,1.],[0.,2.]])
    np.testing.assert_allclose(rt.add(a,b).to_numpy(),[[3,-1],[3,6]])
    np.testing.assert_allclose(rt.relu(a).to_numpy(),[[1,0],[3,4]])
    np.testing.assert_allclose(rt.matmul(a,b).to_numpy(),[[2,-3],[6,11]])
    np.testing.assert_allclose(rt.softmax(a).to_numpy().sum(axis=-1),[1.,1.])


def test_memory_budget_fails_closed():
    rt=SimCudaRuntime(backend="simulated",memory_limit_bytes=16)
    rt.allocate((4,),np.float32)
    with pytest.raises(OutOfMemoryError): rt.allocate((1,),np.float32)


def test_spill_restore_integrity(tmp_path):
    rt=SimCudaRuntime(backend="simulated")
    source=rt.from_array(np.arange(12,dtype=np.float32).reshape(3,4))
    store=SpillStore(tmp_path/"staging.bin")
    record=store.spill(source)
    assert record.backend is ExecutionBackend.NVME_STAGED
    np.testing.assert_array_equal(store.restore(record.tensor_id,rt).to_numpy(),source.to_numpy())


def test_local_model_manifest_hash(tmp_path):
    model=tmp_path/"tiny.gguf"; model.write_bytes(b"local model fixture")
    digest=hashlib.sha256(model.read_bytes()).hexdigest()
    manifest=LocalModelManifest("tiny.gguf",digest,"gguf")
    assert manifest.verify(tmp_path)==model
    plan=plan_llm_runtime(manifest,ExecutionBackend.SIMULATED_CUDA,tmp_path)
    assert "does not accelerate" in plan.note
    with pytest.raises(ValueError): LocalModelManifest("tiny.gguf","0"*64,"gguf").verify(tmp_path)


def test_adapters_are_read_only():
    a=nullmoth_status(ExecutionBackend.SIMULATED_CUDA)
    b=display_driver_status(ExecutionBackend.SIMULATED_CUDA)
    assert not a.writes_external_state and not b.writes_external_state
    assert "not a CUDA device" in b.note


def _gif_fixture():
    frames = [
        Image.new("RGBA", (4, 3), (255, 0, 0, 255)),
        Image.new("RGBA", (4, 3), (0, 255, 0, 255)),
        Image.new("RGBA", (4, 3), (0, 0, 255, 255)),
    ]
    buffer = BytesIO()
    frames[0].save(
        buffer, format="GIF", save_all=True, append_images=frames[1:],
        duration=[80, 120, 160], loop=2, disposal=2,
    )
    return buffer.getvalue()


def test_gif_decode_process_encode_round_trip(tmp_path):
    original = decode_gif(_gif_fixture())
    assert (original.width, original.height, original.frame_count) == (4, 3, 3)
    assert original.loop == 2
    assert [f.duration_ms for f in original.frames] == [80, 120, 160]

    processed = grayscale(original)
    for frame in processed.frames:
        rgb = frame.pixels[..., :3]
        assert np.array_equal(rgb[..., 0], rgb[..., 1])
        assert np.array_equal(rgb[..., 1], rgb[..., 2])
    assert [f.duration_ms for f in processed.frames] == [80, 120, 160]

    output_path = tmp_path / "processed.gif"
    payload = encode_gif(processed, output_path)
    assert output_path.read_bytes() == payload
    decoded_again = decode_gif(payload)
    assert decoded_again.frame_count == 3
    assert decoded_again.loop == 2
    assert [f.duration_ms for f in decoded_again.frames] == [80, 120, 160]


def test_gif_limits_and_invalid_input_fail_closed():
    payload = _gif_fixture()
    with pytest.raises(ValueError, match="frame limit"):
        decode_gif(payload, max_frames=2)
    with pytest.raises(ValueError, match="pixel limit"):
        decode_gif(payload, max_pixels=4)
    with pytest.raises(ValueError, match="not a GIF"):
        decode_gif(b"not an image")


def test_frame_transform_rejects_wrong_shape_or_dtype():
    animation = decode_gif(_gif_fixture())
    with pytest.raises(ValueError, match="uint8 RGBA"):
        transform_frames(animation, lambda frame: frame.astype(np.float32))
    with pytest.raises(ValueError, match="original size"):
        transform_frames(animation, lambda frame: frame[:-1])
