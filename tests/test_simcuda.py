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



def test_tensor_release_invalidates_handles_and_restores_budget():
    rt = SimCudaRuntime(backend="simulated", memory_limit_bytes=16)
    tensor = rt.allocate((4,), np.float32)
    assert rt.report().allocated_bytes == 16
    rt.release(tensor)
    assert rt.report().allocated_bytes == 0
    with pytest.raises(RuntimeError, match="released"):
        tensor.to_numpy()
    with pytest.raises(RuntimeError, match="released"):
        rt.relu(tensor)
    replacement = rt.allocate((4,), np.float32)
    np.testing.assert_array_equal(replacement.to_numpy(), np.zeros(4, dtype=np.float32))


def test_tensor_release_cannot_be_repeated():
    rt = SimCudaRuntime(backend="simulated")
    tensor = rt.allocate((2,), np.float32)
    rt.release(tensor)
    with pytest.raises(RuntimeError, match="released"):
        rt.release(tensor)
    assert rt.report().allocated_bytes == 0


def test_tensor_shape_validation_and_add_shape_mismatch():
    rt = SimCudaRuntime(backend="simulated")
    with pytest.raises(ValueError):
        rt.allocate((2, -1))
    with pytest.raises(ValueError):
        rt.allocate((2.5, 3))
    left = rt.from_array(np.ones((2, 3), dtype=np.float32))
    right = rt.from_array(np.ones((3, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="identical shapes"):
        rt.add(left, right)


def test_spill_store_persists_index_across_instances(tmp_path):
    rt = SimCudaRuntime(backend="simulated")
    source = rt.from_array(np.arange(6, dtype=np.int16).reshape(2, 3))
    data_path = tmp_path / "stage.bin"
    first = SpillStore(data_path, max_bytes=128)
    record = first.spill(source)
    first.close()
    recovered = SpillStore(data_path, max_bytes=128)
    restored = recovered.restore(record.tensor_id, rt)
    np.testing.assert_array_equal(restored.to_numpy(), source.to_numpy())
    recovered.close()


def test_spill_quota_and_cleanup_reclaim_space(tmp_path):
    rt = SimCudaRuntime(backend="simulated")
    source = rt.from_array(np.arange(8, dtype=np.uint8))
    store = SpillStore(tmp_path / "bounded.bin", max_bytes=8)
    record = store.spill(source)
    with pytest.raises(IOError, match="quota"):
        store.spill(source)
    store.cleanup(record.tensor_id)
    assert (tmp_path / "bounded.bin").exists() or list(tmp_path.glob("bounded.bin.*.data"))
    next_record = store.spill(source)
    assert next_record.nbytes == 8
    store.close()


def test_spill_corruption_fails_closed(tmp_path):
    rt = SimCudaRuntime(backend="simulated")
    source = rt.from_array(np.arange(4, dtype=np.uint8))
    path = tmp_path / "corrupt.bin"
    store = SpillStore(path)
    record = store.spill(source)
    with store._data_path.open("r+b") as stream:
        stream.seek(0)
        stream.write(b"FAIL")
        stream.flush()
    with pytest.raises(IOError, match="integrity"):
        store.restore(record.tensor_id, rt)


def test_model_manifest_verifies_tokenizer_and_blocks_path_escape(tmp_path):
    import hashlib

    model = tmp_path / "model.gguf"
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text('{"vocab":{}}', encoding="utf-8")
    model.write_bytes(b"gguf fixture")
    tokenizer_digest = hashlib.sha256()
    tokenizer_digest.update(b"tokenizer.json")
    tokenizer_digest.update(bytes([0]))
    tokenizer_digest.update((tokenizer / "tokenizer.json").read_bytes())
    manifest = LocalModelManifest(
        "model.gguf", hashlib.sha256(model.read_bytes()).hexdigest(), "gguf",
        "tokenizer", tokenizer_digest.hexdigest(),
    )
    assert manifest.verify(tmp_path) == model
    escaped = LocalModelManifest("../outside.gguf", "0" * 64, "gguf")
    with pytest.raises(ValueError, match="escapes"):
        escaped.verify(tmp_path)


def test_local_inference_only_reports_success_after_engine_returns(tmp_path):
    from simcuda.llm import execute_local_inference

    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"local fixture")
    manifest = LocalModelManifest(
        "tiny.gguf", hashlib.sha256(model.read_bytes()).hexdigest(), "gguf"
    )

    class FakeEngine:
        name = "test-engine"
        backend = ExecutionBackend.CPU_FALLBACK

        def __init__(self):
            self.loaded = False

        def load_model(self, model_path, checked_manifest, root):
            assert model_path == model
            assert checked_manifest is manifest
            self.loaded = True

        def infer(self, prompt):
            assert self.loaded
            return "fixture response"

    result = execute_local_inference(manifest, FakeEngine(), "hello", tmp_path)
    assert result.executed is True
    assert result.backend is ExecutionBackend.CPU_FALLBACK
    assert result.output == "fixture response"
    assert result.engine == "test-engine"


def test_llm_planner_rejects_network_and_staged_backend(tmp_path):
    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"local fixture")
    manifest = LocalModelManifest(
        "tiny.gguf", hashlib.sha256(model.read_bytes()).hexdigest(), "gguf"
    )
    with pytest.raises(ValueError, match="network"):
        plan_llm_runtime(manifest, ExecutionBackend.CPU_FALLBACK, tmp_path, network_allowed=True)
    with pytest.raises(ValueError, match="runtime_backend"):
        plan_llm_runtime(manifest, ExecutionBackend.NVME_STAGED, tmp_path)



def test_gif_transparency_is_preserved_as_binary_alpha():
    from simcuda.media import GifAnimation, GifFrame

    pixels = np.zeros((2, 2, 4), dtype=np.uint8)
    pixels[:, :, :3] = (20, 100, 200)
    pixels[:, :, 3] = 255
    pixels[0, 0, 3] = 0
    animation = GifAnimation(2, 2, (GifFrame(pixels, 100),), loop=0)
    decoded = decode_gif(encode_gif(animation))
    assert decoded.frames[0].pixels[0, 0, 3] == 0
    assert decoded.frames[0].pixels[1, 1, 3] == 255


def test_auto_backend_falls_back_to_simulation_without_cupy(monkeypatch):
    monkeypatch.setattr("simcuda.runtime.importlib.util.find_spec", lambda name: None)
    runtime = SimCudaRuntime(backend="auto")
    assert runtime.backend is ExecutionBackend.SIMULATED_CUDA
    assert "physical CUDA unavailable" in runtime.report().fallback_reason
    assert runtime.operation_log()[0].operation == "backend_fallback"
    with pytest.raises(RuntimeError, match="REAL_CUDA requested"):
        SimCudaRuntime(backend="cuda")


def test_offline_model_validation_does_not_open_network(tmp_path, monkeypatch):
    import socket

    model = tmp_path / "offline.gguf"
    model.write_bytes(b"offline fixture")
    manifest = LocalModelManifest(
        "offline.gguf", hashlib.sha256(model.read_bytes()).hexdigest(), "gguf"
    )

    def blocked_connect(*args, **kwargs):
        raise AssertionError("unexpected network connection attempt")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    plan = plan_llm_runtime(manifest, ExecutionBackend.CPU_FALLBACK, tmp_path)
    assert plan.network_allowed is False


def test_missing_model_and_invalid_manifest_fail_closed(tmp_path):
    missing = LocalModelManifest("missing.gguf", "0" * 64, "gguf")
    with pytest.raises(FileNotFoundError):
        missing.verify(tmp_path)
    with pytest.raises(ValueError, match="64 hexadecimal"):
        LocalModelManifest("missing.gguf", "not-a-hash", "gguf").verify(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"model_path": "x.gguf", "sha256": "0", "unexpected": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown model manifest fields"):
        LocalModelManifest.load(manifest_path)


def test_missing_llama_cpp_dependency_is_reported_without_loading(monkeypatch, tmp_path):
    import builtins
    from simcuda.llm import LlamaCppEngine

    model = tmp_path / "tiny.gguf"
    model.write_bytes(b"fixture")
    manifest = LocalModelManifest(
        "tiny.gguf", hashlib.sha256(model.read_bytes()).hexdigest(), "gguf"
    )
    original_import = builtins.__import__

    def import_without_llama(name, *args, **kwargs):
        if name == "llama_cpp":
            raise ImportError("simulated missing optional dependency")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_llama)
    with pytest.raises(RuntimeError, match="not installed"):
        from simcuda.llm import execute_local_inference
        execute_local_inference(manifest, LlamaCppEngine(), "hello", tmp_path)


def test_legacy_spill_manifest_export_is_retained(tmp_path):
    rt = SimCudaRuntime(backend="simulated")
    tensor = rt.from_array(np.arange(3, dtype=np.float32))
    store = SpillStore(tmp_path / "compat.bin")
    record = store.spill(tensor)
    output = tmp_path / "legacy-index.json"
    store.write_manifest(output)
    import json
    snapshot = json.loads(output.read_text(encoding="utf-8"))
    assert record.tensor_id in snapshot


def test_explicit_model_inventory_reports_verified_and_invalid_manifests(tmp_path):
    import json
    from simcuda import inventory_local_models

    model = tmp_path / "known.gguf"
    model.write_bytes(b"known local fixture")
    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps({
            "model_path": "known.gguf",
            "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
            "format": "gguf",
        }),
        encoding="utf-8",
    )
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"model_path":"absent.gguf","sha256":"' + "0" * 64 + '","format":"gguf"}', encoding="utf-8")
    entries = inventory_local_models([valid, invalid], root=tmp_path)
    assert entries[0].verified is True
    assert entries[1].verified is False
    assert "FileNotFoundError" in entries[1].error
