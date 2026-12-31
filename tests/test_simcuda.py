import hashlib
import numpy as np
import pytest
from simcuda import SimCudaRuntime, ExecutionBackend, OutOfMemoryError, SpillStore, LocalModelManifest, plan_llm_runtime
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
