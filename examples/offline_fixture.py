"""Minimal offline fixture example: validates a local artifact without downloading a model.

This deliberately demonstrates planning and validation only. The fixture bytes are
not a runnable language model, so no inference is claimed.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from simcuda import ExecutionBackend, LocalModelManifest, SimCudaRuntime, plan_llm_runtime


def main():
    with TemporaryDirectory(prefix="simcuda-offline-") as temporary:
        root = Path(temporary)
        fixture = root / "fixture.gguf"
        fixture.write_bytes(b"SIMCUDA LOCAL TEST FIXTURE - NOT A REAL MODEL")
        manifest = LocalModelManifest(
            model_path=fixture.name,
            sha256=sha256(fixture.read_bytes()).hexdigest(),
            format="gguf",
        )
        runtime = SimCudaRuntime(backend="simulated")
        plan = plan_llm_runtime(manifest, runtime.backend, root=root)
        print(f"artifact verified: {plan.model_path}")
        print(f"tensor backend: {plan.tensor_backend.value}")
        print(f"network allowed: {plan.network_allowed}")
        print(plan.note)
        assert runtime.report().active_backend is ExecutionBackend.SIMULATED_CUDA


if __name__ == "__main__":
    main()
