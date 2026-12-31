"""Offline local-model verification and honest LLM execution planning."""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json
from .types import ExecutionBackend

@dataclass(frozen=True)
class LocalModelManifest:
    model_path: str
    sha256: str
    format: str = "unknown"
    tokenizer_path: str | None = None
    @classmethod
    def load(cls,manifest_path):
        raw=json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if not {"model_path","sha256"}.issubset(raw): raise ValueError("model manifest requires model_path and sha256")
        return cls(**{k:raw[k] for k in ("model_path","sha256","format","tokenizer_path") if k in raw})
    def verify(self,root="."):
        path=Path(root,self.model_path).resolve()
        if not path.is_file(): raise FileNotFoundError(f"local model artifact missing: {path}")
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
        if digest.hexdigest().lower()!=self.sha256.lower(): raise ValueError("local model SHA-256 mismatch")
        if self.tokenizer_path and not Path(root,self.tokenizer_path).exists(): raise FileNotFoundError("local tokenizer artifact missing")
        return path

@dataclass(frozen=True)
class LLMRuntimePlan:
    model_path: str
    tensor_backend: ExecutionBackend
    inference_engine: str
    network_allowed: bool
    note: str

def plan_llm_runtime(model,runtime_backend,root=".",network_allowed=False):
    """Verify local files and describe the execution boundary; does not load a model."""
    path=model.verify(root)
    if runtime_backend is ExecutionBackend.SIMULATED_CUDA:
        note="CUDA-shaped tensor operations run on CPU; this does not accelerate transformer inference as a GPU."
    elif runtime_backend is ExecutionBackend.CPU_FALLBACK:
        note="Inference must use a local CPU engine; no network access is required."
    else:
        note="Use the selected backend only if the separately pinned inference engine supports it."
    return LLMRuntimePlan(str(path),runtime_backend,"caller-supplied-local-engine",bool(network_allowed),note)
