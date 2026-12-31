"""Strict local artifact verification and an explicit offline inference-engine boundary."""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
import hashlib
import json
import re

from .types import ExecutionBackend

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SUPPORTED_FORMATS = {"gguf", "safetensors"}


def _safe_artifact(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("artifact paths must be non-empty strings")
    unresolved = root / relative
    current = root
    for part in unresolved.relative_to(root).parts if not unresolved.is_absolute() else ():
        current = current / part
        if current.is_symlink():
            raise ValueError("symbolic-link model artifacts are not accepted")
    candidate = unresolved.resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("artifact path escapes the configured model root") from exc
    if candidate.is_symlink():
        raise ValueError("symbolic-link model artifacts are not accepted")
    return candidate


def _hash_artifact(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    if path.is_dir():
        entries = list(path.rglob("*"))
        if any(item.is_symlink() for item in entries):
            raise ValueError("symbolic links inside artifact directories are not accepted")
        files = sorted(p for p in entries if p.is_file())
        if not files:
            raise ValueError(f"artifact directory is empty: {path}")
        for item in files:
            if item.is_symlink():
                raise ValueError("symbolic links inside artifact directories are not accepted")
            digest.update(item.relative_to(path).as_posix().encode("utf-8"))
            digest.update(b"\0")
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()
    raise FileNotFoundError(f"local model artifact missing: {path}")


@dataclass(frozen=True)
class LocalModelManifest:
    model_path: str
    sha256: str
    format: str = "unknown"
    tokenizer_path: str | None = None
    tokenizer_sha256: str | None = None
    config_path: str | None = None
    config_sha256: str | None = None

    @classmethod
    def load(cls, manifest_path):
        raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("model manifest must be a JSON object")
        allowed = {"model_path", "sha256", "format", "tokenizer_path",
                   "tokenizer_sha256", "config_path", "config_sha256"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown model manifest fields: {', '.join(sorted(unknown))}")
        required = {"model_path", "sha256"}
        if not required.issubset(raw):
            raise ValueError("model manifest requires model_path and sha256")
        return cls(**raw)

    def verify(self, root="."):
        root_path = Path(root).resolve()
        if not _SHA256_RE.fullmatch(self.sha256 or ""):
            raise ValueError("model SHA-256 must contain exactly 64 hexadecimal characters")
        model = _safe_artifact(root_path, self.model_path)
        if not model.is_file():
            raise FileNotFoundError(f"local model artifact missing: {model}")
        if _hash_artifact(model).lower() != self.sha256.lower():
            raise ValueError("local model SHA-256 mismatch")

        if not isinstance(self.format, str) or self.format.lower() not in _SUPPORTED_FORMATS:
            raise ValueError("model format must be gguf or safetensors")
        if self.format.lower() == "gguf" and model.suffix.lower() != ".gguf":
            raise ValueError("GGUF manifest must reference a .gguf model file")
        if self.format.lower() == "safetensors":
            valid_file = model.is_file() and model.suffix.lower() == ".safetensors"
            valid_directory = model.is_dir() and any(model.glob("*.safetensors"))
            if not (valid_file or valid_directory):
                raise ValueError("safetensors manifest must reference a .safetensors file or shard directory")

        optional = (
            ("tokenizer_path", self.tokenizer_path, self.tokenizer_sha256),
            ("config_path", self.config_path, self.config_sha256),
        )
        for label, relative, expected in optional:
            if relative is None and expected is None:
                continue
            if relative is None or expected is None or not _SHA256_RE.fullmatch(expected or ""):
                raise ValueError(f"{label} requires a path and a valid SHA-256 digest")
            artifact = _safe_artifact(root_path, relative)
            if _hash_artifact(artifact).lower() != expected.lower():
                raise ValueError(f"{label} SHA-256 mismatch")
        return model


@dataclass(frozen=True)
class LLMRuntimePlan:
    model_path: str
    tensor_backend: ExecutionBackend
    inference_engine: str
    network_allowed: bool
    note: str


def plan_llm_runtime(model, runtime_backend, root=".", network_allowed=False):
    """Validate local artifacts and report a plan; this function never loads or infers."""
    if network_allowed:
        raise ValueError("offline model planning does not permit network access")
    if not isinstance(runtime_backend, ExecutionBackend) or runtime_backend is ExecutionBackend.NVME_STAGED:
        raise ValueError("runtime_backend must be REAL_CUDA, SIMULATED_CUDA, or CPU_FALLBACK")
    path = model.verify(root)
    if runtime_backend is ExecutionBackend.SIMULATED_CUDA:
        note = "CUDA-shaped tensor operations run on CPU; this does not accelerate transformer inference."
    elif runtime_backend is ExecutionBackend.CPU_FALLBACK:
        note = "A separately installed local CPU inference engine must execute inference."
    else:
        note = "A separately installed inference engine must independently support the physical CUDA device."
    return LLMRuntimePlan(str(path), runtime_backend, "caller-supplied-local-engine", False, note)


@runtime_checkable
class LocalInferenceEngine(Protocol):
    """Adapter contract. Implementations must load only the supplied local artifact."""

    name: str
    backend: ExecutionBackend

    def load_model(self, model_path: Path, manifest: LocalModelManifest, root: Path) -> None: ...
    def infer(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class LocalInferenceResult:
    executed: bool
    backend: ExecutionBackend
    engine: str
    model_path: str
    output: str


class LlamaCppEngine:
    """Optional llama-cpp-python adapter for local GGUF files; never downloads models."""

    name = "llama-cpp-python"
    backend = ExecutionBackend.CPU_FALLBACK

    def __init__(self, *, n_ctx=2048, max_tokens=256):
        if n_ctx < 1 or max_tokens < 1:
            raise ValueError("n_ctx and max_tokens must be positive")
        self.n_ctx = int(n_ctx)
        self.max_tokens = int(max_tokens)
        self._model = None

    def load_model(self, model_path: Path, manifest: LocalModelManifest, root: Path) -> None:
        if manifest.format.lower() != "gguf":
            raise ValueError("LlamaCppEngine supports GGUF models only")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise RuntimeError("llama-cpp-python is not installed; no model was loaded") from exc
        self._model = Llama(model_path=str(model_path), n_ctx=self.n_ctx, n_gpu_layers=0, verbose=False)

    def infer(self, prompt: str) -> str:
        if self._model is None:
            raise RuntimeError("inference engine has not loaded a verified model")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        result = self._model(prompt, max_tokens=self.max_tokens)
        return str(result["choices"][0]["text"])


def execute_local_inference(manifest, engine: LocalInferenceEngine, prompt: str, root="."):
    """Verify artifacts, load through an explicit adapter, and return only actual inference output."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    model_path = manifest.verify(root)
    if not isinstance(engine, LocalInferenceEngine):
        raise TypeError("engine must implement name, load_model, and infer")
    engine.load_model(model_path, manifest, Path(root).resolve())
    if engine.backend not in (ExecutionBackend.REAL_CUDA, ExecutionBackend.CPU_FALLBACK):
        raise ValueError("inference engine must report REAL_CUDA or CPU_FALLBACK")
    output = engine.infer(prompt)
    if not isinstance(output, str):
        raise TypeError("inference engine must return text")
    return LocalInferenceResult(True, engine.backend, engine.name, str(model_path), output)


class TransformersSafetensorsEngine:
    """Optional local-only Transformers adapter for safetensors model directories."""

    name = "transformers-safetensors"
    backend = ExecutionBackend.CPU_FALLBACK

    def __init__(self, *, max_new_tokens=128):
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.max_new_tokens = int(max_new_tokens)
        self._model = None
        self._tokenizer = None
        self._torch = None

    def load_model(self, model_path: Path, manifest: LocalModelManifest, root: Path) -> None:
        if manifest.format.lower() != "safetensors" or not model_path.is_dir():
            raise ValueError("TransformersSafetensorsEngine requires a safetensors model directory")
        tokenizer_path = manifest.tokenizer_path
        if tokenizer_path is None:
            raise ValueError("safetensors inference requires an explicitly verified tokenizer_path")
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("torch and transformers are required for safetensors inference") from exc
        tokenizer_dir = _safe_artifact(root, tokenizer_path)
        # local_files_only and trust_remote_code=False prevent implicit downloads
        # and execution of model-supplied Python code.
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), local_files_only=True, trust_remote_code=False
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False,
            use_safetensors=True
        ).to("cpu")
        self._torch = torch

    def infer(self, prompt: str) -> str:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("inference engine has not loaded a verified model")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        inputs = self._tokenizer(prompt, return_tensors="pt")
        with self._torch.no_grad():
            generated = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        prompt_tokens = inputs["input_ids"].shape[-1]
        return self._tokenizer.decode(generated[0][prompt_tokens:], skip_special_tokens=True)


@dataclass(frozen=True)
class LocalModelInventoryEntry:
    manifest_path: str
    model_path: str | None
    format: str | None
    verified: bool
    error: str | None = None


def inventory_local_models(manifest_paths, root="."):
    """Inspect only explicitly supplied local manifest paths; never scans or downloads."""
    entries = []
    for manifest_path in manifest_paths:
        display_path = str(Path(manifest_path))
        try:
            manifest = LocalModelManifest.load(manifest_path)
            model_path = manifest.verify(root)
            entries.append(LocalModelInventoryEntry(
                display_path, str(model_path), manifest.format, True, None
            ))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            entries.append(LocalModelInventoryEntry(
                display_path, None, None, False, f"{type(exc).__name__}: {exc}"
            ))
    return tuple(entries)
