"""Offline-first CUDA-compatible simulation and optional real-CUDA dispatch."""
from .runtime import SimCudaRuntime, Tensor, RuntimeReport
from .types import ExecutionBackend, DeviceInfo, SimCudaError, OutOfMemoryError, UnsupportedOperation
from .storage import SpillStore, SpillRecord
from .llm import LocalModelManifest, LLMRuntimePlan, plan_llm_runtime
from .media import GifAnimation, GifFrame, decode_gif, transform_frames, grayscale, encode_gif

__all__ = [
    "SimCudaRuntime", "Tensor", "RuntimeReport", "ExecutionBackend", "DeviceInfo",
    "SimCudaError", "OutOfMemoryError", "UnsupportedOperation", "SpillStore",
    "SpillRecord", "LocalModelManifest", "LLMRuntimePlan", "plan_llm_runtime",
    "GifAnimation", "GifFrame", "decode_gif", "transform_frames", "grayscale",
    "encode_gif",
]
