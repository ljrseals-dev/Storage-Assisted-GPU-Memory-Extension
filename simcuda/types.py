"""Stable public types for the SimCUDA runtime."""
from dataclasses import dataclass
from enum import Enum

class ExecutionBackend(str, Enum):
    REAL_CUDA = "REAL_CUDA"
    SIMULATED_CUDA = "SIMULATED_CUDA"
    CPU_FALLBACK = "CPU_FALLBACK"
    NVME_STAGED = "NVME_STAGED"

class SimCudaError(RuntimeError): pass
class OutOfMemoryError(SimCudaError): pass
class UnsupportedOperation(SimCudaError): pass

@dataclass(frozen=True)
class DeviceInfo:
    name: str
    backend: ExecutionBackend
    total_memory_bytes: int
    is_physical: bool
    runtime_version: str = "simcuda-0.1"

@dataclass(frozen=True)
class OperationRecord:
    operation: str
    backend: ExecutionBackend
    input_bytes: int
    output_bytes: int
    detail: str = ""
