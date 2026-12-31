"""CUDA-shaped tensor runtime with honest CPU simulation and optional CuPy dispatch."""
from dataclasses import dataclass, field
import importlib.util
import math
from typing import Any

import numpy as np

from .types import DeviceInfo, ExecutionBackend, OperationRecord, OutOfMemoryError


@dataclass
class Tensor:
    _array: Any
    backend: ExecutionBackend
    _owner: "SimCudaRuntime"
    _released: bool = field(default=False, init=False, repr=False)

    def _require_live(self) -> None:
        if self._released or self._array is None:
            raise RuntimeError("tensor has been released")

    @property
    def shape(self):
        self._require_live()
        return tuple(self._array.shape)

    @property
    def dtype(self):
        self._require_live()
        return str(self._array.dtype)

    @property
    def nbytes(self):
        self._require_live()
        return int(self._array.nbytes)

    def to_numpy(self):
        self._require_live()
        return self._array.get() if self.backend is ExecutionBackend.REAL_CUDA else np.asarray(self._array).copy()

    def __array__(self, dtype=None):
        arr = self.to_numpy()
        return arr.astype(dtype) if dtype is not None else arr


@dataclass(frozen=True)
class RuntimeReport:
    requested_backend: str
    active_backend: ExecutionBackend
    device: DeviceInfo
    allocated_bytes: int
    memory_limit_bytes: int
    operation_count: int
    network_used: bool = False
    fallback_reason: str | None = None


class SimCudaRuntime:
    """CUDA-shaped tensor API. SIMULATED_CUDA and CPU_FALLBACK use NumPy."""

    def __init__(self, backend="auto", memory_limit_bytes=512 * 1024 * 1024,
                 allow_cpu_fallback=False, deterministic=True):
        if isinstance(memory_limit_bytes, bool) or int(memory_limit_bytes) <= 0:
            raise ValueError("memory_limit_bytes must be a positive integer")
        self.requested_backend = backend
        self.memory_limit_bytes = int(memory_limit_bytes)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.deterministic = bool(deterministic)
        self._allocated = 0
        self._records = []
        self._cupy = None
        physical = self._probe_cuda()

        if backend == "auto":
            self.backend = ExecutionBackend.REAL_CUDA if physical else ExecutionBackend.SIMULATED_CUDA
        elif backend == "cuda":
            if not physical:
                raise RuntimeError("REAL_CUDA requested but no usable CuPy CUDA device was detected")
            self.backend = ExecutionBackend.REAL_CUDA
        elif backend in ("simulated", "simulated_cuda"):
            self.backend = ExecutionBackend.SIMULATED_CUDA
        elif backend in ("cpu", "cpu_fallback"):
            self.backend = ExecutionBackend.CPU_FALLBACK
        else:
            raise ValueError("backend must be auto, cuda, simulated, or cpu")
        self.fallback_reason = None
        if backend == "auto" and not physical:
            self.fallback_reason = "physical CUDA unavailable; selected SIMULATED_CUDA using NumPy on CPU"
            self._records.append(OperationRecord("backend_fallback", self.backend, 0, 0, self.fallback_reason))

        if self.backend is ExecutionBackend.REAL_CUDA:
            props = self._cupy.cuda.runtime.getDeviceProperties(0)
            raw_name = props["name"]
            name = raw_name.decode(errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
            _, total = self._cupy.cuda.runtime.memGetInfo()
            self.device = DeviceInfo(name, self.backend, int(total), True,
                                     str(self._cupy.cuda.runtime.runtimeGetVersion()))
        else:
            name = ("SimCUDA deterministic virtual device"
                    if self.backend is ExecutionBackend.SIMULATED_CUDA else "CPU fallback")
            self.device = DeviceInfo(name, self.backend, self.memory_limit_bytes, False)

    def _probe_cuda(self):
        if importlib.util.find_spec("cupy") is None:
            return False
        try:
            import cupy
            if int(cupy.cuda.runtime.getDeviceCount()) < 1:
                return False
            cupy.cuda.runtime.getDeviceProperties(0)
            self._cupy = cupy
            return True
        except Exception:
            self._cupy = None
            return False

    def _xp(self):
        return self._cupy if self.backend is ExecutionBackend.REAL_CUDA else np

    @staticmethod
    def _validate_shape(shape):
        try:
            values = tuple(shape)
        except TypeError as exc:
            raise ValueError("shape must be an iterable of positive dimensions") from exc
        if not values or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 0
                             for x in values):
            raise ValueError("shape must contain non-negative integer dimensions")
        return tuple(int(x) for x in values)

    @staticmethod
    def _validate_dtype(dtype):
        parsed = np.dtype(dtype)
        if parsed.hasobject or parsed.fields is not None or parsed.kind not in "biufc":
            raise TypeError("tensor dtype must be a plain numeric or boolean dtype")
        return parsed

    def allocate(self, shape, dtype=np.float32, fill=0):
        shape = self._validate_shape(shape)
        dtype = self._validate_dtype(dtype)
        nbytes = math.prod(shape) * dtype.itemsize
        if self.backend is not ExecutionBackend.REAL_CUDA and self._allocated + nbytes > self.memory_limit_bytes:
            raise OutOfMemoryError(
                f"allocation of {nbytes} bytes exceeds simulated budget "
                f"({self._allocated}/{self.memory_limit_bytes})"
            )
        # Account only after the underlying allocation succeeds.
        try:
            arr = self._xp().full(shape, fill, dtype=dtype)
        except MemoryError as exc:
            if self.backend is ExecutionBackend.REAL_CUDA:
                raise
            raise OutOfMemoryError("host allocation failed") from exc
        tensor = Tensor(arr, self.backend, self)
        self._allocated += nbytes
        self._records.append(OperationRecord("allocate", self.backend, 0, nbytes))
        return tensor

    def from_array(self, value, dtype=None):
        host = np.asarray(value, dtype=dtype)
        if host.ndim == 0:
            host = host.reshape((1,))
        self._validate_dtype(host.dtype)
        tensor = self.allocate(host.shape, host.dtype)
        try:
            tensor._array[...] = self._cupy.asarray(host) if self.backend is ExecutionBackend.REAL_CUDA else host
        except Exception:
            self.release(tensor)
            raise
        return tensor

    def _check(self, *tensors):
        for tensor in tensors:
            if not isinstance(tensor, Tensor) or tensor._owner is not self:
                raise ValueError("all tensors must belong to this runtime")
            tensor._require_live()

    def _record(self, name, inputs, output):
        self._records.append(OperationRecord(
            name, self.backend, sum(t.nbytes for t in inputs), output.nbytes
        ))
        return output

    def add(self, left, right):
        self._check(left, right)
        if left.shape != right.shape:
            raise ValueError("add requires tensors with identical shapes")
        return self._record("add", (left, right), self.from_array(left._array + right._array))

    def matmul(self, left, right):
        self._check(left, right)
        if len(left.shape) < 2 or len(right.shape) < 2:
            raise ValueError("matmul inputs must have at least two dimensions")
        if left.shape[-1] != right.shape[-2]:
            raise ValueError("matmul inner dimensions do not match")
        result = self._xp().matmul(left._array, right._array)
        return self._record("matmul", (left, right), self.from_array(result))

    def relu(self, value):
        self._check(value)
        return self._record("relu", (value,), self.from_array(self._xp().maximum(value._array, 0)))

    def softmax(self, value, axis=-1):
        self._check(value)
        if not value.shape:
            raise ValueError("softmax requires at least one dimension")
        if not isinstance(axis, int) or not -len(value.shape) <= axis < len(value.shape):
            raise ValueError("softmax axis is out of range")
        xp = self._xp()
        shifted = value._array - xp.max(value._array, axis=axis, keepdims=True)
        exp = xp.exp(shifted)
        return self._record("softmax", (value,), self.from_array(exp / xp.sum(exp, axis=axis, keepdims=True)))

    def synchronize(self):
        if self.backend is ExecutionBackend.REAL_CUDA:
            self._cupy.cuda.get_current_stream().synchronize()

    def release(self, tensor):
        self._check(tensor)
        size = tensor.nbytes
        tensor._array = None
        tensor._released = True
        self._allocated -= size
        if self._allocated < 0:
            raise RuntimeError("internal tensor memory accounting underflow")
        self._records.append(OperationRecord("release", self.backend, size, 0))

    def report(self):
        return RuntimeReport(self.requested_backend, self.backend, self.device, self._allocated,
                             self.memory_limit_bytes, len(self._records), False, self.fallback_reason)

    def operation_log(self):
        return tuple(self._records)
