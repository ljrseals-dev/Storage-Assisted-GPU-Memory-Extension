"""CUDA-shaped tensor runtime with honest CPU simulation and optional CuPy dispatch."""
from dataclasses import dataclass
from typing import Any, Iterable
import importlib.util
import numpy as np
from .types import DeviceInfo, ExecutionBackend, OperationRecord, OutOfMemoryError

@dataclass
class Tensor:
    _array: Any
    backend: ExecutionBackend
    _owner: "SimCudaRuntime"
    @property
    def shape(self): return tuple(self._array.shape)
    @property
    def dtype(self): return str(self._array.dtype)
    @property
    def nbytes(self): return int(self._array.nbytes)
    def to_numpy(self):
        return self._array.get() if self.backend is ExecutionBackend.REAL_CUDA else np.asarray(self._array).copy()
    def __array__(self, dtype=None):
        arr=self.to_numpy()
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

class SimCudaRuntime:
    """Supported operations: allocate, add, matmul, relu, softmax, synchronize.
    Simulation uses NumPy on CPU. It is not a CUDA driver or accelerator.
    """
    def __init__(self, backend="auto", memory_limit_bytes=512*1024*1024,
                 allow_cpu_fallback=False, deterministic=True):
        if memory_limit_bytes <= 0: raise ValueError("memory_limit_bytes must be positive")
        self.requested_backend=backend
        self.memory_limit_bytes=int(memory_limit_bytes)
        self.allow_cpu_fallback=bool(allow_cpu_fallback)
        self.deterministic=bool(deterministic)
        self._allocated=0
        self._records=[]
        self._cupy=None
        physical=self._probe_cuda()
        if backend=="auto": self.backend=ExecutionBackend.REAL_CUDA if physical else ExecutionBackend.SIMULATED_CUDA
        elif backend=="cuda":
            if not physical: raise RuntimeError("REAL_CUDA requested but no usable CuPy CUDA device was detected")
            self.backend=ExecutionBackend.REAL_CUDA
        elif backend in ("simulated","simulated_cuda"): self.backend=ExecutionBackend.SIMULATED_CUDA
        elif backend in ("cpu","cpu_fallback"): self.backend=ExecutionBackend.CPU_FALLBACK
        else: raise ValueError("backend must be auto, cuda, simulated, or cpu")
        if self.backend is ExecutionBackend.REAL_CUDA:
            props=self._cupy.cuda.runtime.getDeviceProperties(0)
            name=props["name"].decode(errors="replace") if isinstance(props["name"],bytes) else str(props["name"])
            _,total=self._cupy.cuda.runtime.memGetInfo()
            self.device=DeviceInfo(name,self.backend,int(total),True,str(self._cupy.cuda.runtime.runtimeGetVersion()))
        else:
            name="SimCUDA deterministic virtual device" if self.backend is ExecutionBackend.SIMULATED_CUDA else "CPU fallback"
            self.device=DeviceInfo(name,self.backend,self.memory_limit_bytes,False)
    def _probe_cuda(self):
        if importlib.util.find_spec("cupy") is None: return False
        try:
            import cupy
            if int(cupy.cuda.runtime.getDeviceCount())<1: return False
            cupy.cuda.runtime.getDeviceProperties(0)
            self._cupy=cupy
            return True
        except Exception:
            self._cupy=None
            return False
    def _xp(self): return self._cupy if self.backend is ExecutionBackend.REAL_CUDA else np
    def allocate(self,shape,dtype=np.float32,fill=0):
        shape=tuple(int(x) for x in shape)
        if not shape or any(x<0 for x in shape): raise ValueError("shape must contain non-negative dimensions")
        nbytes=int(np.prod(shape,dtype=np.int64))*np.dtype(dtype).itemsize
        if self.backend is not ExecutionBackend.REAL_CUDA and self._allocated+nbytes>self.memory_limit_bytes:
            raise OutOfMemoryError(f"allocation of {nbytes} bytes exceeds simulated budget ({self._allocated}/{self.memory_limit_bytes})")
        arr=self._xp().full(shape,fill,dtype=dtype)
        self._allocated+=nbytes
        self._records.append(OperationRecord("allocate",self.backend,0,nbytes))
        return Tensor(arr,self.backend,self)
    def from_array(self,value,dtype=None):
        host=np.asarray(value,dtype=dtype)
        tensor=self.allocate(host.shape,host.dtype)
        tensor._array[...] = self._cupy.asarray(host) if self.backend is ExecutionBackend.REAL_CUDA else host
        return tensor
    def _check(self,*tensors):
        if any(not isinstance(t,Tensor) or t._owner is not self for t in tensors):
            raise ValueError("all tensors must belong to this runtime")
    def _record(self,name,inputs,output):
        self._records.append(OperationRecord(name,self.backend,sum(t.nbytes for t in inputs),output.nbytes))
        return output
    def add(self,left,right):
        self._check(left,right)
        return self._record("add",(left,right),self.from_array(left._array+right._array))
    def matmul(self,left,right):
        self._check(left,right)
        if len(left.shape)<2 or len(right.shape)<2: raise ValueError("matmul inputs must have at least two dimensions")
        return self._record("matmul",(left,right),self.from_array(self._xp().matmul(left._array,right._array)))
    def relu(self,value):
        self._check(value)
        return self._record("relu",(value,),self.from_array(self._xp().maximum(value._array,0)))
    def softmax(self,value,axis=-1):
        self._check(value)
        xp=self._xp()
        shifted=value._array-xp.max(value._array,axis=axis,keepdims=True)
        exp=xp.exp(shifted)
        return self._record("softmax",(value,),self.from_array(exp/xp.sum(exp,axis=axis,keepdims=True)))
    def synchronize(self):
        if self.backend is ExecutionBackend.REAL_CUDA: self._cupy.cuda.get_current_stream().synchronize()
    def release(self,tensor):
        self._check(tensor)
        self._allocated=max(0,self._allocated-tensor.nbytes)
        tensor._array=None
    def report(self):
        return RuntimeReport(self.requested_backend,self.backend,self.device,self._allocated,
                             self.memory_limit_bytes,len(self._records),False)
    def operation_log(self): return tuple(self._records)
