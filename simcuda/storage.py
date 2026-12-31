"""Explicit filesystem-backed tensor staging; no claim of GPUDirect or NVMe detection."""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json, os, uuid
import numpy as np
from .types import ExecutionBackend
from .runtime import SimCudaRuntime, Tensor

@dataclass(frozen=True)
class SpillRecord:
    tensor_id: str
    path: str
    shape: tuple[int,...]
    dtype: str
    nbytes: int
    sha256: str
    backend: ExecutionBackend = ExecutionBackend.NVME_STAGED
    storage_kind: str = "filesystem_staging"

class SpillStore:
    """Stages bytes in a caller-selected file; NVME_STAGED does not prove NVMe/GDS."""
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.path.touch(exist_ok=True)
        self._index={}
    def spill(self,tensor:Tensor):
        host=tensor.to_numpy()
        payload=host.tobytes(order="C")
        digest=hashlib.sha256(payload).hexdigest()
        tensor_id=uuid.uuid4().hex
        with self.path.open("ab") as stream:
            offset=stream.tell()
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        self._index[tensor_id]={"offset":offset,"nbytes":len(payload),"shape":list(host.shape),
                                "dtype":str(host.dtype),"sha256":digest}
        return SpillRecord(tensor_id,str(self.path),tuple(host.shape),str(host.dtype),len(payload),digest)
    def restore(self,tensor_id,runtime:SimCudaRuntime):
        if tensor_id not in self._index: raise KeyError(f"unknown spill id: {tensor_id}")
        meta=self._index[tensor_id]
        with self.path.open("rb") as stream:
            stream.seek(meta["offset"]); payload=stream.read(meta["nbytes"])
        if len(payload)!=meta["nbytes"] or hashlib.sha256(payload).hexdigest()!=meta["sha256"]:
            raise IOError("spill integrity verification failed")
        arr=np.frombuffer(payload,dtype=np.dtype(meta["dtype"])).copy().reshape(tuple(meta["shape"]))
        return runtime.from_array(arr)
    def write_manifest(self,path):
        Path(path).write_text(json.dumps(self._index,sort_keys=True,indent=2)+"\n",encoding="utf-8")
