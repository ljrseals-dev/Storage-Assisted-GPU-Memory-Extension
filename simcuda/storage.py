"""Durable, bounded filesystem staging with SHA-256 verification.

This is a POSIX/filesystem staging path, not evidence of NVMe or GPUDirect Storage.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import re
import tempfile
import uuid

import numpy as np

from .types import ExecutionBackend
from .runtime import SimCudaRuntime, Tensor

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_INDEX_VERSION = 1


@dataclass(frozen=True)
class SpillRecord:
    tensor_id: str
    path: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    sha256: str
    backend: ExecutionBackend = ExecutionBackend.NVME_STAGED
    storage_kind: str = "filesystem_staging"
    is_nvme: bool = False
    gpudirect_storage: bool = False


class SpillStore:
    """Append-only spill store with atomic sidecar metadata and bounded live bytes.

    Concurrent multi-process writers are not supported. Orphaned payload bytes
    from a crash before metadata commit are ignored and reclaimed by compact().
    """

    def __init__(self, path, *, max_bytes=4 * 1024**3, metadata_path=None):
        if isinstance(max_bytes, bool) or int(max_bytes) < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        self.path = Path(path).expanduser().absolute()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError("spill data path must not be a symbolic link")
        self.path.touch(exist_ok=True)
        self.metadata_path = (Path(metadata_path).expanduser().absolute()
                              if metadata_path is not None
                              else self.path.with_name(self.path.name + ".index.json"))
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        if self.metadata_path.is_symlink():
            raise ValueError("spill metadata path must not be a symbolic link")
        self.max_bytes = int(max_bytes)
        self._data_path = self.path
        self._index = {}
        self._closed = False
        self.is_nvme = self._detect_nvme(self.path)
        self._load_index()
        self.is_nvme = self._detect_nvme(self._data_path)

    @staticmethod
    def _detect_nvme(path):
        """Best-effort Linux sysfs identification; False means unknown/not NVMe."""
        try:
            device = path.stat().st_dev
            major, minor = os.major(device), os.minor(device)
            sysfs = Path(f"/sys/dev/block/{major}:{minor}").resolve(strict=True)
            return bool(re.search(r"/nvme\d+n\d+$", str(sysfs)))
        except (OSError, AttributeError):
            return False

    def _ensure_open(self):
        if self._closed:
            raise RuntimeError("spill store is closed")

    def _load_index(self):
        if not self.metadata_path.exists():
            return
        try:
            raw = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("version") != _INDEX_VERSION:
                raise ValueError("unsupported spill metadata format")
            data_file = raw.get("data_file", self.path.name)
            if not isinstance(data_file, str) or Path(data_file).name != data_file:
                raise ValueError("invalid spill data filename in metadata")
            self._data_path = self.path.parent / data_file
            if self._data_path.is_symlink() or not self._data_path.is_file():
                raise ValueError("spill data file referenced by metadata is missing or unsafe")
            records = raw.get("records")
            if not isinstance(records, dict):
                raise ValueError("spill metadata records must be an object")
            file_size = self._data_path.stat().st_size
            total = 0
            for tensor_id, meta in records.items():
                if not isinstance(meta, dict):
                    raise ValueError("invalid spill metadata record")
                offset, nbytes = meta.get("offset"), meta.get("nbytes")
                shape, dtype, digest = meta.get("shape"), meta.get("dtype"), meta.get("sha256")
                if (not isinstance(offset, int) or isinstance(offset, bool) or offset < 0
                        or not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes < 0
                        or offset + nbytes > file_size
                        or not isinstance(shape, list) or not shape
                        or any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in shape)
                        or not isinstance(dtype, str)
                        or not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest)):
                    raise ValueError("invalid or incomplete spill metadata record")
                parsed_dtype = np.dtype(dtype)
                if parsed_dtype.hasobject or parsed_dtype.fields is not None:
                    raise ValueError("unsafe dtype in spill metadata")
                expected = int(np.prod(shape, dtype=object)) * parsed_dtype.itemsize
                if expected != nbytes:
                    raise ValueError("spill metadata shape/dtype size mismatch")
                total += nbytes
            if total > self.max_bytes:
                raise ValueError("persisted spill records exceed configured storage quota")
            self._index = records
        except (OSError, json.JSONDecodeError, TypeError, KeyError) as exc:
            raise IOError("unable to recover spill metadata safely") from exc

    def _write_index_atomic(self):
        payload = json.dumps({"version": _INDEX_VERSION, "data_file": self._data_path.name, "records": self._index},
                             sort_keys=True, separators=(",", ":")) + "\n"
        fd, temp_name = tempfile.mkstemp(prefix=self.metadata_path.name + ".", suffix=".tmp",
                                         dir=str(self.metadata_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, self.metadata_path)
            try:
                dir_fd = os.open(self.metadata_path.parent, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise

    def spill(self, tensor: Tensor):
        self._ensure_open()
        if not isinstance(tensor, Tensor):
            raise TypeError("spill requires a live SimCUDA Tensor")
        host = tensor.to_numpy()
        payload = host.tobytes(order="C")
        live_bytes = sum(meta["nbytes"] for meta in self._index.values())
        if live_bytes + len(payload) > self.max_bytes:
            raise IOError("spill storage quota exceeded")
        if self._data_path.stat().st_size + len(payload) > self.max_bytes:
            self.compact()
        if self._data_path.stat().st_size + len(payload) > self.max_bytes:
            raise IOError("spill storage quota exceeded after compaction")
        digest = hashlib.sha256(payload).hexdigest()
        tensor_id = uuid.uuid4().hex
        with self._data_path.open("ab") as stream:
            offset = stream.tell()
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        self._index[tensor_id] = {
            "offset": offset, "nbytes": len(payload), "shape": list(host.shape),
            "dtype": str(host.dtype), "sha256": digest,
        }
        try:
            self._write_index_atomic()
        except Exception:
            self._index.pop(tensor_id, None)
            # The payload is an ignored orphan until compact() reclaims it.
            raise
        return SpillRecord(tensor_id, str(self.path), tuple(host.shape), str(host.dtype),
                           len(payload), digest, is_nvme=self.is_nvme)

    def restore(self, tensor_id, runtime: SimCudaRuntime):
        self._ensure_open()
        if tensor_id not in self._index:
            raise KeyError(f"unknown spill id: {tensor_id}")
        meta = self._index[tensor_id]
        with self._data_path.open("rb") as stream:
            stream.seek(meta["offset"])
            payload = stream.read(meta["nbytes"])
        if len(payload) != meta["nbytes"] or hashlib.sha256(payload).hexdigest() != meta["sha256"]:
            raise IOError("spill integrity verification failed")
        arr = np.frombuffer(payload, dtype=np.dtype(meta["dtype"])).copy()
        arr = arr.reshape(tuple(meta["shape"]))
        return runtime.from_array(arr)

    def compact(self):
        """Publish a compacted data generation through one atomic metadata swap."""
        self._ensure_open()
        fd, temp_name = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".compact",
                                         dir=str(self.path.parent))
        new_path = self.path.parent / (self.path.name + "." + uuid.uuid4().hex + ".data")
        old_path = self._data_path
        old_index = self._index
        updated = {}
        try:
            with os.fdopen(fd, "wb") as target, old_path.open("rb") as source:
                for tensor_id, meta in old_index.items():
                    source.seek(meta["offset"])
                    payload = source.read(meta["nbytes"])
                    if len(payload) != meta["nbytes"] or hashlib.sha256(payload).hexdigest() != meta["sha256"]:
                        raise IOError(f"spill integrity verification failed for {tensor_id}")
                    offset = target.tell()
                    target.write(payload)
                    updated[tensor_id] = {**meta, "offset": offset}
                target.flush()
                os.fsync(target.fileno())
            os.replace(temp_name, new_path)
            self._data_path = new_path
            self._index = updated
            try:
                # The metadata pointer is the commit point. Until it changes,
                # recovery continues to use the previous complete data file.
                self._write_index_atomic()
            except Exception:
                self._data_path = old_path
                self._index = old_index
                raise
            if old_path != new_path:
                try:
                    old_path.unlink()
                except OSError:
                    pass
        except Exception:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            if new_path.exists() and self._data_path != new_path:
                try:
                    new_path.unlink()
                except OSError:
                    pass
            raise

    def cleanup(self, tensor_id=None):
        """Remove one staged tensor or all records, then reclaim unused payload space."""
        self._ensure_open()
        if tensor_id is None:
            self._index.clear()
        else:
            if tensor_id not in self._index:
                raise KeyError(f"unknown spill id: {tensor_id}")
            del self._index[tensor_id]
        self._write_index_atomic()
        self.compact()

    def close(self):
        self._closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def write_manifest(self, path):
        """Write a compatibility snapshot of the current spill index."""
        self._ensure_open()
        Path(path).write_text(
            json.dumps(self._index, sort_keys=True, indent=2) + "\\n",
            encoding="utf-8",
        )
