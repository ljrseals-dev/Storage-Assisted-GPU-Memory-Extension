"""
gds_spill.py — Storage-assisted GPU memory extension prototype.

Uses NVIDIA KvikIO (Python bindings to cuFile / GPUDirect Storage) to
offload and prefetch CuPy device arrays between GPU VRAM and an NVMe-backed
file.  This is a memory-hierarchy extension, not a "hard-drive GPU".

When GDS is unavailable, KvikIO falls back to a CPU-staged POSIX path
(compatibility mode).  The API surface remains the same.
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import cupy as cp
import numpy as np

try:
    import kvikio
    import kvikio.defaults as kvikio_defaults
    _KVIKIO_AVAILABLE = True
except ImportError:
    kvikio = None  # type: ignore
    kvikio_defaults = None  # type: ignore
    _KVIKIO_AVAILABLE = False


ArrayLike = Union[cp.ndarray, np.ndarray]


@dataclass
class SpillEntry:
    """Metadata for one spilled tensor."""
    tensor_id: str
    shape: Tuple[int, ...]
    dtype: np.dtype
    nbytes: int
    file_offset: int
    # Optional host-side shadow for pure-CPU fallback path
    host_shadow: Optional[np.ndarray] = None


class SpillManager:
    """
    Simple spill/prefetch manager for CuPy (or NumPy) arrays.

    - offload(tensor)  → write device array to the spill file and free VRAM.
    - prefetch(id)     → allocate a new device array and read the data back.
    - The spill file lives on an NVMe path preferred for GDS.

    The implementation uses a single append-only file with per-entry offsets.
    Concurrent access is protected by a lock; for production use a more
    sophisticated allocator would be needed.
    """

    def __init__(
        self,
        spill_path: Optional[Union[str, Path]] = None,
        prefer_gds: bool = True,
        create_file: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        spill_path :
            Path to the spill file on an NVMe filesystem.  If None a temporary
            file is created (useful for testing; not optimal for GDS).
        prefer_gds :
            If True and kvikio is present, leave compat_mode at AUTO so that
            KvikIO tries the cuFile path first.  If False, force POSIX path.
        create_file :
            Whether to create / truncate the spill file on construction.
        """
        self._lock = threading.RLock()
        self._entries: Dict[str, SpillEntry] = {}
        self._next_offset = 0
        self._kvikio_ok = _KVIKIO_AVAILABLE

        if spill_path is None:
            fd, name = tempfile.mkstemp(prefix="gds_spill_", suffix=".bin")
            os.close(fd)
            self.spill_path = Path(name)
            self._temp_file = True
        else:
            self.spill_path = Path(spill_path)
            self._temp_file = False

        if create_file:
            # Ensure the file exists and is empty (or we could open in append).
            self.spill_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.spill_path, "wb"):
                pass

        # Configure KvikIO compatibility behaviour if available.
        if self._kvikio_ok and kvikio_defaults is not None:
            try:
                # AUTO = try cuFile / GDS, fall back to POSIX if needed.
                # OFF  = force cuFile (may error if GDS not present).
                # ON   = always POSIX.
                mode = "AUTO" if prefer_gds else "ON"
                kvikio_defaults.set("compat_mode", mode)
            except Exception:
                # Older kvikio may use different API; ignore.
                pass

        self._gds_active = self._probe_gds()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def offload(self, tensor: ArrayLike) -> str:
        """
        Write *tensor* to the spill file and return a unique tensor_id.

        The original array is not modified; the caller is responsible for
        dropping references so that CuPy can free the device memory.
        """
        if not isinstance(tensor, (cp.ndarray, np.ndarray)):
            raise TypeError("tensor must be a CuPy or NumPy ndarray")

        shape = tuple(tensor.shape)
        dtype = np.dtype(tensor.dtype)
        nbytes = int(tensor.nbytes)

        tensor_id = str(uuid.uuid4())

        with self._lock:
            offset = self._next_offset
            # Align to 4 KiB for better GDS behaviour (optional but recommended).
            aligned = (offset + 4095) & ~4095
            if aligned != offset:
                offset = aligned
                self._next_offset = offset

            entry = SpillEntry(
                tensor_id=tensor_id,
                shape=shape,
                dtype=dtype,
                nbytes=nbytes,
                file_offset=offset,
            )

            if self._kvikio_ok and isinstance(tensor, cp.ndarray):
                # Preferred path: KvikIO handles device → storage (GDS or compat).
                self._kvikio_write(tensor, offset, nbytes)
            else:
                # Pure host fallback.
                host = cp.asnumpy(tensor) if isinstance(tensor, cp.ndarray) else np.asarray(tensor)
                self._posix_write(host, offset, nbytes)
                entry.host_shadow = host  # keep a copy if desired

            self._entries[tensor_id] = entry
            self._next_offset = offset + nbytes

        return tensor_id

    def prefetch(self, tensor_id: str, device: bool = True) -> ArrayLike:
        """
        Allocate a new array and read the spilled data into it.

        Parameters
        ----------
        tensor_id :
            Identifier returned by offload().
        device :
            If True (default) return a CuPy device array; otherwise NumPy.

        Returns
        -------
        The restored array (CuPy or NumPy according to *device*).
        """
        with self._lock:
            if tensor_id not in self._entries:
                raise KeyError(f"unknown tensor_id: {tensor_id}")
            entry = self._entries[tensor_id]

        if device:
            out = cp.empty(entry.shape, dtype=entry.dtype)
            if self._kvikio_ok:
                self._kvikio_read(out, entry.file_offset, entry.nbytes)
            else:
                host = self._posix_read(entry.file_offset, entry.nbytes, entry.dtype)
                out.set(host)
            return out
        else:
            return self._posix_read(entry.file_offset, entry.nbytes, entry.dtype).reshape(entry.shape)

    def release(self, tensor_id: str) -> None:
        """Drop metadata for a spilled tensor (does not punch a hole in the file)."""
        with self._lock:
            self._entries.pop(tensor_id, None)

    def info(self) -> Dict[str, Any]:
        """Return a small diagnostic dict."""
        with self._lock:
            total_spilled = sum(e.nbytes for e in self._entries.values())
            return {
                "spill_path": str(self.spill_path),
                "kvikio_available": self._kvikio_ok,
                "gds_likely_active": self._gds_active,
                "num_entries": len(self._entries),
                "bytes_spilled": total_spilled,
                "next_offset": self._next_offset,
            }

    def close(self) -> None:
        """Release resources; delete temporary spill file if we created one."""
        with self._lock:
            self._entries.clear()
            if self._temp_file and self.spill_path.exists():
                try:
                    self.spill_path.unlink()
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _probe_gds(self) -> bool:
        """Best-effort check whether GDS path is likely to be used."""
        if not self._kvikio_ok:
            return False
        try:
            # Query current compat mode.
            mode = kvikio_defaults.get("compat_mode")
            # String or enum; treat anything that is not clearly ON as possible GDS.
            mode_s = str(mode).upper()
            return "ON" not in mode_s or "AUTO" in mode_s
        except Exception:
            return False

    def _kvikio_write(self, buf: cp.ndarray, file_offset: int, size: int) -> None:
        """Write a device buffer via KvikIO (GDS or compat)."""
        assert kvikio is not None
        # Open in read-write so we can seek/write at arbitrary offsets.
        with kvikio.CuFile(self.spill_path, "r+") as f:
            # pwrite is the positioned, non-blocking-capable API.
            # For simplicity we use the blocking form via .get() if future returned.
            fut = f.pwrite(buf, size=size, file_offset=file_offset)
            if fut is not None and hasattr(fut, "get"):
                fut.get()

    def _kvikio_read(self, buf: cp.ndarray, file_offset: int, size: int) -> None:
        """Read into a device buffer via KvikIO."""
        assert kvikio is not None
        with kvikio.CuFile(self.spill_path, "r") as f:
            fut = f.pread(buf, size=size, file_offset=file_offset)
            if fut is not None and hasattr(fut, "get"):
                fut.get()

    def _posix_write(self, host: np.ndarray, file_offset: int, size: int) -> None:
        """Fallback host write."""
        with open(self.spill_path, "r+b") as f:
            f.seek(file_offset)
            written = f.write(host.tobytes())
            if written != size:
                raise IOError(f"short write: {written} != {size}")

    def _posix_read(self, file_offset: int, size: int, dtype: np.dtype) -> np.ndarray:
        """Fallback host read."""
        with open(self.spill_path, "rb") as f:
            f.seek(file_offset)
            data = f.read(size)
            if len(data) != size:
                raise IOError(f"short read: {len(data)} != {size}")
        return np.frombuffer(data, dtype=dtype)

    def __enter__(self) -> "SpillManager":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ----------------------------------------------------------------------
# Convenience helpers
# ----------------------------------------------------------------------

def is_kvikio_available() -> bool:
    return _KVIKIO_AVAILABLE


def print_gds_status() -> None:
    """Print a short diagnostic about KvikIO / GDS availability."""
    print(f"kvikio importable : {_KVIKIO_AVAILABLE}")
    if not _KVIKIO_AVAILABLE:
        print("  → install with:  pip install kvikio-cu12   (or matching CUDA version)")
        return
    try:
        import kvikio
        print(f"kvikio version    : {getattr(kvikio, '__version__', 'unknown')}")
        mode = kvikio_defaults.get("compat_mode")
        print(f"compat_mode       : {mode}")
        print("  (AUTO tries GDS/cuFile first; ON forces POSIX; OFF forces cuFile)")
    except Exception as e:
        print(f"  (could not query defaults: {e})")
