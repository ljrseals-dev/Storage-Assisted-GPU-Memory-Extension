#!/usr/bin/env python3
"""
bench_spill.py — Throughput benchmark for storage-assisted GPU spill.

Allocates a large CuPy array, offloads half to the spill file via KvikIO,
keeps half in VRAM, then measures write and read bandwidth.

Performance numbers are *measured on the machine that runs the script*.
Expected ranges (for reference only, highly hardware-dependent):

  - GDS (NVMe ↔ GPU DMA) : tens of GB/s on modern NVMe + Hopper/Ada
  - KvikIO compat (CPU staged) : typically limited by PCIe + host memcpy
  - Pure POSIX host path : similar to ordinary file I/O

This is *not* a claim that an SSD replaces VRAM.  Latency is orders of
magnitude higher; the technique is useful for capacity extension and
asynchronous prefetch of cold tensors.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cupy as cp
import numpy as np

from gds_spill import SpillManager, is_kvikio_available, print_gds_status


def human_bytes(n: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024.0:
            return f"{n:3.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} PiB"


def measure_throughput(nbytes: int, elapsed: float) -> float:
    """Return GB/s (decimal)."""
    if elapsed <= 0:
        return float("inf")
    return (nbytes / 1e9) / elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description="GDS spill throughput benchmark")
    parser.add_argument(
        "--size-gb",
        type=float,
        default=2.0,
        help="Total working-set size in GiB (default 2.0). Half will be spilled.",
    )
    parser.add_argument(
        "--spill-path",
        type=str,
        default=None,
        help="Path for the spill file (prefer a real NVMe mount for GDS).",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "uint8"],
        default="float32",
        help="Element type of the test array.",
    )
    parser.add_argument(
        "--no-gds",
        action="store_true",
        help="Force KvikIO compatibility (POSIX) mode.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup iterations (default 1).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=3,
        help="Number of timed iterations (default 3).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Storage-assisted GPU memory extension — spill benchmark")
    print("=" * 60)
    print_gds_status()
    print()

    # Resolve dtype and element size.
    dtype = getattr(cp, args.dtype)
    itemsize = np.dtype(args.dtype).itemsize

    total_bytes = int(args.size_gb * (1024 ** 3))
    # Round down to a multiple of itemsize.
    n_elements = (total_bytes // itemsize)
    half_elements = n_elements // 2
    half_bytes = half_elements * itemsize

    print(f"Working set     : {human_bytes(total_bytes)}  ({args.dtype})")
    print(f"Spill half      : {human_bytes(half_bytes)}")
    print(f"Keep in VRAM    : {human_bytes(half_bytes)}")
    print(f"Spill path      : {args.spill_path or '(temporary file)'}")
    print()

    # ------------------------------------------------------------------
    # Allocate
    # ------------------------------------------------------------------
    print("Allocating device arrays …")
    try:
        # One contiguous allocation; we will view the two halves.
        full = cp.empty(n_elements, dtype=dtype)
        # Touch the memory so pages are resident.
        full.fill(1.0 if args.dtype.startswith("float") else 1)
        cp.cuda.Stream.null.synchronize()
    except cp.cuda.memory.OutOfMemoryError as e:
        print(f"ERROR: cannot allocate {human_bytes(total_bytes)} on this GPU.")
        print("  Reduce --size-gb or free VRAM.")
        print(f"  ({e})")
        return 1

    keep = full[:half_elements]          # stays in VRAM
    spill_src = full[half_elements:]     # will be offloaded

    # ------------------------------------------------------------------
    # Spill manager
    # ------------------------------------------------------------------
    prefer_gds = not args.no_gds
    with SpillManager(spill_path=args.spill_path, prefer_gds=prefer_gds) as mgr:
        info = mgr.info()
        print(f"Manager info    : kvikio={info['kvikio_available']}  "
              f"gds_likely={info['gds_likely_active']}")
        print()

        # Warm-up
        for i in range(args.warmup):
            tid = mgr.offload(spill_src)
            _ = mgr.prefetch(tid)
            mgr.release(tid)
            cp.cuda.Stream.null.synchronize()

        # Timed write (offload) loop
        write_times = []
        for i in range(args.iters):
            # Re-fill so we are not measuring cache effects only.
            spill_src.fill(float(i + 2) if args.dtype.startswith("float") else (i + 2))
            cp.cuda.Stream.null.synchronize()

            t0 = time.perf_counter()
            tid = mgr.offload(spill_src)
            cp.cuda.Stream.null.synchronize()
            t1 = time.perf_counter()
            write_times.append(t1 - t0)

            # Keep the last tid for the read phase; release intermediates.
            if i < args.iters - 1:
                mgr.release(tid)

        # Timed read (prefetch) loop — reuse the last written entry
        # and also do additional round-trips for averaging.
        read_times = []
        for i in range(args.iters):
            t0 = time.perf_counter()
            restored = mgr.prefetch(tid)
            cp.cuda.Stream.null.synchronize()
            t1 = time.perf_counter()
            read_times.append(t1 - t0)
            # Sanity check on first iteration
            if i == 0:
                # Compare a small sample (full compare of multi-GB is expensive).
                sample = min(1024, half_elements)
                ok = bool(cp.allclose(restored[:sample], spill_src[:sample]))
                print(f"Data integrity  : {'PASS' if ok else 'FAIL'} (sample of {sample} elements)")
            del restored

        mgr.release(tid)

        # ------------------------------------------------------------------
        # Report
        # ------------------------------------------------------------------
        avg_w = sum(write_times) / len(write_times)
        avg_r = sum(read_times) / len(read_times)
        bw_w = measure_throughput(half_bytes, avg_w)
        bw_r = measure_throughput(half_bytes, avg_r)

        print()
        print("-" * 60)
        print(f"Offload (write) : {avg_w*1e3:8.2f} ms   →  {bw_w:7.2f} GB/s")
        print(f"Prefetch (read) : {avg_r*1e3:8.2f} ms   →  {bw_r:7.2f} GB/s")
        print("-" * 60)
        print()
        print("Notes:")
        print("  • Numbers above are measured on this host/GPU/storage stack.")
        print("  • GDS path (when active) avoids a CPU bounce buffer.")
        print("  • Latency is still far higher than native VRAM; use for capacity,")
        print("    not for tight inner-loop working sets.")
        print("  • For best GDS results place --spill-path on an NVMe filesystem")
        print("    that has been validated with NVIDIA's gdscheck / gds_stats tools.")
        print()

    # Drop references so CuPy can free.
    del keep, spill_src, full
    cp.get_default_memory_pool().free_all_blocks()
    return 0


if __name__ == "__main__":
    sys.exit(main())
