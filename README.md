# Corvette GDS Spill — Storage-Assisted GPU Memory Extension

Prototype demonstrating **storage-assisted GPU memory extension** using
NVIDIA GPUDirect Storage (GDS) via the KvikIO Python bindings to cuFile.

This is **not** a "hard-drive GPU".  It is a deliberate memory-hierarchy
extension:

```
  VRAM  (fast, small)  ──GDS/cuFile──►  NVMe SSD  (slow, large)
```

Tensors or buffers that do not fit in VRAM can be offloaded to an NVMe-backed
file and later prefetched directly into GPU memory.  When GDS is available the
transfer can avoid a CPU bounce buffer; when it is not, KvikIO falls back to a
POSIX compatibility path that still works (with host staging).

The motivating workload is a discrete search / optimization problem that needs
capacity beyond the resident VRAM set, not graphics rendering.

## What this can and cannot do

**Can**

- Extend effective GPU-resident capacity by spilling cold tensors to NVMe.
- Prefetch data asynchronously (KvikIO exposes non-blocking `pread`/`pwrite`).
- Demonstrate the GDS data path from pure Python (CuPy + KvikIO).
- Run on systems without GDS hardware (compatibility mode).

**Cannot**

- Replace VRAM for latency-sensitive inner-loop operations.  SSD latency is
  orders of magnitude higher than HBM/GDDR.
- Turn an SSD into a GPU.  There is no execution on the drive.
- Guarantee GDS acceleration on every platform; many cloud images, containers,
  and consumer motherboards lack the required filesystem / driver / BAR setup.
- Automatically manage a full out-of-core tensor runtime (this is a minimal
  prototype, not a replacement for libraries such as PyTorch's disk offload
  or dedicated out-of-core frameworks).

Any throughput numbers you see in the benchmark are **measured on the machine
that ran the script**.  Published "expected" ranges are only order-of-magnitude
guidance and must be re-measured on your hardware.

## Hardware & software requirements

### For the GDS (accelerated) path

- NVIDIA GPU with a CUDA driver that supports GPUDirect Storage
  (typically recent data-center or professional GPUs; consumer cards vary).
- NVMe SSD on a filesystem and mount that GDS supports (ext4/xfs with
  appropriate mount options are common; see NVIDIA GDS documentation).
- `nvidia-fs` kernel module and cuFile library installed and configured.
- KvikIO built against a matching CUDA version (`kvikio-cu12`, `kvikio-cu13`, …).

Useful validation tools from the NVIDIA GDS package:

- `gdscheck.py` / `gdscheck` — confirm platform readiness.
- `gds_stats` with `CUFILE_STATS_LEVEL=3` — see whether transfers used the
  `nvfs` (accelerated) or `posix` (compatibility) counters.

### For the compatibility path (always available)

- Any CUDA-capable GPU with CuPy.
- KvikIO (or a pure-POSIX fallback if KvikIO itself is missing).
- Ordinary writable filesystem for the spill file.

## Install

```bash
# Example for CUDA 12.x; pick the wheel that matches your toolkit
python -m pip install cupy-cuda12x kvikio-cu12

# or CUDA 13
# python -m pip install cupy-cuda13x kvikio-cu13
```

Verify:

```bash
python -c "from gds_spill import print_gds_status; print_gds_status()"
```

## Usage

### SpillManager API

```python
import cupy as cp
from gds_spill import SpillManager

# Prefer a path on a real NVMe mount for GDS; omit for a temp file.
with SpillManager(spill_path="/mnt/nvme/spill.bin", prefer_gds=True) as mgr:
    x = cp.random.randn(100_000_000, dtype=cp.float32)  # ~400 MiB

    tid = mgr.offload(x)          # write to SSD (GDS or compat)
    del x                         # drop VRAM reference
    cp.get_default_memory_pool().free_all_blocks()

    y = mgr.prefetch(tid)         # allocate + read back into VRAM
    mgr.release(tid)
```

### Benchmark

```bash
# 2 GiB working set, half spilled (default)
python bench_spill.py

# Larger set, explicit NVMe path, force POSIX path
python bench_spill.py --size-gb 4 --spill-path /mnt/nvme/spill.bin --no-gds

# float16 to reduce VRAM pressure
python bench_spill.py --size-gb 8 --dtype float16
```

The benchmark:

1. Allocates a contiguous CuPy array of the requested size.
2. Offloads the upper half to the spill file.
3. Measures average write (offload) and read (prefetch) time over several
   iterations and reports GB/s.
4. Performs a small sample integrity check.

## Project layout

```
gds_spill.py    # SpillManager + KvikIO / POSIX helpers
bench_spill.py  # Throughput micro-benchmark
README.md       # This file
```

## Design notes

- A single append-only spill file with 4 KiB-aligned offsets is used for
  simplicity.  A production system would want a free-list or file-per-tensor
  scheme and proper space reclamation.
- KvikIO's `CuFile.pwrite` / `pread` accept CuPy device arrays directly and
  decide, together with cuFile, whether the transfer uses the accelerated
  nvidia-fs path or a CPU-staged path.
- Compatibility mode is controlled by KvikIO's `compat_mode` setting
  (`AUTO` / `ON` / `OFF`).  The manager defaults to `AUTO` so that GDS is
  used when the platform allows it.
- No claims are made about absolute performance; always measure on the target
  machine and confirm the path with `gds_stats` if GDS acceleration is required.

## References

- NVIDIA KvikIO documentation: https://docs.rapids.ai/api/kvikio/stable/
- NVIDIA blog — reading data into GPU memory with GDS in Python:
  https://developer.nvidia.com/blog/how-to-read-data-into-gpu-memory-in-python-with-nvidia-gpudirect-storage/
- GPUDirect Storage overview and cuFile API reference (NVIDIA Magnum IO / GDS docs).

## License

Code in this directory is provided under the same terms as the parent
repository (BSD 2-Clause unless otherwise noted).  KvikIO, CuPy, CUDA and
related NVIDIA components remain under their respective licenses.


## SimCUDA offline runtime

The repository also contains the `simcuda` package for offline CUDA-shaped tensor testing and local LLM integration. This is a separate CPU-first software layer; it does not replace the existing KvikIO/cuFile GDS implementation described above.

- `REAL_CUDA`: optional CuPy operations after physical CUDA device discovery.
- `SIMULATED_CUDA`: NumPy operations on CPU; no GPU acceleration.
- `CPU_FALLBACK`: explicitly selected NumPy CPU execution.
- `NVME_STAGED`: filesystem spill/restore. The record separately reports best-effort NVMe identification; this label alone does not prove NVMe or GPUDirect Storage.

### Install and verify

```bash
python -m pip install -e ".[test]"
python -m pytest
python examples/offline_fixture.py
```

Optional inference adapters are installed separately:

```bash
python -m pip install -e ".[llm-llama]"          # GGUF / llama.cpp
python -m pip install -e ".[llm-transformers]"   # local safetensors / Transformers
```

### Local-only model use

Create a manifest for an already-present local model. The model SHA-256 must be independently obtained and reviewed; tokenizer and configuration paths, when provided, also require hashes. Directory hashes use sorted relative file names, a NUL separator, and each file's bytes.

```python
from simcuda import (
    ExecutionBackend, LocalModelManifest, SimCudaRuntime,
    LlamaCppEngine, execute_local_inference, plan_llm_runtime,
)

manifest = LocalModelManifest.load("models/manifest.json")
runtime = SimCudaRuntime(backend="simulated")
plan = plan_llm_runtime(manifest, runtime.backend, root=".")
print(plan.note)  # planning and validation only; no inference has run

engine = LlamaCppEngine()  # local GGUF only; optional dependency
result = execute_local_inference(manifest, engine, "Summarize this local document.", root=".")
assert result.executed
print(result.output)
```

For a safetensors directory, use `TransformersSafetensorsEngine` with the `llm-transformers` extra and a verified local tokenizer directory. That adapter sets `local_files_only=True`, `trust_remote_code=False`, and CPU device placement. Neither adapter downloads models. The selected inference engine is independent of the SimCUDA tensor backend; simulated tensors do not accelerate transformer inference. Both bundled adapters explicitly run on CPU and return `CPU_FALLBACK` in the inference result. Custom adapters must report `REAL_CUDA` only after independently verifying and using a physical CUDA device.

### Storage staging

`SpillStore` persists a SHA-256 checked sidecar index, enforces a live-byte quota, and uses atomic metadata replacement. Compaction publishes a new data generation through the metadata pointer so interrupted compaction can recover the prior generation. Multi-process concurrent writers are not supported. NVMe identification is best-effort via Linux sysfs; GPUDirect Storage is never inferred by this adapter and remains independently validated by the KvikIO/cuFile path.

### Verification boundaries

The SimCUDA workflow tests Python 3.10–3.12, compiles package sources, and builds/installs a wheel. CI environment variables request offline behavior for Hugging Face clients, but this is not an air-gap test. Physical RTX 3060 CUDA, actual GDS transfers, physical NVMe, network isolation, and end-to-end model inference remain separate acceptance tests requiring the corresponding hardware or local model artifacts.
