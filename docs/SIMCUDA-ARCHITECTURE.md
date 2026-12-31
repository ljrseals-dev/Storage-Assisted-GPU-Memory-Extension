# SimCUDA Offline LLM Runtime

## Purpose and limits

SimCUDA exposes a small CUDA-shaped tensor API for offline development, deterministic testing, and runtime planning. In simulation mode it executes supported operations with NumPy on the CPU. It is not a CUDA driver, does not create a physical GPU, does not compile PTX, and does not accelerate transformer inference.

Supported operations: allocation, addition, matrix multiplication, ReLU, softmax, and synchronization. Unsupported features must raise an explicit error or use a separately identified CPU fallback.

## Execution labels

- REAL_CUDA: CuPy imported, a CUDA device was queried successfully, and operations dispatch to CuPy.
- SIMULATED_CUDA: CUDA-shaped operations execute with NumPy on the CPU.
- CPU_FALLBACK: explicitly selected CPU execution path.
- NVME_STAGED: tensor bytes were staged through a caller-selected filesystem path. This does not prove the path is NVMe or that GPUDirect Storage was used.

## Operating modes

1. Offline: no model download is performed. Local model/tokenizer artifacts are verified against a caller-provided SHA-256 manifest.
2. Air-gapped: tests/runtime do not access the network. Model acquisition and dependency provisioning are external explicit steps. A local wheelhouse and dependency lockfile are recommended.
3. Hardware accelerated: optional CuPy dispatch is selected only after physical device discovery. CUDA driver/runtime compatibility remains the host operator's responsibility.

## LLM integration boundary

plan_llm_runtime verifies local model files and describes the tensor backend. It does not load GGUF, safetensors, or transformer weights and does not implement a tokenizer or inference engine. Connect it to a separately installed, pinned local engine such as llama.cpp or a compatible Transformers runtime. NumPy simulation is never a GPU inference substitute.

## Storage integration

SpillStore writes contiguous tensor bytes to an explicitly selected file, records shape/dtype/offset and SHA-256, and verifies integrity before restore. This is a correctness prototype, not a production allocator: it has no eviction policy, quotas, crash recovery journal, encryption, multi-process locking, or guaranteed secure deletion. Existing GDS/KvikIO remains separate and must independently report GDS versus POSIX compatibility.

## Adjacent repository adapters

- NULLMOTH delivery kit: read-only capability/reporting adapter. It does not change NvmCal, pinned upstream source, firmware, kexts, or acceptance evidence.
- Storage-Assisted-GPU-Memory-Extension: optional explicit tensor spill bridge. Real GDS remains controlled by the existing KvikIO/cuFile path and its own validation.
- display-driver: telemetry-only integration. QEMU framebuffer modes do not expose CUDA compute and are not treated as GPUs.

## Security and determinism

No automatic downloads, telemetry, shell execution, model code execution, or driver installation. Verify model hashes before use. Never load untrusted pickle-based model artifacts. A hash proves file identity relative to the supplied manifest, not safety or provenance.

## Acceptance

Run python -m pip install -e ".[test]" and pytest. Air-gap validation should additionally run tests in a network-disabled container and inspect host-level network telemetry. Actual CUDA parity, GDS transfers, and LLM engine inference require separately provisioned hardware and are not proven by CPU CI.

## GIF image pipeline

The GIF media workflow is implemented in `simcuda.media` using Pillow and NumPy on the CPU. `decode_gif` reads local GIF bytes/files only, composites frames to RGBA, preserves per-frame durations and loop metadata, and enforces configurable frame-count and canvas-pixel limits. `transform_frames` applies a caller-supplied transform with strict output shape/dtype validation; `grayscale` is a deterministic example. `encode_gif` writes a new animation and can also return the encoded bytes. No URL fetching, model download, telemetry, shell execution, or CUDA acceleration is involved in this image path.

Example:

```python
from simcuda.media import decode_gif, grayscale, encode_gif

animation = decode_gif("input.gif", max_frames=120, max_pixels=8_000_000)
processed = grayscale(animation)
encode_gif(processed, "output.gif")
```

Pillow's GIF encoder quantizes frames to the GIF palette, so round-trip pixel values may be quantized; tests assert frame count, timing, loop metadata, dimensions, and grayscale channel equality rather than exact RGB identity.
