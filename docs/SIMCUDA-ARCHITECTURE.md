# SimCUDA offline runtime architecture

## Scope and truthful backend identity

SimCUDA is a CPU-first CUDA-shaped tensor API, optional physical CuPy dispatch, local artifact verification, local inference adapters, bounded filesystem staging, and a Pillow/NumPy GIF pipeline. It is not a CUDA driver, PTX compiler, general GPU emulator, or transformer accelerator.

| Backend | Actual behavior | Evidence required |
|---|---|---|
| `REAL_CUDA` | CuPy operations on a discovered physical CUDA device | CuPy device query and successful device operation |
| `SIMULATED_CUDA` | NumPy operations on CPU with a virtual device description | Runtime report and operation records |
| `CPU_FALLBACK` | Explicit NumPy CPU operations | Runtime report and operation records |
| `NVME_STAGED` | Tensor bytes staged through a filesystem file | Spill record and SHA-256 restore check; NVMe is reported separately |

The display-driver virtual framebuffer is a display/testing integration, never a compute device. NULLMOTH and adjacent repositories remain read-only descriptors unless a separately pinned and explicitly configured adapter is implemented.

## Runtime and tensor lifecycle

The runtime supports allocation, addition, matrix multiplication, ReLU, softmax, synchronization, and explicit release. Shapes and numeric dtypes are validated. Addition requires equal shapes; matrix multiplication validates rank and inner dimensions. Allocation accounting changes only after successful allocation. A released tensor handle is invalidated and cannot be reused. Every operation record includes its actual backend.

The optional CuPy probe requires an importable CuPy package, at least one CUDA device, and a successful device-properties query. Explicit CUDA selection fails if that probe fails. CuPy remains optional. No CUDA behavior is inferred from display devices or storage staging.

## Offline model artifacts

`LocalModelManifest` accepts GGUF files or safetensors files/directories. The model requires a 64-character SHA-256 digest. Optional tokenizer and configuration artifacts require both a path and digest. Directory hashes are deterministic: sorted relative file names, a NUL byte, then file contents for each file. Symlinked paths, path traversal, unsupported formats, missing artifacts, malformed hashes, and digest mismatches fail closed.

Example manifest:

```json
{
  "model_path": "models/tiny.gguf",
  "sha256": "REPLACE_WITH_VERIFIED_64_HEX_SHA256",
  "format": "gguf",
  "tokenizer_path": "models/tokenizer",
  "tokenizer_sha256": "REPLACE_WITH_VERIFIED_TOKENIZER_TREE_SHA256"
}
```

`inventory_local_models([...])` inspects only explicitly supplied manifest paths and reports each as verified or invalid; it does not recursively scan arbitrary directories or download anything. A hash establishes identity relative to the supplied manifest; it does not establish that a model is safe or trustworthy. Do not load pickle-based model artifacts. The manifest example is a template, not a usable hash.

## Inference-engine boundary

Planning (`plan_llm_runtime`) verifies files and reports a proposed backend. It does not load a model or claim inference. `execute_local_inference` verifies again, calls an explicit `LocalInferenceEngine` adapter to load the local artifact, calls its inference method, and returns `executed=True` only after a text result is returned. The result also records the engine-reported execution backend; both bundled adapters explicitly use `CPU_FALLBACK`.

- `LlamaCppEngine`: optional `llama-cpp-python` adapter for local GGUF files.
- `TransformersSafetensorsEngine`: optional `torch`, `transformers`, and `safetensors` adapter for a local safetensors directory and verified tokenizer directory. It uses `local_files_only=True`, `trust_remote_code=False`, and CPU placement.
- Custom engines must implement the same explicit adapter contract and must not download or execute untrusted remote code.

Install optional adapters using `.[llm-llama]` or `.[llm-transformers]`. Provision dependencies and model files separately, preferably from a reviewed offline wheelhouse. The tensor backend and inference engine are separate: selecting `SIMULATED_CUDA` does not accelerate either adapter. Actual GPU inference requires an independently configured engine build and hardware verification.

## Storage staging and recovery

`SpillStore` writes payload bytes, flushes and fsyncs them, then atomically replaces a JSON sidecar index. The index stores offsets, shapes, dtypes, lengths, and SHA-256 digests. On restart, metadata is validated against the selected data generation and file length. Corrupt or incomplete metadata fails closed; payload hashes are checked before restore.

A live-byte quota is enforced. Cleanup updates metadata and compacts live records into a new data generation. The atomic metadata pointer is the compaction commit point: a crash before pointer replacement leaves the previous generation authoritative; a crash afterward leaves the new generation authoritative. Orphan generation files may require operator cleanup. Concurrent multi-process writers are not supported. Secure deletion, encryption, eviction, and multi-process locking are not provided.

NVMe identification is best-effort on Linux using the mounted device's sysfs path. `is_nvme` is reported separately from `NVME_STAGED`. GPUDirect Storage is not detected or claimed by SimCUDA. The existing KvikIO/cuFile implementation remains the authoritative GDS path and must be tested with its own counters and hardware.

## GIF pipeline

`simcuda.media` uses Pillow and NumPy on CPU. It decodes local files and byte streams, composites frames to full-canvas RGBA, preserves per-frame durations and loop metadata, enforces frame-count and canvas-pixel limits, validates transform output, encodes GIF, and supports round-trip re-decoding. Palette quantization means exact RGB identity is not guaranteed. GIF alpha/transparency is quantized to GIF's palette/transparency model; callers should test their own transparency/disposal use cases. No GPU acceleration is claimed.

## Offline and security controls

Normal model validation and inference use only supplied local paths. No automatic downloads, telemetry, shell execution, model-supplied Python execution, or remote-code trust are implemented. The Transformers adapter explicitly disables remote code and remote file lookup. CI sets Hugging Face offline/telemetry environment variables, but those variables alone do not demonstrate network isolation. A physical air-gap test requires OS/container network isolation plus independent observation.

## Minimal offline fixture

Run `python examples/offline_fixture.py` to create a temporary local fixture file, compute its SHA-256, verify it, and print the simulated backend plan. The fixture is deliberately not a valid language model; this example demonstrates local validation and planning only, not inference. No model is downloaded.

## Reproducible checks

```bash
python -m pip install -e ".[test]"
python -m pytest
python -m compileall -q simcuda
python -m pip wheel --no-deps --no-build-isolation --wheel-dir dist .
```

GitHub Actions runs the suite on Python 3.10, 3.11, and 3.12, compiles package sources, and builds/installs a wheel. Hardware acceptance remains separate:

- RTX 3060 physical CUDA: NOT VERIFIED until run on the target GPU.
- GPUDirect Storage: NOT VERIFIED until cuFile/KvikIO path and GDS counters independently confirm it.
- Physical NVMe: NOT VERIFIED unless the host's device identification is confirmed.
- End-to-end local LLM inference: NOT VERIFIED until an actual local model and engine execute.
- Physical air-gap: NOT VERIFIED until network isolation is demonstrated.
