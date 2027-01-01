# Frame Accelerator & Unified Multi-Architecture VSR Runtime (Current SOTA)

Updated: 2026-12-24 (PR #1 – PR #40 merged on `master`).
See **[../BUILD_PLAN.md](../BUILD_PLAN.md)** for the full workspace build plan and agent handoff rules.

## Unified Multi-Architecture Video Super-Resolution (`src/vsr_engine.rs`)

Disc Library runs **one causal 0-lookahead pure-Rust VSR runtime** shared identically across DVD/Blu-ray intake, the Universal File Converter, Basic Live Capture, Professional Studio (OBS) Live Capture/Streaming, and `disc-node` workers. It supports four `.safetensors`-backed neural architectures (auto-selected by hardware profile or explicitly overridden in Professional Mode via `upscale.vsr_architecture`):

1. **`SRVGGNetCompact` (`srvgg`)**:
   - Single fused 34-layer `3→64→…→64→48` graph keeping all intermediate activations, biases, and per-channel PReLUs **entirely on the accelerator** (Windows Hexagon QNN HTP FP16 `O3 + DLBC + max VTCM`, Windows DirectML persistent D3D12 graph, Linux CUDA `sm_50+` 16×16 shared-memory tiled PTX kernel, or AVX2+FMA/NEON Winograd CPU).
   - Paired with **Temporal Neural VSR** (`src/temporal_vsr.rs`, `max_span=6`, 12-core quarter-pixel optical flow + fused bicubic/detail warp + zero-loss active letterbox auto-crop + duplicate-frame skip): live-verified at **49.37 fps (`20.26 ms/frame`, `47.93 dB` PSNR)** vs every-frame 34-layer FP16 AI on real `DUNE` DVD frames on Snapdragon X Elite (`6.18×` faster than every-frame NPU).
2. **`RecurrentMultiFrame` (`recurrent_npu` — `npu-sr` / BasicVSR-lite class)**:
   - Wires `sr_engine::RecurrentSrEngine` with occlusion-gated multi-frame temporal feature folding prior to neural SR; auto-selected on Snapdragon X Elite / X2 Hexagon NPU profiles.
3. **`DeformableMamba` (`deformable_mamba` — BasicVSR++ / MambaVSR class)**:
   - 9-tap bilinear deformable temporal alignment + 4-way linear-time selective state-space Mamba scan for archival fidelity with zero generative hallucination; ideal for RTX 3090/4090/5090 & DGX Spark.
4. **`StreamingDiffusion` (`streaming_diffusion` — FlashVSR / InfVSR / STAR class)**:
   - Bounded rolling causal KV-cache sparse attention + one-step Tiny Conditional Decoder + STAR Dynamic Frequency Fidelity Lock for 480p → 4K cinema texture over unbounded movies and 24×7 live streams on 24 GB+ discrete GPUs and DGX Spark GB10 (128 GB UMA).

## Dynamic Device Discovery & Hardware Profiles

- **Windows ARM64 / Snapdragon X Elite & X2 (`crates/disc-os-ffi/src/compute/npu_package.rs`, `npu_graph.rs`)**:
  - Dynamically discovers the newest OS-installed Windows ML Qualcomm QNN Execution Provider package from `HKCU` AppModel Repository Packages (`QnnHtp.dll` + `QnnHtpV73Stub.dll` / `V79` / `V81` — **zero bundled DLLs**). Live-verified upgrading Snapdragon X Elite automatically to `Microsoft.WinML.Qualcomm.QNN.EP.Framework.2_2.2510.57.0` (`core=2.40.0 / backend=5.51.0`).
  - Silences direct C stdout preparation logs by default so CLI JSON stays pure (`DISC_LIBRARY_QNN_LOG=verbose` opts into verbose diagnostics).
  - Avoids NPU+iGPU simultaneous LPDDR5X/TDP contention on unified-memory SoCs while overlapping Stage-1 decode, Stage-2 NPU inference, and Stage-3 parallel PixelShuffle/BT.709/CAS/TemporalAccumulator/CABAC H.264 encode.
- **Windows x64 & ARM64 GPU (`crates/disc-os-ffi/src/compute/execution.rs`)**:
  - DXCore + D3D12 + persistent DirectML execution resources (reused command queue, allocator, list, fence, descriptor heap, binding table, GPU buffers, and 64K FP16 LUT readback) eliminating per-frame D3D12 overhead on RTX 3090/4090/5090 and integrated GPUs.
- **Linux x86_64 & ARM64 GPU (`crates/disc-os-ffi/src/compute/driver.rs`, `compute.rs`)**:
  - Runtime-loaded `libcuda.so.1` with forward-compatible `sm_50+` PTX kernels (`conv3x3_bias_prelu`, `gemm_f32`, `deformable_align_f32`) and per-device `HashMap<Device, Arc<Mutex<CachedCudaModel>>>` for zero-contention multi-GPU (dual RTX 3090 / 4090 / 5090) and **NVIDIA DGX Spark GB10 (128 GB UMA)** scaling.
- **Passive vs. Live Device Queries & Isolated DSP Probing (`src/accelerator.rs`, `crates/disc-os-ffi/src/signal.rs`)**:
  - Desktop GUI paint and Settings click paths use passive `accelerator::cached_devices()` and `accelerator::status()`, which read only already-published snapshots without initiating hardware probes, blocking on `Local\DiscLibraryNpuMutex`, or spawning a DSP probe worker.
  - Live queries (`accelerator::probe()`, `accelerator::devices()`, `accelerator::refresh_signal()`, `settings_registry::discover_compute_devices()`) run DSP driver probing inside an isolated child worker process (`--disc-signal-probe-worker`) so a wedged Windows `LoadLibraryExW` on `libcdsprpc.dll` cannot hold the host process loader lock (`LdrpLoaderLock`).
  - Each isolated DSP probe is time-bounded to `10 s` (`disc_os_ffi::signal::PROBE_TIMEOUT`, matching the Linux kernel FastRPC DSP driver `drivers/misc/fastrpc.c` `fastrpc_wait_for_response` completion timeout of `10 * HZ`), using `CDSP_UNSIGNED_MODULE_REQUEST = 2` (published DSP RPC `remote.h`). Wait calls clamp to OS ABI bounds (`u32::MAX - 1` ms below `INFINITE = 0xFFFF_FFFF` in `winbase.h` with `CREATE_NO_WINDOW = 0x0800_0000` on Windows; IEEE Std 1003.1 `poll(2)` `1..=i32::MAX` ms, Linux `<asm-generic/unistd.h>` `SYS_PIDFD_OPEN = 434`, and POSIX `<limits.h>` / `<linux/limits.h>` `PIPE_BUF = 4096` bytes on Unix). On timeout or any wait error, the worker process is terminated and reaped, DSP is reported unavailable with a scoped reason while CPU/GPU/NPU remain usable, single-flight deduplication prevents concurrent callers from spawning duplicate workers, and a `60 s` post-failure cooldown (`disc_os_ffi::signal::PROBE_FAILURE_COOLDOWN`, matching WDDM Timeout Detection and Recovery `TdrLimitTime` default `60` seconds under `HKEY_LOCAL_MACHINE\System\CurrentControlSet\Control\GraphicsDrivers\TdrLimitTime`) prevents repeated probes from accumulating blocked work while still recovering automatically when the driver changes, the cooldown elapses, or refresh runs.
- **Shutdown-Cancellable & Bounded In-Flight NPU Sessions (`crates/disc-os-ffi/src/compute/npu_lock.rs`, `npu_graph.rs`)**:
  - Cross-process NPU ownership (`Local\DiscLibraryNpuMutex` on Windows, `flock(2)` lockfile on Unix) and contention backoff waits wake immediately when process shutdown (`SIGINT`/`SIGTERM` via POSIX async-signal-safe self-pipe, Windows console ctrl events via manual-reset Win32 Event) or explicit cancellation is requested.
  - Blocking NPU driver calls (`open`, graph compile/execute, teardown) execute on a dedicated session worker thread while the caller thread retains ownership of `NpuSessionLock` and `StdoutSilence`. If shutdown arrives while a driver call is blocked, the caller signals cooperative cancellation and waits at most `NPU_SHUTDOWN_GRACE_MS = 2,000 ms` (exact reference: Microsoft Windows WDDM Timeout Detection and Recovery default preemption threshold `TdrDelay = 2` seconds, Microsoft Learn *TDR Registry Keys*, leaving 3,000 ms of headroom inside the 5,000 ms Windows `HandlerRoutine` `CTRL_CLOSE_EVENT`/`CTRL_SHUTDOWN_EVENT` exit deadline). If the driver remains wedged past that grace deadline, the worker thread is detached safely (all buffers transferred to the worker are owned), `StdoutSilence` and `Local\DiscLibraryNpuMutex` are released immediately, normal CPU fallback remains preserved when not shutting down, and process exit completes cleanly without leaving `Local\DiscLibraryNpuMutex` held.
  - OS wait-API numeric ceilings cited in code: POSIX `poll(2)` finite non-negative timeout ceiling `i32::MAX` (`2^31 - 1` ms; negative values request infinite wait), Microsoft Win32 `WaitForSingleObject`/`WaitForMultipleObjects` finite `DWORD` ceiling `INFINITE - 1` (`0xFFFF_FFFE` ms; `INFINITE = 0xFFFF_FFFF` disables the timeout), and Unix `flock(2)` re-check step reusing the existing `NPU_BACKOFF_MS[0]` (`25 ms`) base contention interval.

## Memory and device selection

Standard limits host memory and each device-local heap to half of measured
capacity. A smaller configured host limit still applies. Performance mode
reserves 2 GiB per pool by default, retaining at least the Standard allowance.
A saved uncapped setting removes the user limit within the selected mode. YOLO
lifts software ceilings. All modes honor allocation failures and current
physical availability. A shared device spends the same host allowance as
resident modules, concurrent jobs and staging buffers.

An explicit device selection applies to every tile. Automatic selection can
retry a compatible device after fresh admission. The execution record identifies
the selected device and any fallback. Settings reads the latest published
inventory while a worker refreshes it. A missing or expired pressure sample
means unknown headroom. A process budget and physical free memory are distinct
measurements.

## Kernel dispatch receipts

`--accel-kernels` and the served `accel_kernels` operation return
`receipt.total_dispatches` and up to 128 row-major tile records per request.
Repeat the dispatch with `receipt_offset` set to the previous `next_offset`
to inspect another page. Each request executes the full operation. A null
`next_offset` marks the last page.

For cancellable work, include a numeric `job_id` in the dispatch. Send
`{"action":"cancel","job_id":37}` to the same server from another connection
for a job numbered 37. Cancellation is cooperative. The job releases its
reservations and identifier when execution unwinds.

## Command Line & Diagnostics

```text
--hw-verify [--quick]
--vsr-status
--accel-probe [--accelerator auto|npu|gpu|cpu|dsp|gpu:ID|npu:ID]
--accel-bench INPUT.ppm --out DIRECTORY [--scale N] [--backend auto|cpu|gpu|npu|dsp|gpu:ID|npu:ID]
--accelerator auto|npu|gpu|cpu|dsp|gpu:ID|npu:ID
--accel-tile N
--accel-halo N
--accel-budget-ms MS
--upscale-mode auto|fast|smart|max
--upscale INPUT.rgb OUTPUT.rgb WxH OWxOH [--weights FILE] [--grain-mode off|remove|preserve|synthesize]
--denoise-grain INPUT.rgba OUTPUT.rgba WxH off|remove|preserve|synthesize
```

## Standard & Professional Settings (`studio.json`)

- **Standard & Pro**: `upscale.mode` (`auto` | `fast` | `smart` | `max`), `upscale.quality_intent`, `upscale.capture_live_vsr`, `denoise_grain.mode` (default `off`).
- **Professional Mode Fine-Tuning**: `upscale.vsr_architecture`, `upscale.temporal_span`, `upscale.temporal_motion_threshold`, `upscale.letterbox_crop`, `upscale.cas_strength`, `upscale.temporal_strength`, `upscale.recurrent_weight`, `upscale.occlusion_margin`, `upscale.diffusion_kv_window`, `upscale.frequency_lock`, `upscale.capture_latency_budget_ms`, `upscale.weights_path`, `enc.rate_control`, `enc.bitrate_kbps`, `enc.qp`, `enc.qp_min`, `enc.qp_max`.

## Local JSON-RPC / MCP

With MCP enabled (`--serve 18767`, bearer-authenticated `/mcp`), clients can call `accelerator.probe`, `accelerator.select`, `accelerator.bench`, and `denoise_grain.process`.
