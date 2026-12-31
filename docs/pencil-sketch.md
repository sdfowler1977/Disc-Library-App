# Pencil sketch

In **Operations**, choose **Pencil sketch** to render still images (`PPM`,
`PNG`, `BMP`, `JPEG`) or video (`MP4`, `MOV`, `MKV`, including 16-bit and
variable-frame-rate sources) as deterministic graphite, colored-pencil, or
charcoal sketches while preserving alpha channels, frame timing, and audio
tracks.

## Command and RPC

The `--pencil-sketch` CLI command and the `pencil_sketch` MCP RPC tool accept
the same JSON object. Saved defaults are stored under the `pencil_sketch`
settings key (excluding per-run `source` and `output`).

```sh
disc-library --pencil-sketch '{"source":"still.ppm","output":"sketch.ppm","style":"graphite","line_strength":1.2,"hatch_density":1.5,"hatch_angle":45}'
disc-library --pencil-sketch '{"source":"clip.mov","output":"sketch.mov","style":"charcoal","detail":2.5,"workers":0,"accelerator":"auto"}'
disc-library --settings-set 'pencil_sketch={"style":"colored_pencil","color_retention":1.0}'
```

| Control | Default | Domain & Reference |
| --- | ---: | --- |
| `style` | `graphite` | `graphite`, `colored_pencil`, or `charcoal`. |
| `line_strength` | `1.0` | Finite `>= 0.0` (no upper ceiling). `0.0` disables outline ink; negative gain is invalid. |
| `hatch_density` | `1.0` | Finite `>= 0.0` (no upper ceiling). `0.0` sets infinite stroke spacing (no hatching); positive values set period `24.0 / hatch_density` px. |
| `hatch_angle` | `45.0` | Finite `[0.0, 180.0]` degrees. Exact ISO 80000-3 half-turn period (`pi rad = 180 deg`) of undirected parallel lines in `R^2`. |
| `detail` | `1.0` | Finite `>= 0.0` (no upper ceiling). `0.0..2.0` tapers box-blur radius `(2.0 - detail).round()` down to `0`; values above `2.0` add fine-contour contrast while keeping the edge threshold non-negative (`>= 0.0`). |
| `paper_texture` | `1.0` | Finite `>= 0.0` (no upper ceiling). Non-negative paper-grain amplitude with physical non-negative reflectance floor (`>= 0.0`). |
| `color_retention` | `0.5` | Finite `>= 0.0` (no upper ceiling). Scaled by style retention into the convex-combination unit interval `[0.0, 1.0]`. |
| `blend` | `1.0` | Finite `>= 0.0` (no upper ceiling). Controls quadratic stroke-edge falloff softening over the normalized unit interval `[0.0, 1.0]`. |
| `seed` | `0` | Unsigned 64-bit integer (`>= 0`, `u64` domain). Position-hashed grain stays temporally stable across video frames. |
| `workers` | `0` | Unsigned integer (`>= 0`). `0` selects the active resource-policy multicore baseline; positive counts are honored directly without clamping. |
| `accelerator` | `auto` | `auto`, `gpu`, `npu`, `simd`, or `cpu`. |
| `bitrate_kbps` | `8000` | Unsigned 32-bit integer `[0, 2^32 - 1]` (`u32::MAX` encoder ABI width). |

## Heterogeneous execution and multi-device sharding

- **Multicore CPU baseline (R4)**: `screen`, `screen_bytes`, and
  `screen_samples` all execute through the unified multicore band scheduler
  (`band_plan` + `sketch_bands`) and runtime-dispatched `f64` ITU-R BT.709-6
  vector luminance kernels (`AVX-512F`, `AVX2`, `SSE4.2`, `NEON`, scalar).
- **Multi-device GPU/NPU sharding (R20)**: Under `auto`, `gpu`, or `npu`, all
  verified eligible compute devices within the active R16 memory budget are
  ordered deterministically by measured headroom and memory residency. Image
  rows are partitioned proportionally across participating devices and
  dispatched concurrently with per-device pinning (`with_job_device`) and
  memory leases (unified/coherent pools are never double-counted).
- **Verification and device-loss recovery**: Every device shard readback is
  verified pixel-by-pixel against the deterministic ITU-R BT.709-6 reference.
  If a device fails, panics, or diverges, its shard fails over to a healthy
  verified peer device within budget or recovers deterministically on CPU
  while preserving all healthy device shards and assembling rows in exact
  order.

## Numeric bounds and exact reference values

Every fixed numeric bound retained in the pencil-sketch implementation cites
its exact standard, ABI, or mathematical reference:

| Bound / Clamp | Location | Exact Reference Value |
| --- | --- | --- |
| `hatch_angle in [0.0, 180.0]` | `src/pencil_sketch.rs`, `src/operation_contract.rs` | ISO 80000-3 plane angle half-turn period (`pi rad = 180 deg`): undirected parallel lines at `theta` and `theta + 180 deg` are geometrically identical. |
| `>= 0.0` non-negative controls | `src/pencil_sketch.rs`, `src/operation_contract.rs` | Non-negative mathematical domain for gains, frequencies, amplitudes, and radii (`0.0` = disabled/zero). |
| `bitrate_kbps in [0, u32::MAX]` | `src/operation_contract.rs` | Exact 32-bit unsigned integer field width (`0..=4_294_967_295`) in the container/encoder bitrate ABI. |
| `[0, width - 1]`, `[0, height - 1]` | `src/pencil_sketch.rs` (`box_blur`, `sketch_band`) | Exact zero-indexed pixel coordinate bounds for replicate-edge box blur and 3x3 Sobel boundary extension. |
| `[0.0, 1.0]` unit intervals | `src/pencil_sketch.rs` (`sketch_band`) | Exact normalized unit interval `[0, 1]` for ITU-R BT.709-6 luminance complement `1 - Y`, multiplicative stroke opacity (`1 - value >= 0`), ink coverage, stroke softening, and convex color-retention interpolation. |
| `paper_grain >= 0.0`, `edge_threshold >= 0.0` | `src/pencil_sketch.rs` (`sketch_band`) | Physical non-negative reflectance floor (`>= 0`) and non-negative gradient threshold (`>= 0`) so flat paper is never darkened. |
| `[0.0, 255.0]` (`u8`) / `[0.0, 65535.0]` (`u16`) | `src/pencil_sketch.rs` (`BytesBand`, `SamplesBand`) | Exact unsigned integer channel widths: 8-bit `0..=2^8 - 1` (`u8::MAX = 255`, IEC 61966-2-1 / PNG) and 16-bit `0..=2^16 - 1` (`u16::MAX = 65535`, PNG / QuickTime / Matroska). |
| `workers.min(items)` / `candidates.len().min(height)` | `src/pencil_sketch.rs` (`effective_workers`, `plan_device_shards`) | Exact combinatorial bound: nonempty disjoint pixel bands cannot exceed `items`, and nonempty row shards cannot exceed `height`. |
| `capacity_weight = (measured_headroom >> 20).max(1)` | `src/pencil_sketch.rs` (`ComputeCandidate::from_device_info`) | Exact MiB unit (`2^20 = 1_048_576` bytes) with minimum positive integer weight `1` so unmeasured headroom participates in proportional sharding without zero total weight. |
| `DEVICE_LUMA_F32_TOLERANCE = 8.0 * f32::EPSILON` | `src/pencil_sketch.rs` (`verify_device_luma_readback`) | IEEE 754-2019 binary32 (`f32::EPSILON = 2^-23`) worst-case 3-channel ITU-R BT.709-6 weighted-sum rounding bound (`~9.54e-7`), strictly below 16-bit half-LSB (`0.5 / 65535 ≈ 7.63e-6`). |
| `elapsed_us <= u64::MAX` | `src/pencil_sketch.rs` (`elapsed_micros_u64`) | Exact 64-bit unsigned integer field width (`2^64 - 1`) in `ExecutionReceipt::elapsed_us`. |
| SIMD vector widths `2`, `4`, `8` | `crates/disc-os-ffi/src/simd_kernels.rs` (`rec709_luma_f64`) | Exact hardware `f64` SIMD register lane widths: SSE4.2 / NEON 128-bit = 2 lanes, AVX2 256-bit = 4 lanes, AVX-512F 512-bit = 8 lanes; ITU-R BT.709-6 coefficients `(0.2126, 0.7152, 0.0722)`. |
| `PictureTiming` (`10^9 ns/s`, `10^6 us/s`, `u32::MAX`, `>= 3` boundaries, `<= 1 ns`) | `src/footage.rs` | Exact SI time units (`1 s = 10^9 ns = 10^6 us`), ISO/IEC 14496-12 32-bit `stts` `sample_delta` (`u32::MAX`), minimum 2 frames (3 boundaries) for variable frame duration, and 1 ns integer-division truncation tolerance. |
| `PrecisionVideoReader::open(source, 2)` | `src/picture.rs` (`pencil_sketch_operation`) | Minimum 2-frame cache ring enforced by `PrecisionVideoReader::open_budgeted` (1 active frame + 1 lookahead slot for zero-radius spatial sketching). |
