# Continuous-scale upscaling

In Operations, choose **Continuous-scale upscaling**, supply the source and output paths, and enter the exact pixel width and height. The two axes are independent. A 720 × 480 source can go straight to 1365 × 767. Choose the desired aspect ratio when setting the dimensions.

The same operation is available as `continuous_scale_upscaling` through the served interface. The following command uses its direct input object.

```sh
disc-library --continuous-scale-upscaling '{"source":"scene.mov","output":"larger.mov","width":1365,"height":767,"detail_strength":0.55,"antialiasing":true,"workers":0,"accelerator":"auto"}'
```

| Input | Meaning |
| --- | --- |
| `source`, `output` | Paths for this run. The output extension selects the file format. |
| `width`, `height` | Positive destination dimensions in pixels. Both are required unless set in preferences. |
| `detail_strength` | Blend from 0 for a cubic transition to 1 for the full quintic edge correction. Defaults to 0.5. |
| `antialiasing` | Enabled by default. Integrates the reconstructed signal over the destination footprint on each changed axis. Switch it off for centre samples. |
| `workers` | Zero selects the CPU budget for the active memory mode. A positive integer requests exactly that many workers. Automatic Performance and YOLO use all available CPU cores. |
| `accelerator` | Compute route (`auto`, `gpu`, `npu`, `simd`, `cpu`). Defaults to `auto`, which schedules compatible GPU/NPU accelerators or runtime-dispatched multicore CPU SIMD (`AVX-512F`, `AVX2+FMA`, `AVX2`, `SSE4.2`, `SME2/SVE2`, `SVE`, `NEON`) with deterministic multicore CPU fallback. |
| `overwrite` | Off by default. Allow atomic replacement of this particular output only after a successful export. |

Use the same keys under `continuous_scale_upscaling.` in Settings for dimensions, detail, antialiasing, workers and accelerator. A saved dimension of zero clears its default. Explicit request fields take precedence. For example, `disc-library --settings-set continuous_scale_upscaling.workers=6` selects six workers, and `disc-library --settings-set continuous_scale_upscaling.accelerator=simd` selects CPU SIMD directly. Paths and permission to replace a file belong to each request.

Every run returns an `execution` measurement object reporting `requested`, `selected`, `device_name`, `device_class`, `cpu_isa`, `workers`, `unified_memory`, `resident_bytes`, `transfer_bytes`, `memory_mode`, `precision`, `elapsed_us`, `fallback`, and `discovered_accelerators`.

## Media and precision

- Still inputs use the picture readers for PNG, JPEG, BMP, PNM, PAM, PFM, TIFF, TGA, QOI, PCX, WebP and DPX. PNG keeps straight alpha. P6 PPM is available for RGB. Sources above eight bits export as sixteen bits. PNG display and colour chunks survive a PNG round trip.
- Timed input uses the precision reader for MP4, MOV, Matroska and AVI. MOV and MP4 carry independent lossless PNG samples. Use a player with support for PNG video. The built-in viewer decodes individual samples. The movie sample entry has 16-bit width and height fields and a 32-bit byte count per frame.
- MP4 and MOV retain presentation intervals, track orientation, pixel aspect ratio, audio track selection, supported subtitles and chapters. Picture offsets on the track clock retain submillisecond precision. The writer copies AAC-LC, AC-3, lossless audio and PCM packets with their durations. PCM byte order follows the destination sample entry. Matroska chapters carry over and AAC-LC and AC-3 stream by packet. AVI audio uses the existing budgeted decoder, one track at a time. Unsupported audio causes a local error before publication.
- Each frame uses the same spatial map, with no frame synthesis or retiming. Conversion to light precedes premultiplication for standard RGB, high-definition video, PQ and HLG. The renderer accumulates in double precision, divides by coverage and quantizes once. Transparent colours cannot contribute to visible neighbours.
- Rows leave the workers in order with backpressure from the sink. Still exports stream rows into the staged file. Movie exports reuse one encoded sample buffer and a bounded decoded frame cache. Sample indexes scale with duration. Cancellation from the panel or served request drops the staged output.

## Reconstruction and research references

[Learning Continuous Image Representation with Local Implicit Image Function](https://arxiv.org/abs/2012.09161) motivates querying the local image at continuous coordinates. Here a knot is a measured value with two tangents. Adjacent patches share both values and derivatives. The coordinate along each axis is `(destination_index + 0.5) × source_length / destination_length − 0.5`. Constant extension covers half-pixels at the border.

[A Method for Constructing Local Monotone Piecewise Cubic Interpolants](https://doi.org/10.1137/0905021) motivates the local harmonic-mean tangents. They vanish at a reversal or plateau. The correction to the cubic transition is proportional to `3t²(1−t)²(2t−1)`. The correction is shared between the two tangent terms so that a linear ramp is unchanged. This is an analytic reconstruction and requires no learned weights.

[Enhancing Multi-Scale Implicit Learning in Image Super-Resolution with Integrated Positional Encoding](https://arxiv.org/abs/2112.05756) motivates treating an output pixel as an area. Splitting its footprint at lattice knots lets three-point Gaussian quadrature integrate each degree-five piece exactly up to floating-point roundoff. The footprint includes every intersected cell even on a strongly reduced axis.

[VideoINR](https://arxiv.org/abs/2206.04647) studies continuous spatial and temporal queries. This operation holds the temporal coordinate at each source presentation time and varies the spatial grid. Independent frame reconstruction avoids motion estimation, temporal mixing and future-frame lookahead.

The [PNG specification](https://www.w3.org/TR/png-3/#11cICP) defines colour signalling and the accompanying mastering display and content light level chunks. The reader accepts both the standard `mDCV` and `cLLI` names and the older mixed-case spellings found in existing material.
