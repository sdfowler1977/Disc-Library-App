# Oil paint effect

Open **Operations → Oil paint effect** and choose a still picture or a movie. **Paint** lays multi-scale directional brush strokes over the picture, recolorizes the paint toward a palette extracted from the picture itself, and raises an impasto brush relief field under raking gallery light. The painted picture and its receipt report the measured strokes, the extracted palette and the executed brush geometry. Keep the source and the output at distinct paths.

## Command line and served operations

```sh
disc-library --oil-paint-effect '{"source":"portrait.ppm","output":"portrait-oil.avif","brush_size":12,"stroke_length":28,"brush_layers":3}'
disc-library --oil-paint-effect '{"source":"clip.mp4","output":"clip-oil.mp4","temporal_smoothing":0.75,"spacing":2.0}'
disc-library --settings-set 'oil_paint_effect={"palette_colors":16}'
```

The served tool is `oil_paint_effect`. Supply the same JSON object with `tools/call` arguments; the served surface paints bit-identical pictures and reports the identical receipt as the command line.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Local still picture or clip path |
| `output` | Required | PNG, PPM, PAM, BMP, JPEG, TIFF, WebP, AVIF, QOI, TGA, Farbfeld, JPEG 2000, DDS, Radiance HDR still or MOV/MKV/MP4 clip destination |
| `brush_size` | 8 | Brush width in pixels, at least one |
| `stroke_length` | 24 | Stroke length in pixels, at least one |
| `brush_layers` | 3 | Coarse-to-fine brush layers, at least one |
| `palette_colors` | 16 | Perceptual palette swatches to extract, at least two |
| `palette_strength` | 0.35 | Share of the palette recolorization, 0 to 1 |
| `paint_relief` | 0.45 | Share of the impasto relief shading, 0 to 1 |
| `light_angle` | 45 | Raking gallery light angle in degrees, any finite angle |
| `detail` | 0.35 | Share of picture detail retained in each stroke, 0 to 1 |
| `canvas_texture` | 0.25 | Share of the linen canvas weave over the paint, 0 to 1 |
| `canvas_grain` | 8 | Canvas weave grain cell width in pixels, at least one |
| `blend` | 0.85 | Share of the painting replacing the source picture, 0 to 1 |
| `directions` | 24 | Contour directions read from the structure tensor, at least one |
| `anisotropy` | 0.85 | Share of brush elongation along the contour, 0 to 1 |
| `temporal_smoothing` | 0.65 | Share of the previous frame's palette and stroke field retained per clip frame, 0 to 1 |
| `spacing` | 0.75 | Lattice spacing as a share of the brush width, at least 0.25, with no operational ceiling |
| `seed` | 1 | Brush placement seed |
| `workers` | 0 | Zero uses all available logical CPUs; a positive count sets the worker pool |
| `accelerator` | auto | auto, gpu, npu, simd or cpu |
| `accelerator_min_edge` | 0 | Minimum picture edge in pixels eligible for accelerator dispatch; zero disables the cutoff |
| `jpeg_quality` | 92 | JPEG encoder quality, 1 to 100 |
| `jpeg_subsampling` | 444 | JPEG chroma sampling: 444, 422 or 420 |
| `bitrate_kbps` | 0 | Clip bitrate request |

The settings registry stores the operation under `oil_paint_effect` with the `jpeg_quality` and `jpeg_subsampling` defaults. Explicit requests override saved settings.

## Control bounds and references

Every fixed numeric bound in the operation cites its exact reference value here and in the code. Bounds without a published, standard, or definitional reference were removed.

| Control | Bound | Exact reference value | Basis |
| --- | --- | --- | --- |
| `brush_size`, `stroke_length` | at least 1 | 1 pixel | Discrete image-grid floor: one pixel is the smallest brush and shortest stroke the pixel grid represents |
| `brush_layers` | at least 1 | 1 layer | Minimum single painting layer; coarse-to-fine layers scale dyadically from layer 0 |
| `palette_colors` | at least 2 | 2 swatches | Minimum distinct swatches required to form a multi-colour palette |
| `canvas_grain` | at least 1 | 1 pixel | Smallest weave cell represented on the pixel grid |
| `directions` | at least 1 | 1 direction | Minimum angular partition dividing a full turn (`2π / directions`) |
| share controls (`palette_strength`, `paint_relief`, `detail`, `canvas_texture`, `blend`, `anisotropy`, `temporal_smoothing`) | 0 to 1 | 0 and 1 | Unit interval `[0, 1]`: 0 = none, 1 = full |
| `spacing` | at least 0.25, no ceiling | 0.5 and 1 | Half of the smallest demonstrated grid-spacing factor (`0.5`; see Research references). No operational ceiling is imposed above it because the 1-pixel lattice floor bounds the densest packing |
| `light_angle` | finite | IEEE 754 finite | Any finite real angle in degrees |
| `jpeg_quality` | 1 to 100 | 1 and 100 | ITU-T T.81 JPEG quality scale |
| `workers`, `seed`, `accelerator_min_edge`, `bitrate_kbps` | at least 0 | 0 | Natural non-negative integer floor; `workers` 0 selects automatic capacity and `accelerator_min_edge` 0 disables the small-image cutoff |

## Engine, codec, and kernel numeric bounds

Every fixed numeric bound, clamp, minimum, maximum, and truncation in the engine, still/video I/O, and SIMD kernels cites its exact reference value in both code and this table:

| Quantity | Value | Exact reference basis |
| --- | --- | --- |
| Brush, stroke, and lattice spacing floor in `layer_schedule` | 1 pixel | Discrete image-grid unit; bounds densest stroke packing for any `spacing` |
| Coarse-to-fine scale schedule | 0.5 per layer | Dyadic halving factor `1/2` per brush layer (see Research references) |
| `WEIGHT_SCALE`, `HEIGHT_SCALE` | 4096 (`2^12`) | 12-bit fractional fixed-point unit (`1 << 12`) for worker-count-independent deterministic accumulation |
| `DEFAULT_ACCELERATOR_MIN_EDGE` | 0 pixels | Natural floor; no default small-image cutoff |
| `DEFAULT_WORKER_STACK_BYTES` | 2 MiB (`2,097,152` bytes) | Rust standard library `std::thread` default thread stack size (honours `RUST_MIN_STACK` when set); used with `size_of::<(usize, usize)>()` to reject overflowing or physically impossible worker counts |
| sRGB channel domain and transfer constants | `[0, 1]`; `0.04045`, `0.0031308`, `12.92`, `0.055`, `1.055`, `2.4` | IEC 61966-2-1 sRGB standard range and transfer function |
| OKLab palette histogram grid | `16 × 16 × 16 = 4096` cells | 4-bit (`2^4 = 16`) uniform quantization per OKLab axis over each picture's measured `[min, max]` extent, with no fixed gamut clamp |
| Normalized ratio and share clamps (`coherence`, `ramp`, `confident`, `opacity`, `weave`, `s`, `hold`) | `[0, 1]` | Mathematical unit interval `[0, 1]` (eigenvalue coherence, normalized gradient ramp, full-deposit opacity `w / WEIGHT_SCALE`, convex weave combination) |
| Output integer sample domains | `[0, 255]`, `[0, 65535]`, `[0, scale]`, `[-1, 1] → ±32767` | Unsigned 8-bit (`2^8 - 1`), unsigned 16-bit (`2^16 - 1`), and signed 16-bit PCM (`2^15 - 1`) sample formats |
| Image and band coordinate bounds | `[0, width - 1]`, `[0, height - 1]`, `[top, bottom)` | Discrete picture and horizontal-band index limits |
| Floating-point degeneracy floors | `f32::EPSILON` (`2^-23`), `f64::EPSILON` (`2^-52`) | IEEE 754 binary32 and binary64 machine epsilons |
| Receipt elapsed microsecond saturation | `u64::MAX` (`2^64 - 1`) | 64-bit unsigned integer upper bound |
| Luma and AVIF YCbCr coefficients | `2126 / 7152 / 722` over `10_000` (`Kr = 0.2126`, `Kg = 0.7152`, `Kb = 0.0722`) | ITU-R BT.709 luma matrix coefficients |
| 3×3 gradient derivative normalization | `0.125` (`1/8`) | Sum of absolute weights of the 3×3 discrete derivative kernel (`1 + 2 + 1 + 1 + 2 + 1 = 8`) |
| Minimum SIMD vector dispatch widths | 4, 8, 16 `f32` lanes | 128-bit (SSE4.2 / NEON / SVE min), 256-bit (AVX2), and 512-bit (AVX-512F) vector register lane widths |
| ARM SVE stack tile | 64 `f32` lanes | ARM SVE architectural maximum vector length (`2048 bits / 32 bits = 64` lanes) |
| ARM SME matrix feature check | `HWCAP2` bit 29 (`1 << 29`) | Linux `arch/arm64/include/uapi/asm/hwcap.h` `HWCAP2_SME_F32F32` |
| Still sample minimum byte depth | 8 bits | Minimum byte-aligned channel depth for decoded stills |
| AVIF bit depth and colour metadata | 8-bit or 12-bit; CICP `(1, 13, 1)` full-range; alpha CICP `(2, 2, 2)` monochrome | ISO/IEC 23000-22 (AVIF), AV1 specification §5.5.2 (8/12-bit), ITU-T H.273 |
| AV1 still encoder bounds | Dimensions `1..=65536`; max tile width 64 SBs (`4096` px), max tile area 2304 SBs; level index `31`; `base_q_idx = 1`; tile-size byte thresholds `2^8`, `2^16`, `2^24` | AV1 specification §5.5.1 (16-bit frame size fields), §5.9.12 (DCT quantizer range `1..=255`), §5.9.15 (tile limits and `tile_size_bytes_minus_1`), and §A.3 (maximum parameters level `31`) |
| HEVC intra bit depth | 8 to 12 bits per sample | ITU-T H.265 Main 10 / Main 12 profile bit-depth range |
| JPEG 2000 precision and wavelet levels | `1..=38` bits; `floor(log2(min(w, h)))` levels | ISO/IEC 15444-1 Table A.11 component precision and dyadic wavelet decomposition limit |
| Cineon channel precision | `1..=32` bits per sample | SMPTE 268M / Cineon image element bit-depth range |
| JPEG encoder quality | 1 to 100 | ITU-T T.81 quantization quality scale |
| Positive integer rate and band floors | `1` (`1 kbps`, `1 fps`, `1 band`, `1 sample`) | Positive integer floor preventing zero-rate division or empty-band scheduling |

## Measured painterly properties

The end-to-end suite verifies the written still and video bytes directly against the painterly properties implemented by the engine:

- **Multi-size coarse-to-fine brush layers**: the receipt reports the measured geometry of every executed brush layer (`layer_geometry`: brush width, stroke length, lattice spacing, geometric scale, stroke count). `published_multiscale_layers_paint_at_strictly_smaller_brush_scales_over_cli_and_rpc` verifies on painted output that every layer executes at a distinct, strictly smaller dyadic scale, lays brush marks, and follows the requested spacing share of its own brush width.
- **Contour-following strokes**: the structure tensor sets each stroke's direction and coherence; `the_strokes_run_along_the_contour_they_sit_on` measures alignment on real edge material.
- **Large-scale structure preservation**: `published_painting_preserves_the_pictures_large_scale_structure` measures block-averaged luma correlation and normalized low-frequency error between source and painted bytes.
- **Unbounded spacing above the floor**: `spacing_beyond_the_former_ceiling_paints_over_cli_and_rpc` verifies that spacing `8.0` paints end to end over CLI and served RPC while spacing below `0.25` is refused.
- **Perceptual OKLab palette recolorization**: the receipt reports the extracted swatches (`palette_oklab`). `published_palette_filtering_pulls_paint_colour_onto_the_extracted_palette` verifies that at full palette strength the median nearest-swatch OKLab distance of written pixels falls below half of the source's, and that CLI and served RPC extract the identical palette.
- **Layered impasto height field and raking light**: `published_impasto_height_field_accumulates_and_reverses_under_raking_light` verifies that the height field reports real accumulated relief, that additional brush layers deposit strictly more total height, and that rotating `light_angle` by 180 degrees inverts directional shading polarity.
- **AVIF still output**: `avif_still_output_paints_and_round_trips_over_cli_and_rpc` and `avif_still_output_preserves_alpha_and_12bit_high_depth_precision` verify lossless 8-bit and 12-bit ISO/IEC 23000-22 AVIF output (opaque and alpha) over CLI and served RPC, decoding and re-ingesting the written AVIF bytes cleanly.

## Reading the results

The receipt reports the brush marks laid down (`strokes`, `layer_strokes`), the measured per-layer geometry (`layer_geometry`), the layers executed (`layers_executed`), the extracted palette (`palette_colors`, `palette_colors_extracted`, `palette_oklab`), the accumulated impasto relief (`mean_relief`), the painted coverage (`painted_pixels`), and the executed worker capacity and accelerator backend. Coordinates start at zero. One picture and one request always paint the same way: pigment and relief are counted in whole numbers, so the result does not depend on how many workers laid the strokes down.

## Research references

The engine and container codecs are authored from scratch in Rust against these published algorithms and standards:

- [Hertzmann 1998, Painterly Rendering with Curved Brush Strokes of Multiple Sizes](https://dl.acm.org/doi/10.1145/280819.280967) establishes coarse-to-fine multi-size curved brush layers (dyadic scale `0.5`), contour-aligned stroke placement, and grid spacing as a style parameter (demonstrating factors `0.5` and `1`).
- [Semmo et al., CAE 2015, Image Stylization by Oil Paint Filtering using Color Palettes](https://hpi.de/fileadmin/user_upload/fachgebiete/doellner/publications/2015/SLKD2015/asemmo-cae2015-authors-version.pdf) establishes palette-based oil-painting filtering and perceptual recolorization in CIE-Lab; this engine implements its own Euclidean OKLab palette extraction and Gaussian-weighted recolorization from first principles.
- [JCAD 2020, Oil Painting Simulation Based on Multi-Scale Brush Strokes and Height Field](https://www.jcad.cn/en/article/pdf/preview/10.3724/SP.J.1089.2020.17954.pdf) establishes coarse-to-fine multi-scale strokes, tangent orientation, and brush-height texture relief shading; this engine implements its own scale-weighted layered impasto height accumulation and directional raking illumination from first principles.
- Colour, image, and codec standards: IEC 61966-2-1 (sRGB), ITU-R BT.709 (luma and YCbCr matrix), ITU-T T.81 (JPEG), ITU-T H.265 (HEVC), ITU-T H.273 (CICP), ISO/IEC 23000-22 (AVIF), ISO/IEC 15444-1 (JPEG 2000), SMPTE 268M (Cineon), and IEEE 754 (floating-point arithmetic).
