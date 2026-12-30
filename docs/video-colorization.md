# Video colorization

Open **Operations → Video colorization**. Choose a grayscale picture or
recording and a new output name. Keep references empty for semantic
automatic color, or run **Propose**, **Critique**, or **Refine** to inspect
scene analysis, quality metrics, parameter diffs, and optional AI proposals
before executing a deterministic export. **Compare** compares the first
presentation frame with the proposed result. **Save copy** processes the
whole recording. **Cancel export** discards the staged copy. Existing files
are never replaced.

## Supported image and video formats

- **Still image inputs**: grayscale and color PNG, binary PGM and PPM, JPEG,
  and BMP.
- **Still image outputs**: PNG (8/16-bit RGB/RGBA with `cICP`), PPM (8/16-bit
  binary), JPEG, BMP (24-bit BGR / 32-bit BGRA), TIFF (8/16-bit RGB/RGBA
  lossless Deflate), WebP (lossless RGB/RGBA), TGA (24/32-bit), and QOI
  (lossless RGB/RGBA). Formats without alpha (`PPM`, `JPEG`) refuse images
  that carry an alpha plane.
- **Video inputs**: AVC, HEVC, motion JPEG, PNG, and legacy containers
  supported by the product media readers.
- **Video outputs**:
  - **MOV** (`auto`/`png` writes lossless 8/16-bit PNG preserving source
    presentation timing, edits, `pasp`, `cICP`, and original audio packets;
    explicit `--video-codec` also supports `h264`, `h264_intra`, `avc_intra`,
    `hevc`, `av1`, `ffv1`, `prores`, `prores_hq`, `prores_4444`,
    `dnxhr_hq`, and `mjpeg`).
  - **MP4 / M4V** (default `h264`; also `h264_intra`, `avc_intra`, `hevc`,
    `av1`, `mjpeg`).
  - **MKV** (default lossless `ffv1`; also `h264`, `hevc`, `av1`, `vp8`).
  - **WebM** (default `vp8`; also `av1`).
  - **MPEG-TS (`.ts`, `.m2ts`)** and **FLV (`.flv`)** (`h264`, `hevc`, `av1`).

## Reference frames and semantic anchors

**Reference for frame 0** assigns a colored image to the beginning of the
source. With a colored clip, enter the desired **Frame in reference clip**.
**Reference timeline** adds more rows (`at`, `path`, optional `frame`).
**Between references** selects `blend`, `nearest`, or `previous`.

**Semantic anchors** (`semantic_anchors`) place localized color priors at
normalized `(x, y)` coordinates with radius, target RGB, weight, and label.
Chroma diffuses only across pixels with matching luminance so ambiguous
objects (garments, vehicles, walls) receive exact hues without bleeding
across sharp edges.

## Pluggable AI proposer, critic, refiner, and parameter diff

Set `action` to `propose`, `critique`, or `refine` to evaluate a source
before writing output:

- `propose`: runs multi-scale scene analysis (luminance distribution,
  estimated horizon, structure-tensor coherence, scene lighting class,
  material class shares, and ambiguity score) and emits recommended settings,
  semantic anchors, and a typed `parameter_diff` (`pending_acceptance`).
- `critique`: measures luma preservation error, gamut clipping ratio, chroma
  diversity, edge-bleed index, ambiguity score, and composite quality score,
  returning structured findings and suggested parameter adjustments.
- `refine`: runs recursive semantic refinement against measured findings and
  optional `feedback`, returning `before`/`after` quality metrics and a
  verified `parameter_diff` (`pending_acceptance`).

When `ai_assist` is enabled and any user-configured provider is registered
in `providers.json` (API key, OAuth, HTTP, Stdio, MCP, or ACP), the feature
queries the configured provider as proposer, critic, or refiner and clamps
all proposed values within validated bounds. When no provider is configured,
it reports `ai_status: "provider_not_configured"` and returns the complete
deterministic proposal without blocking or failing. The deterministic engine
always remains the execution authority; AI never writes output directly.

## Heterogeneous compute acceleration

The `accelerator` control accepts `auto` (default), `gpu`, `npu`, `simd`, or
`cpu`:

- `auto` discovers compatible GPU/NPU accelerators via native OS compute
  interfaces within the active Standard/Performance/YOLO memory budget,
  verifies numerical readback equivalence against deterministic reference
  samples, and uses runtime-dispatched multicore CPU SIMD vector kernels
  (AVX2/FMA, SSE4.1, Arm64 NEON) with truthful scalar fallback.
- Every colorization response includes a measured `execution` receipt
  reporting requested mode, selected backend, device identity, CPU ISA,
  worker count, unified-memory residency, transfer bytes, memory policy,
  bit-depth precision, elapsed time, discovered accelerators, and any
  fallback reason.

## Command and served operation

```text
--video-colorization scan.pgm scan.png --saturation 1.2 --accelerator auto
--video-colorization film.mp4 film-color.mp4 --video-codec h264 --bitrate-kbps 10000 --workers 4
--video-colorization --action propose --source scan.pgm --ai-assist true
--video-colorization --action refine --source scan.pgm --feedback "warmer and sharper"
```

The command also accepts one JSON object. The served tool
`video_colorization` accepts the same fields directly or under `input`.

| Control | Effect |
| --- | --- |
| Action | `colorize` (default), `propose`, `critique`, or `refine`. |
| Saturation | Nonnegative chroma gain. Zero removes chroma. Gamut limits preserve luma. |
| Reference strength | Share of matched reference color from 0 to 1. |
| Temporal propagation | Share of reliable prior color from 0 to 1. Set to 0 to disable history. |
| Semantic strength | Weight of multi-scale semantic material posteriors from 0 to 2. |
| Color temperature | Photographic warm/cool balance shift from -1 to 1. |
| Refinement passes | Number of edge-aware bilateral chroma diffusion iterations. |
| Motion search radius | Maximum horizontal and vertical displacement in pixels. |
| Patch radius | Pixel spacing for local structure, orientation, and texture measurements. |
| Luma match tolerance | Positive scale in normalized luma units for edge affinity and correspondence. |
| Scene cut threshold | Reset history when mean absolute lightness difference exceeds this fraction. |
| Accelerator | `auto` (default), `gpu`, `npu`, `simd`, or `cpu`. |
| Video codec | `auto`, `png`, `h264`, `h264_intra`, `avc_intra`, `hevc`, `av1`, `vp8`, `ffv1`, `prores`, `prores_hq`, `prores_4444`, `dnxhr_hq`, or `mjpeg`. |
| Bitrate (kbps) | Positive target bitrate for compressed video outputs. |
| AI assist | Enable optional provider refinement for `propose`, `critique`, and `refine`. |
| CPU workers | Zero selects all available logical CPUs. A positive value requests that exact worker count. |

## Algorithm and research references

- [Colorful Image Colorization](https://arxiv.org/abs/1603.08511): motivates
  probabilistic multi-class material inference and ambiguity modeling.
- [Colorization Using Optimization](https://www.cs.huji.ac.il/~yweiss/Colorization/):
  motivates edge-aware luminance-affinity chroma diffusion from localized
  anchors and confident regions.
- [Deep Exemplar-Based Video Colorization](https://arxiv.org/abs/1906.09909)
  and [Consistent Video Colorization via Palette Guidance](https://arxiv.org/abs/2501.19331):
  motivate source-luma reference correspondence, recurrent temporal
  propagation, and global palette consistency.
- [BT.709](https://www.itu.int/rec/R-REC-BT.709/en) and
  [PNG color information](https://www.w3.org/TR/png-3/#11cICP): govern luma
  coefficients, gamut ray-cube intersection, and RGB signaling.
