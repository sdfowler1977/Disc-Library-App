# Oil paint effect

Open **Operations → Oil paint effect** and choose a still picture or a movie. **Paint** lays multi-scale directional brush strokes over the picture, recolorizes the paint toward a palette extracted from the picture itself, and raises an impasto brush relief field under raking gallery light. The painted picture and its receipt report the measured strokes, the extracted palette and the executed brush geometry. Keep the source and the output at distinct paths.

## Command line and served operations

```sh
disc-library --oil-paint-effect '{"source":"portrait.ppm","output":"portrait-oil.ppm","brush_size":12,"stroke_length":28,"brush_layers":3}'
disc-library --oil-paint-effect '{"source":"clip.mp4","output":"clip-oil.mp4","temporal_smoothing":0.75,"spacing":2.0}'
disc-library --settings-set oil_paint_effect.palette_colors=16
```

The served tool is `oil_paint_effect`. Supply the same JSON object with `tools/call` arguments; the served surface paints bit-identical pictures and reports the identical receipt as the command line.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Local still picture or clip path |
| `output` | Required | PPM, JPEG, PNG, WebP, AVIF, TIFF still or clip destination |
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
| `accelerator_min_edge` | 16 | Minimum picture edge in pixels eligible for accelerator dispatch; zero disables the cutoff |
| `jpeg_quality` | 92 | JPEG encoder quality, 1 to 100 |
| `jpeg_subsampling` | 444 | JPEG chroma sampling: 444, 422 or 420 |
| `bitrate_kbps` | 0 | Clip bitrate request |

The settings registry stores the operation under `oil_paint_effect` with the `jpeg_quality` and `jpeg_subsampling` defaults. Explicit requests override saved settings.

## Control bounds and references

Every fixed numeric bound in the operation cites an exact reference value here and in the code. A bound without a published or definitional reference was removed.

| Control | Bound | Exact reference value | Basis |
| --- | --- | --- | --- |
| `brush_size`, `stroke_length` | at least 1 | 1 pixel | The image-resolution floor: one pixel is the smallest brush and the shortest stroke the picture grid can represent |
| `brush_layers` | at least 1 | 1 layer | A painting carries at least one brush layer; Hertzmann 1998 stacks the coarse-to-fine layers from there |
| `palette_colors` | at least 2 | 2 swatches | A recolorization palette needs at least two distinct swatches to pull colour off the source (Semmo et al., CAE 2015) |
| `canvas_grain` | at least 1 | 1 pixel | One pixel per grain cell is the smallest weave the canvas carries |
| `directions` | at least 1 | 1 direction | The contour direction count divides a full turn; one direction is its floor |
| share controls (`palette_strength`, `paint_relief`, `detail`, `canvas_texture`, `blend`, `anisotropy`, `temporal_smoothing`) | 0 to 1 | 0 and 1 | A share is a fraction of the whole effect: 0 = none, 1 = full |
| `spacing` | at least 0.25, no ceiling | 0.5 and 1 | Hertzmann 1998 defines grid spacing as a style parameter and demonstrates spacing factors of 0.5 and 1. The 0.25 floor is half the smallest demonstrated factor. No operational ceiling is imposed above it: the engine's one-pixel lattice floor bounds the densest possible packing, so any spacing above the floor stays executable |
| `light_angle` | finite | — | The gallery light may turn to any finite angle |
| `jpeg_quality` | 1 to 100 | 1 and 100 | The ITU-T T.81 JPEG quantization quality scale |
| `workers`, `seed`, `accelerator_min_edge`, `bitrate_kbps` | at least 0 | 0 | The natural floors; `workers` 0 selects automatic capacity |

Engine-internal fixed points and domain clamps, with their reference values:

Every fixed numeric bound, clamp, minimum, maximum and truncation in the engine also cites its exact reference value in the code comment beside it. The complete inventory:

| Quantity | Value | Basis |
| --- | --- | --- |
| Brush, stroke and lattice spacing floor in `layer_schedule` | 1 pixel | The image-resolution floor; bounds the densest stroke packing for any `spacing` |
| `WEIGHT_SCALE`, `HEIGHT_SCALE` | 4096 | Fixed-point precision: one part in 4096, so pigment and relief stay whole numbers and the paint does not depend on the worker count |
| sRGB channel domain | 0 to 1 | The sRGB standard range (IEC 61966-2-1); the transfer-function constants 0.04045, 12.92 and 2.4 are the standard's own |
| OKLab palette histogram bins | 24 × 16 × 16 = 6144 cells | 24 lightness bins span the whole 0 to 1 OKLab lightness range; 16 chroma bins span the ±0.45 bound on each axis, so every sRGB pixel lands in a cell |
| OKLab palette histogram chroma bound | 0.45 | Covers the full sRGB gamut in OKLab chroma |
| Palette distance chroma weight | 1.4 against lightness 1.0 | Chroma separation dominates perceptual pigment distinction (Semmo et al., CAE 2015) |
| Palette pull kernel width | 1.25 × nearest-swatch distance, floor 0.0006 | The nearest swatch carries the largest pull weight; 0.0006 keeps the kernel defined when every swatch sits on the pixel; the exponent is 0.5/σ², the Gaussian's own definition |
| Lightness share of the palette pull | 0.75 of the requested strength | Form shading stays smooth while chroma locks fully onto the pigment palette |
| Layer scale schedule | 0.5 per layer | The Hertzmann 1998 multi-size coarse-to-fine schedule; each layer paints at half the geometric scale of the one before it |
| Layer placement salt | 17 | An odd coprime multiplier so each layer draws an independent placement sequence from the same seed |
| Lattice placement jitter | 0.9 of a cell | The hash unit spans ±0.5 cells, so the stroke centre stays within ±0.45 cells — jitter that breaks the grid without crossing a lattice boundary |
| Curved-stroke arc half-length | 0.25 × stroke length × (1 − detail) | The arc a contour-following stroke sweeps at zero retained detail; the sample count is the arc length (2 × half-length, rounded) plus one endpoint |
| Direction hysteresis | 0.75 of a direction bin | A stroke commits to a new direction only after the contour has crossed most of the intervening bin, so wavering contours do not reverse the strokes |
| Refine error threshold | 0.035 to 0.18, decaying 0.85 per layer | 0.035 at full retained detail to 0.18 at none; a low-detail picture refines against a tighter error |
| Refine contour threshold | 0.48 − 0.28 × detail, clamped 0.15 to 0.55 | 0.48 at full detail to 0.20 at none; the clamp band is the refinement decision's own domain |
| Accelerator confidence ramp | 0.25 × mean to 0.5 × mean gradient | Confidence rises from a quarter to half of the measured mean contour strength; the absolute floors 0.002 (half of one 8-bit quantization step) and 0.02 (five of them) keep the ramp defined on flat pictures |
| Minimum SIMD vector width | 4 pixels | One 128-bit SSE register of f32 lanes, the narrowest vector every supported backend dispatches at |
| Structure-tensor degeneracy floor | 1e-12 trace; 1e-9 half-vector length | Floating-point thresholds below which the tensor trace or the half-vector carries no measurable direction |
| Sobel derivative normalization | 0.125 (one eighth) | The Sobel-Feldman kernel's absolute weights sum to 8, so 1/8 normalizes the gradient to per-pixel units in every backend |
| Bristle grooves | 0.72 base, 0.18 + 0.10 harmonics, floor 0.35, ratio 2.13 | A hog bristle never lays less than just over a third of full paint; the non-integer second-groove ratio keeps the groove patterns from realigning |
| Tip feather | starts at 0.25 of the stroke, 0.18 per unit | The dry-brush tail widens across the last quarter of the stroke |
| Rim bead and load taper | bead 0.45; taper sheds 0.25, floor 0.55 | Paint beads at the lateral brush edges; the dry tail always carries at least 55% of the load |
| Impasto ridge domain | 0.0 to 1.5 | A bristle lays at most half again the nominal stroke height where bead, load and envelope all peak |
| Stroke opacity reference | 0.60 of the weight scale | A brush carrying more than 60% of one full deposit is opaque |
| Layered height deposition | 0.35 underpainting + 0.65 new stroke | The JCAD 2020 deposition ratio: each new layer dominates the stack it lands on |
| Gallery light elevation | 35 degrees | The raking gallery light's elevation; `light_angle` sets the azimuth |
| Relief slope gain | 1.65 × relief share | The height-field gradient is magnified so the raking light reads the impasto at gallery scale |
| Diffuse relief swing | ±0.45 around flat, clamped 0.62 to 1.38 | Keeps the impasto shading readable without crushing or blowing the paint |
| Specular exponent | 28 | The tight Blinn-Phong sheen of wet oil paint, carried over the 0.0 to 1.2 paint-height domain |
| Canvas weave mix | 0.76 fibre / 0.14 slub / 0.10 tone | The linen weave's own three-component structure; the canvas show share is 0.45 |
| HEVC intra bit depth | 8 to 12 bits per sample | The ITU-T H.265 Main 10 profile's own bit-depth range |
| JPEG quality | 1 to 100 | The ITU-T T.81 quantization quality scale |
| SME matrix eligibility | HWCAP2 bit 29 | The ARM architecture's own kernel-advertised SME F32F32 feature bit |
| Vector dispatch tile | 64 pixels | A cache-blocking tile that keeps each band's working set in cache; it shapes dispatch, not the picture |
| Worker capacity | plan and stack capacity, not a fixed count | An explicit worker count is honored unless it overflows the measured execution-plan or worker-stack capacity; 0 selects all available logical CPUs |

## Published-reference demonstrations

The end-to-end suite ties the painted bytes to the properties the cited methods establish, in addition to the internal-configuration visual benchmark.

- **Hertzmann 1998, "Painterly Rendering with Curved Brush Strokes of Multiple Sizes"**:
  - *Multiple brush sizes, coarse to fine.* The receipt reports the measured geometry of every executed brush layer (`layer_geometry`: brush width, stroke length, lattice spacing, geometric scale, stroke count). `published_multiscale_layers_paint_at_strictly_smaller_brush_scales_over_cli_and_rpc` verifies on real painted output that every layer executes at a distinct, strictly smaller scale, that every layer lays brush marks, and that the executed spacing follows the requested share of each layer's own brush width.
  - *Contour-following strokes.* The structure tensor fixes each stroke's direction and strength; `the_strokes_run_along_the_contour_they_sit_on` measures the alignment on real edge material.
  - *Structure preservation.* The painterly rendering remains the same picture. `published_painting_preserves_the_pictures_large_scale_structure` measures the block-averaged luma correlation and the normalized low-frequency error between source and painted bytes.
  - *Grid spacing as a style parameter.* The demonstrated factors 0.5 and 1 sit inside the exposed control range; `spacing_beyond_the_former_ceiling_paints_over_cli_and_rpc` verifies that spacing 8.0 - twice the former artificial 4.0 ceiling - paints end to end over CLI and served RPC while the 0.25 floor still refuses denser packing.
- **Semmo et al., CAE 2015, palette-based oil-painting filtering**: the palette is extracted in perceptual OKLab space and guides the recolorization. The receipt reports the extracted swatches themselves (`palette_oklab`). `published_palette_filtering_pulls_paint_colour_onto_the_extracted_palette` verifies that at full palette strength the median nearest-swatch OKLab distance of the written pixels falls below half of the source's, and that the served surface extracts the identical palette.
- **JCAD 2020, layered oil-painting simulation**: the impasto brush height field accumulates with every layered deposition and shades under raking light. `published_impasto_height_field_accumulates_and_reverses_under_raking_light` verifies that the height field reports real accumulated relief, that every added brush layer deposits more total height, and that rotating `light_angle` by 180 degrees inverts the directional shading polarity.

The operation therefore implements and demonstrates all three cited techniques: multi-size curved brush strokes (Hertzmann 1998), palette-based filtering (Semmo et al., CAE 2015), and the layered brush height field with structure-tensor guidance (JCAD 2020).

## Reading the results

The receipt reports the brush marks laid down (`strokes`, `layer_strokes`), the measured per-layer geometry (`layer_geometry`), the layers executed (`layers_executed`), the extracted palette (`palette_colors`, `palette_colors_extracted`, `palette_oklab`), the accumulated impasto relief (`mean_relief`), the painted coverage (`painted_pixels`), and the executed worker capacity and accelerator backend. Coordinates start at zero. One picture and one request always paint the same way: pigment and relief are counted in whole numbers, so the result does not depend on how many workers laid the strokes down.

## Research references

- [Hertzmann 1998, Painterly Rendering with Curved Brush Strokes of Multiple Sizes](https://dl.acm.org/doi/10.1145/280819.280967) establishes the multi-size stroke schedule and the grid-spacing style factors (0.5 and 1) this operation exposes as `spacing` and `brush_layers`.
- Semmo et al., CAE 2015 establishes the palette-based oil-painting filtering this operation's OKLab palette extraction and recolorization follow.
- JCAD 2020 establishes the layered oil-painting simulation with the brush height field this operation's impasto relief and layered deposition follow.