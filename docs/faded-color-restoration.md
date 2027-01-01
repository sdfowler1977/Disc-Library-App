# Faded color restoration

Open **Operations → Faded color restoration**. Choose a recording and use
**Analyze shots** first. The result lists the time range, black and white
points, estimated color loss, highlight color bias, color gain and confidence
for each shot. Switch to **Restore** to set a movie destination. The output
picker proposes a new MOV in the folder you select. A run never writes to
the source. Replacing an existing movie requires **Replace output** for that
run. **Cancel** discards the staged movie.

The command line accepts an action followed by a JSON object. The served tool
`faded_color_restoration` accepts the same fields, including `action`, either
directly or inside `input`. Omitting the command-line or tool action selects
`restore`, which requires `output`. The panel opens with `analyze`.

```sh
disc-library --faded-color-restoration analyze '{"source":"family.mov"}'
disc-library --faded-color-restoration restore '{"source":"family.mov","output":"restored.mov","strength":0.8,"black_percentile":0.5,"white_percentile":99.5,"temporal_smoothing":0.6}'
disc-library --settings-set 'faded_color_restoration={"lighting_protection":1,"workers":0}'
```

Explicit settings take priority over saved values. Only tuning fields can be
saved. The source, destination, action and overwrite permission are local to
the current request.

| Field | Default | Meaning |
| --- | --- | --- |
| `strength` | 1 | Overall correction mix from 0 to 1 |
| `balance_strength` | 1 | Share of the estimated neutral-axis drift to remove |
| `contrast_strength` | 1 | Share of the measured tonal compression to undo |
| `color_strength` | 1 | Share of the faded color boost to apply |
| `black_percentile`, `white_percentile` | 1, 99 | Ordered luma percentiles from 0 to 100. Move inward to ignore isolated noise or dropouts |
| `target_black`, `target_white` | 0.02, 0.98 | Ordered targets within the nominal video range. Expansion leaves headroom and footroom intact |
| `target_chroma` | 0.09 | Desired root-mean-square chroma spread around the shot mean. Zero disables color gain |
| `neutral_radius` | 0.085 | Maximum distance from neutral in normalized Cb/Cr for balance estimation |
| `lighting_protection` | 1 | Attenuation for uncertain neutral evidence, limited contrast and one-sided illumination. Reduce cautiously for severely stained transfers |
| `cut_threshold` | 0.22 | Minimum change in spatial color or luminance distribution for a new shot. Smaller values detect quieter edits |
| `temporal_smoothing` | 0.4 | Exponential time constant in seconds. Zero disables smoothing |
| `drift_tracking` | 0.5 | Within-shot adaptation to changing neutral color. Zero holds each shot estimate before smoothing |
| `workers` | 0 | Automatic CPU scheduling. A positive integer requests that many workers, independently of the resource mode |
| `read_cache_frames` | 0 | Decoded frame cache capacity per reader. Zero scales automatically by resource mode (4 in Standard, 16 in Performance, at least 32 or the full clip in YOLO). Positive values floor at 2 |
| `accelerator` | `auto` | Compute accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`). `auto` schedules compatible GPU, NPU, media, and CPU-vector accelerators by default with deterministic CPU fallback |
| `min_chroma_tile` | 16 | Minimum chroma samples per axis for GPU/NPU balancing |
| `bitrate_kbps` | 0 | Lossless output coding. A positive video bitrate selects variable-rate encoding for AVC or HEVC |
| `overwrite` | false | Replace an existing regular destination atomically after successful verification |

All strengths, targets, radius, protection, drift and cut controls use a 0–1
scale. A lower neutral radius excludes more colored objects. A wider radius
can include more of a discolored reference surface. A shot with no trustworthy
neutral evidence or no tonal separation is left alone at the default
protection. Original colors cannot be established uniquely from faded pixels.
Check ambiguous lighting against a known reference where available.

## Chroma tile size

On the third Restore settings page, **Min chroma tile (samples)** sets the
minimum width **and** height of the chroma plane for GPU or NPU balancing.
The default of 16 samples per axis preserves the previous comparison in
`src/faded_color_restoration.rs` at commit `486cf20d`, lines 827–829.
This is a scheduling preference. It does not change the picture dimensions,
crop partial tiles or force device use. For example, a 96×64 picture in
4:2:0 has a 48×32 chroma plane. A setting of 32 allows that plane and 33
selects CPU processing. CPU and SIMD selections bypass this test.

The CLI, served tool and saved settings use `min_chroma_tile`. Each accepts
a positive integer from 1 through 4,294,967,295, the range of nonempty
`YuvPicture::chroma_dimensions` axes (`u32`). A value of 1 allows every
nonempty plane to proceed to the device checks. Responses include the
effective value even when no accelerator runs.

~~~sh
disc-library --faded-color-restoration restore '{"source":"family.mov","output":"restored.mov","min_chroma_tile":32}'
disc-library --settings-set 'faded_color_restoration={"min_chroma_tile":8}'
~~~

## Signal and playback

The first pass measures every displayed picture. It accumulates native-depth
histograms, compares spatial color and cumulative luma distributions, and
weights near-neutral pixels separately in shadows and highlights. The
reported `color_fade` is the fractional deficit in chroma spread relative to
the target. The boost falls back toward unity for monochrome material.
A forward and backward filter uses presentation timestamps. The weight across
a cut depends on the agreement between the two casts and both shots'
confidence. Only correction parameters cross a cut. No picture blending,
resizing, deinterlacing or frame interpolation is performed.

The second pass writes MP4, M4V or MOV. Use a lossless MOV for 16-bit or alpha
material. The ISO movie path preserves the display timeline and track edits,
copies soundtrack packets and retains playback boxes including color, field
order and pixel aspect ratio. It accepts one video track. The other media
readers include supported AVI, Matroska, MPEG and DV transfers and tape
captures. Non-ISO audio uses available Matroska packet passthrough or decoded
PCM. Input codec coverage follows the built-in readers. Lossless AVC uses
uncompressed intra samples and can require substantial disk space. The
destination is published only after finalization and readback of the staged
movie.

## Numeric references

The fields above follow `Settings::default` and `Settings::validate`.
A fraction spans 0 through 1 and a percentile spans 0 through 100.
Ordered black and white endpoints must differ. Smoothing accepts finite
seconds from 0 upward. Workers and cache sizes are nonnegative host-sized
counts. The encoder bitrate is an unsigned 32-bit count from 0 through
4,294,967,295 kbps. Required paths have at least one nonblank character.

### Signal and computation

- `Signal::new` uses nominal 8-bit Y codes 16–235 (span 219), C codes
  16–240 (span 224) and chroma center 128. Multiply by 2^(depth−8).
  Full-range storage, histogram indices and final sample clamps use
  0 through 2^depth−1. The scalar and vector kernels preserve excursions
  outside nominal black and white, then round nonnegative codes with
  `floor(x + 0.5)`. Chroma headroom is zero at a half-range excursion
  of 0.5 in either channel.
- `Histogram::measure` at `486cf20d` compares 4×4 = 16 regions and splits
  neutral samples at normalized luma 0.5 into two bands. Only positive
  alpha and luma strictly between 0 and 1 contribute to neutral estimates.
  A unit weight is 65,535 (`u16::MAX`). Percentile ranks run from 0
  through count−1. For empty coverage, a denominator of 1 keeps the zero
  contribution finite. Spatial comparisons use the smaller shared count.
- `Analysis::close_shot` and `finish` bound variance, expansion distances
  and cast similarity below by 0. Relative spread, trust, cut score, blend
  weights and normalized luma anchors saturate at 1. Symmetry uses twice
  the smaller share and the gain envelope uses `4x(1−x)`, both peaking at
  1 for equal shares. Forward and backward estimates have equal weight
  0.5. Zero-width denominators use binary64 epsilon (2^−52). Smoothed
  shifts cannot exceed the current shot’s positive gap to its target.
- `YuvPicture` chroma footprints cover 2×2, 2×1 or 1×1 luma samples in
  4:2:0, 4:2:2 or 4:4:4 respectively. The last footprint stops at the
  source width and height. Vector loops use the common slice length and
  complete 256/64 = 4 or 128/64 = 2 binary64 lanes, with scalar tails.
- `try_device_chroma_balance` at `486cf20d` uses four inputs, two outputs
  and 3×3 filters (72 weights of 4 bytes each). Every readback must be
  finite and within 0.0001 normalized units of the reference. At the
  12-bit device limit this is at most 0.4095 code. At 16 bits it would
  allow 6.5535 codes, so deeper pictures use binary64 CPU correction.

### Capacity, media and display

- `PrecisionVideoReader::open` uses at least 2 cache slots. The automatic
  values in `resolve_read_cache_frames` at `486cf20d` are 4 for Standard,
  16 for Performance and the larger of 32 or the frame count for YOLO.
  The resident estimate counts at most the actual frames, with one slot
  for a pending probe. `MemoryBudget::compute` uses half the measured
  capacity in Standard, at least half with a 2 GiB reserve in Performance,
  and no software ceiling in YOLO. Each partition needs one sample and
  at least one CPU worker is available. Histogram storage uses 8 bytes
  per bin per nonempty worker plus three aggregate histograms.
- The `Source::open` estimates at `486cf20d` reserve 8 times tape bytes,
  16 bytes per decoded pixel, 3 times file bytes for nonstreaming input
  plus audio, 64 bytes per pixel during opening, then 128 bytes per pixel
  and 512 per frame for processing. Packet audio reserves 3 times track
  bytes. Unsigned byte accounting saturates at `u64::MAX` on overflow.
  `tape_media::is_iec_dv_frame` reads four 80-byte blocks (320 bytes).
- `Encoder::new` follows the preview encoder’s AVC path for even 8-bit
  4:2:0 dimensions covering at least one 16×16 luma macroblock. The
  precision path uses HEVC through 12 bits and lossless MOV for 16 bits
  or alpha. The visual entry uses depth 24 or 32, with 16-bit dimensions
  up to 65,535. Each display picture needs one independently decodable,
  nonempty sample, at most 4,294,967,295 bytes in the 32-bit `stsz` table.
  Only one encoder can supply a given sample description. The `nclx`
  range flag occupies bit 7. Tape `fiel` pairs are 1/0 for progressive,
  2/9 for top first and 2/14 for bottom first.
- A valid source has at least one picture and a positive rate. The whole
  frame rate for hardware is rounded to at least 1 fps. Timing uses
  1,000,000 microseconds, 10,000,000 hundred-nanosecond ticks or
  1,000,000,000 nanoseconds per second. One terminal boundary follows
  the last frame. Movie durations use positive 32-bit ticks. PCM has
  a positive rate and 1–65,535 channels (unsigned 16-bit channel count).
- In `ui_operation_tab.rs` at `486cf20d` the filename preview uses
  13 logical units of type, 12 of entry padding and a 760 px saved-path
  caption. The field uses the physical canvas scale and the 9 px font
  minimum of `Canvas::text`. The toggle reserves 50 units for its switch.
  Fitting the caption always preserves the full editable path.

### Regression fixtures

The media comparisons in `tests/faded_color_restoration_e2e.rs` use the
generated source as the reference. The 96×64 transfer contains three shots
of four pictures each. The ramp reverses at frame 4 and the red scene
starts at frame 8. Luma runs from 46 to 200. The ±10-code patches in 10
of 32 chroma rows give a fade above 0.3 at the default target of 0.09.
The audio input peaks at 16,000/32,768. The silence checks use 0.1 for
PCM and 0.01 after compressed decoding in addition to exact preservation
checks. Device comparisons allow one final chroma code for rounding.

The 10-bit ramp runs from 150 to 843 with initial Cb 535. Values above
255 outside the multiples of 4 detect a reduction to 8 bits. The tape
test starts at Y/Cb/Cr 56/134/122. The 32×32 unit fixture has a 16×16
chroma plane, neutral code 128, Cr 123 at cast 5, a 20-code patch span
and isolated luma codes 16 and 235. The panel test uses a 1440×900 canvas
and the Operations layout of four cards per page and nine fields per page.
The movie extension test reads the 78-byte visual entry after the 8-byte
sample-description prefix. These fixtures set no production limits.

## Research references

- [Digital Restoration of Faded Color Movies](https://library.imaging.org/cic/articles/8/1/art00030)
  separates color balancing, histogram correction and propagation. Here the
  reference is estimated from all pictures in each shot.
- [On Finding Gray Pixels](https://openaccess.thecvf.com/content_CVPR_2019/papers/Qian_On_Finding_Gray_Pixels_CVPR_2019_paper.pdf)
  describes ambiguity in identifying gray surfaces. The implementation uses
  neutral support and tonal coverage to reduce corrections in ambiguous scenes.
- [Auto white balance stabilization in digital video](https://library.imaging.org/admin/apis/public/api/ist/website/downloadArticle/ei/31/9/art00011)
  motivates changing the smoothing response according to scene and lighting
  changes.
- [Blind Video Temporal Consistency](https://perso.liris.cnrs.fr/nbonneel/consistency/)
  describes flicker introduced by independent per-frame color decisions.
  The restoration filter regularizes measured coefficients on the source
  timeline.
- [Digital restoration and reproduction](https://www.fiafnet.org/pages/E-Resources/Digital-Statement-part-III.html)
  informs the conservative treatment of scene lighting and the separate
  source and destination requirement.
