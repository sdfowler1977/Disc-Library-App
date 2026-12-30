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
| `read_cache_frames` | 0 | Decoded frame cache capacity per reader. Zero scales automatically by resource mode (4 in Standard, 16 in Performance, uncapped full clip in YOLO); positive values floor at 2 |
| `accelerator` | `auto` | Compute accelerator policy (`auto`, `gpu`, `npu`, `simd`, `cpu`). `auto` schedules compatible GPU, NPU, media, and CPU-vector accelerators by default with deterministic CPU fallback |
| `bitrate_kbps` | 0 | Lossless output coding. A positive video bitrate selects variable-rate encoding for AVC or HEVC |
| `overwrite` | false | Replace an existing regular destination atomically after successful verification |

All strengths, targets, radius, protection, drift and cut controls use a 0–1
scale. A lower neutral radius excludes more colored objects. A wider radius
can include more of a discolored reference surface. A shot with no trustworthy
neutral evidence or no tonal separation is left alone at the default
protection. Original colors cannot be established uniquely from faded pixels.
Check ambiguous lighting against a known reference where available.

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
