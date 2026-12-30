# Multi-copy video fusion

Use two or more captures of the same recording. Choose the copy with the most
complete timeline and preferred sound as the reference. Three independent
captures can resolve disagreements that are ambiguous with two.

In **Operations → Multi-copy video fusion**, open **Copies** and add one row
per file. Select a reference by its position starting at 1. Choose **Analyze**
to preview the measurements without creating a file. For **Fuse**, select a
new .mov, .mp4 or .m4v filename. Use the second field page for fine alignment
and rejection controls. Cancel interrupts the job and discards its staged file.

## Command line and RPC

```sh
disc-library --multi-copy-video-fusion analyze '{"copies":["main.mov","spare.mov"]}'
disc-library --multi-copy-video-fusion fuse '{
  "copies":[{"path":"spare.mov","offset_frames":18,"shift_x":3,"weight":0.9},
            "main.mov","third.mov"],
  "reference":2,"mode":"repair","output":"restored.mov"
}'
disc-library --settings-set 'multi_copy_video_fusion={"workers":6,"precision":"pixel"}'
disc-library --settings-set multi_copy_video_fusion.workers=8
```

Use the same object with the served method `multi_copy_video_fusion` or as
`arguments` in `tools/call` with that name. Include `"action":"analyze"` for
analysis and omit `output`. The default action is `fuse`. Each row in the
settings table is also available under `multi_copy_video_fusion.` in Settings.
Explicit fields override individual preferences, which override the saved
operation document. File lists, destinations and actions belong to a single
request and cannot be saved as defaults.

Each entry in `copies` is a path or an object with a required `path`. The
optional signed integer `offset_frames` is added to the nearest donor picture
at the reference presentation time. For example, use +18 if the donor has
18 extra pictures at the beginning. `shift_x` and `shift_y` specify where to
look for the same point in that donor, positive to the right and down, in
reference pixels after scaling. Offsets default to zero and must be zero for
the reference. Use a positive `weight` (default 1) to adjust relative trust.
Set all three search radii to zero for fixed offsets.

| Setting | Default | Meaning |
|---|---:|---|
| reference | 1 | Position of the timeline, geometry and audio source |
| mode | weighted | Quality-weighted mean, or choose median, best or repair |
| temporal_radius | 12 | Search on either side of the predicted donor frame |
| drift_penalty | 0.025 | Cost per frame of offset change, from 0 to 1. Raise for stable cadence |
| grid_size | 16 | Positive number of luma cells along each axis, bounded by picture dimensions |
| spatial_radius | 8 | Whole-picture search distance in pixels on each axis |
| local_radius | 2 | Tile search distance around the whole-picture result |
| tile_size | 48 | Positive tile side in pixels |
| sample_step | 4 | Positive pixel spacing for spatial comparisons. Use 1 for dense matching |
| precision | subpixel | Fractional refinement or pixel search |
| max_error | 0.10 | Reject registrations above this normalized matching cost, from 0 to 1 |
| damage_threshold | 0.20 | Positive channel disagreement limit up to 1. Also limits the influence of damage on matching |
| clip_margin | 0.025 | Distance from black or white considered clipped, from 0 to less than 0.5 |
| quality_power | 2 | Nonnegative exponent on measured frame quality. Zero removes this factor |
| strength | 1 | Mix from original reference (0) to full restoration (1) |
| workers | 0 | All available CPU cores in automatic mode, including YOLO. Positive values select the requested count |

## Reading the results

A monotone time path compares both the layout and distribution of regional
brightness. It can skip or repeat donor pictures through a splice or a cadence
change. Spatial alignment compares translations, optionally refines them to
fractional precision, then interpolates neighboring tile shifts. An entirely
clipped reference picture can borrow a nearby reliable registration. Donor
samples beyond the image boundary have no vote.

The largest group of agreeing samples determines which colors to keep. With
equal support, an intact sample takes precedence over clipping, transparency
or an isolated impulse. Ambiguous ties favor the reference. **Weighted** blends
the surviving samples using frame detail, noise, clipping, alignment error,
agreement and copy weights. **Best** takes the highest-weight survivor.
**Median** uses per-channel medians. **Repair** retains reference values
unless they disagree with the winning group. Compare `repaired_pixels` (changes
to rejected reference samples) with `changed_pixels` (all changed working
pixels). `supported_frames` counts frames with at least one aligned donor.
Per-copy results include first and last frame offsets, accepted registrations,
mean global shifts, residual error, quality, relative weight and contributing
pixel count. An unmatched region retains the reference. No overlapping
pictures is an error.

## Media and output

The operation uses the built-in precision reader. It works on decoded frames.
A damaged container that cannot decode needs recovery first. Relative scale
is normalized to the reference raster. The alignment model handles translation
and small local distortions. Large rotations, different framing, unrelated
edits and long stretches with no common detail may require preparation or
manual offsets. Missing content in every copy cannot be reconstructed.

Finalized single-video MP4 and MOV references keep their track timing, edits,
display geometry, playback color metadata, audio and auxiliary samples
through the movie writer's metadata sanitization. Protected or fragmented
references and dynamic HDR instructions that cannot be transferred are
unsupported. Other readable references use the decoded picture clock and
available audio tracks as floating-point PCM. Container-specific ancillary
tracks are only carried by the MP4/MOV replacement path. Output is intra HEVC
for supported YUV depths below 16 bits, packed YUV for 16-bit planes or
16-bit ARGB for RGB and alpha. Allow space for large lossless movies.
The completed movie is checked and published by a same-directory hard link.
Choose a filesystem with hard-link support and an unused filename. Existing
paths are never replaced.

## Research references

- [Video Enhancement from Multiple Compressed Copies in Transform Domain](https://link.springer.com/article/10.1155/2010/404137) describes the complementary information in differently degraded copies. This operation works on decoded samples so captures can use different codecs.
- [Block Based Video Alignment with Linear Time and Space Complexity](https://miliadis.github.io/papers/ICIP_video_align.pdf) discusses matching video sequences through temporal changes. Here a band around presentation time bounds the dynamic program.
- [Handheld Multi-Frame Super-Resolution](https://arxiv.org/abs/1905.03277) discusses local registration and rejecting inconsistent observations. Here the target raster stays at the reference resolution.
- [Working with multiple discs](https://github.com/simoninns/ld-decode-tools/blob/main/docs/How-to-guides/Working-with-multiple-discs.md) describes dropout recovery by stacking independent captures. Here sample agreement and clipping are estimated from the pictures, without requiring side files.
