# Video and image outpainting

In **Operations**, select **Video and image outpainting**. Choose the source and output, then enter an aspect ratio or canvas dimensions. The direction selects the side that gains pixels. For example, **Left** puts the source against the right edge. The second page controls blending, patch matching, motion and CPU workers. Choose **Extend canvas** to export. **Cancel export** preserves any file already at the destination.

## Command and RPC

```sh
disc-library --video-outpainting '{"source":"pan.mp4","output":"wide.mp4","aspect_ratio":"16:9","horizontal":"both","workers":4}'
disc-library --video-outpainting '{"source":"photo.png","output":"cover.png","width":2400,"height":1600,"vertical":"top","feather":12}'
```

Call the served tool `video_outpainting` with the same JSON object as its arguments. The internal experiment routes this tool directly to the media operation, outside QueueFlow and its execution ledger. The operation returns the canvas and source sizes, four margins, sample precision, worker and frame counts, destination and byte count. For movies it reports the codec, audio handling, number of audio tracks and temporal statistics. `revealed_pixels` counts pixels that used a neighbouring observation and `propagated_pixels` counts pixels blended with the previous extended picture. `excluded_neighbours` counts rejected frame comparisons across the clip. The `execution` object records the CPU engine, workers that participated, the runtime-selected vector kernel and sample count, bytes read by that kernel, transfers, fallback, precision, elapsed time and global-guidance confidence.

To save defaults, use the configuration panel or a command such as
`disc-library --settings-set 'video_outpainting={"aspect_ratio":"5:3","horizontal":"right","temporal_radius":3}'`.
Supplying any target size in a job replaces the entire saved size. The source, output and overwrite permission apply to a single export.

| Field | Default | Meaning |
| --- | --- | --- |
| `source`, `output` | Required | Two distinct file paths. The output extension selects the container. |
| `aspect_ratio` | Unset | Positive whole numbers W:H or W/H. Use the smallest exact pixel ratio that fits the entire source. For example, 64 × 48 at 5:3 produces 80 × 48. Rounding to a whole multiple can extend both axes. |
| `width`, `height` | Source dimensions | Instead of a ratio, specify one or both dimensions in pixels. At least one must increase. Neither may decrease. |
| `horizontal` | `both` | `left`, `right` or `both`. Split margins put an odd spare pixel on the right. |
| `vertical` | `both` | `top`, `bottom` or `both`. Split margins put an odd spare pixel at the bottom. |
| `protect_source` | true | Preserve every original sample. Turning this off permits blending within the feather distance inside extended edges. |
| `blend` | 0.8 | Seam correction strength from 0 to 1. |
| `feather` | 8 | Depth of seam blending in pixels. Zero disables seam correction. |
| `patch_size` | 16 | Positive patch edge in pixels. Larger patches can retain larger structures and take longer to match. |
| `candidates` | 48 | Positive number of donor placements to compare per patch. |
| `search_radius` | 24 | Maximum displacement in pixels per axis between the current frame and each neighbour. Zero restricts matches to the same coordinates. |
| `temporal_radius` | 2 | Maximum frames to look ahead and behind. Zero uses spatial synthesis alone. |
| `temporal_strength` | 1 | Weight from 0 to 1 for motion-aligned information. Zero disables the temporal pass. |
| `scene_cut_threshold` | 0.16 | Normalized mismatch threshold from 0 to 1. Lower values reject dissimilar views sooner. Zero accepts exact matches only. |
| `workers` | 0 | All available CPU cores. A positive integer requests that worker count, including in YOLO mode. |
| `overwrite` | false | Permit replacement of an existing output after the completed file has been flushed. |

## Media and reconstruction

Use PNG, JPEG, BMP or binary PPM stills and save as PNG or binary PPM. Use PNG for transparency. Movies use the precision video reader and write MP4 or MOV. A single timed video track is required. For indexed MP4 and MOV sources the writer carries over presentation intervals, track edits, colour and pixel aspect information, audio packets and supported caption tracks. Other supported indexed sources use their presentation timeline and compressed audio where available, with decoded PCM for other audio. Allow room beside the destination for a lossless export. Odd offsets on subsampled video can require full chroma resolution to keep the original colour samples intact.

Spatial extension grows overlapping strips from measured source patches, scores the known overlap and blends along shared edges. A coarse quadratic field is fit to samples spaced by half a patch across the whole source. Its measured fit confidence controls how much broad colour and curvature guide the unseen canvas; textured regions stay led by source exemplars. The video pass compares original frames in both directions, refines camera motion at boundary patches and stops at scene changes. It favours newly visible source pixels. Where none are available, it blends a motion-compensated prediction from the preceding canvas with fresh spatial texture. Only the input window and preceding canvas follow the stream.

The method uses block-level integer motion, a global low-frequency field and local texture examples. The global field improves broad gradients and large smooth backgrounds, while temporal references can reveal content that moves into view elsewhere in the selected frame window. Fast parallax, occlusions and large margins around unique objects can still produce repeated details or visible seams. It cannot recover the identity of an object absent from every input view because this deterministic path does not synthesize semantic content. Try a wider search for fast pans, lower the cut threshold to limit ghosting or reduce the temporal blend for independent motion.

## Research references

- [Image Quilting for Texture Synthesis and Transfer](https://graphics.cs.cmu.edu/people/efros/research/quilting.html) informs patch selection using overlap error and transitions between adjacent patches.
- [Complete and Temporally Consistent Video Outpainting](https://openaccess.thecvf.com/content/CVPR2022W/NTIRE/papers/Dehan_Complete_and_Temporally_Consistent_Video_Outpainting_CVPRW_2022_paper.pdf) informs motion-based propagation of scene observations across frames.
- [Seen-to-Scene](https://arxiv.org/abs/2604.14648) motivates treating observed context and entirely unseen regions separately. This implementation uses deterministic source exemplars for regions without observations.
- [HL-OutPaint](https://arxiv.org/abs/2605.17543) uses global coarse guidance followed by high-resolution refinement for large spatial expansions and long sequences. This implementation applies a measured low-frequency field to deterministic patch synthesis.
- [LongSCOP](https://arxiv.org/abs/2611.12445) highlights long-horizon reference selection and consistency. The current deterministic temporal window remains user-configurable and does not claim semantic identity tracking across a full clip.
