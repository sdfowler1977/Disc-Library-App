# Keyframe restoration

Open **Operations → Keyframe restoration**, pick a source and a separate output
movie, then open **Keyframe corrections**. Frame numbers start at zero and
follow display order. Add a row for each frame you want to restore. Select an
existing row to change or remove it. **Done** closes the editor and discards
unsaved row edits. Under **Shot boundaries**, add the first frame of any shot
that should start a fresh correction. Choose a direction and **Restore movie**.
The result includes the frame numbers used, detected and manual cuts, the
number of propagated frames and the movie path.

For example, the following command brightens a moving rectangle on frame 12,
uses a lighter denoise treatment at frame 38 and starts a new shot at frame 60.
The source must contain at least 61 frames.

```sh
disc-library --keyframe-restoration '{
  "source":"reel.mov",
  "output":"restored.mov",
  "keyframes":[
    {"frame":12,"brightness":0.08,"x":80,"y":90,"width":32,"height":20},
    {"frame":38,"denoise":0.4,"strength":0.6}
  ],
  "cuts":[60],
  "correction_strength":0.9,
  "propagation":"bidirectional",
  "max_distance":24
}'
```

Use the same object as the arguments to the served `keyframe_restoration`
tool. The paired endpoint also accepts the object under `input`. To change a
shared default, use Settings or a command such as
`disc-library --settings-set keyframe_restoration.decay=0.98`.
Explicit fields take priority. Paths, replacement consent, keyframes and cuts
belong to the current request.

## Controls

| Field | Default and meaning |
| --- | --- |
| `source`, `output` | Both required. Use MP4, M4V or MOV for output. MOV is recommended for uncompressed high-depth pictures with alpha. |
| `overwrite` | False. Enable for this export only to replace an existing regular file. |
| `keyframes` | An array of frame numbers or correction rows. With no entries, each shot starts with a keyframe. With manual entries alone, shots without one pass through unchanged. |
| `keyframe_interval` | Zero leaves the selection above intact. A positive number adds regularly spaced frames starting at every shot boundary. Manual rows take priority at coincident positions. |
| `cuts` | Optional array of positive frame numbers or rows with `frame`. These augment automatic detection. |
| `scene_cut_threshold` | 0.24. Mean of the largest absolute RGB change at each pixel, normalized to 0–1. Lower values split shots more readily. Identical frames never trigger a cut. |
| `correction_strength` | 1. Overall mix from 0 to 1. Zero preserves source samples. |
| `denoise`, `sharpen` | 0.75 median blend (0–1) and 0.15 detail gain (nonnegative). |
| `brightness`, `contrast` | Offset 0 (−1 to 1) and multiplier 1 (nonnegative) around the signal midpoint. |
| `propagation` | `bidirectional` (Both), `forward` (Later), `backward` (Earlier) or `none` (Off). Off processes keyframes alone. |
| `decay`, `max_distance` | Retain 1 (0–1) per frame and travel up to the whole shot (0). A positive distance limits the number of steps from each keyframe. |
| `search_radius`, `window_radius` | 12 pixels of motion per axis per step, 3 pixels around each patch center. Both are positive integers. |
| `refinements` | 2 subpixel alignment iterations per scale. Zero keeps the discrete patch search. |
| `consistency`, `color_tolerance` | Reject a round-trip displacement error above 1.5 pixels or an aligned channel error above 0.2 of full scale. Color disagreement also reduces the transported correction. |
| `read_cache_frames` | 2 decoded frames minimum and default. Larger caches reduce repeated decoding during backward passes. |
| `workers` | 0 uses available CPU parallelism, including in YOLO mode. Positive values request a specific pool size. Only nonempty work is dispatched. |
| `accelerator` | `auto` schedules compatible native GPUs and NPUs for motion-pyramid convolutions by default. `gpu` or `npu` requests that device class, and `cpu` keeps motion analysis on the CPU. Failed or unavailable accelerator work falls back to the multicore CPU. The result separates discovered devices from devices that actually completed work and reports dispatch counts and fallback reasons. |

Each row requires a unique `frame`. A row can override `denoise`, `sharpen`,
`brightness` and `contrast`. Its optional `strength` (0–1, default 1)
multiplies the overall mix. Per-channel `red`, `green` and `blue` offsets
range from −1 to 1 and default to zero. Specify all four of `x`, `y`,
`width` and `height` for a rectangle in source pixels measured from the top
left. Omit all four to restore the entire frame. The rectangle limits the
correction on the keyframe. The correction follows the underlying motion.

## Motion and export

The engine measures flow on consecutive original pictures. It transports
signed RGB corrections, keeping the target picture's own detail and alpha.
Overlapping patches search a luma pyramid. A local least-squares update
refines the displacement and sample agreement weights the dense field.
The reverse field checks correspondence. Between keyframes the engine
blends valid corrections by frame distance and uses the surviving direction
where the other one is occluded. At a cut both histories are discarded.
Fast motion, repeated patterns, occlusions, flashes and gradual transitions
can cause uncertain matches or missed cuts. Add nearby keyframes and manual
boundaries where needed.

The movie reader supplies display-order frames. For one-video-track MP4 and
MOV sources, the exporter keeps presentation timing, edit lists, track
geometry, playback color boxes and supported sound and auxiliary samples.
It remaps chunk offsets and writes independent video samples. For other
supported containers the reader supplies timing and audio to the movie
writer. An unsupported layout or decode error fails that export. The video
codec is selected from the source depth, chroma and alpha. Lossless and
uncompressed output can be large.

Allow space beside the output for a staged movie and, when propagating
backwards, 16 bytes per pixel per frame in the longest backward interval.
Shorter intervals or a smaller propagation distance reduce that space.
Publication follows file synchronization, a track-layout check and the last
cancellation check. Failure or cancellation before publication leaves an
existing destination in place.

## Research references

- [Blind Video Temporal Consistency](https://perso.liris.cnrs.fr/nicolas.bonneel/consistency/)
  motivates using the unprocessed sequence to guide temporal consistency.
- [Fast Optical Flow using Dense Inverse Search](https://arxiv.org/abs/1603.03590)
  describes multiscale patch alignment and aggregation into dense motion.
- [UnFlow](https://arxiv.org/abs/1711.07837) describes occlusion-aware
  bidirectional estimation. Here the round-trip check operates directly on
  the computed fields.
- [Towards Unified Keyframe Propagation Models](https://arxiv.org/abs/2205.09731)
  discusses propagation of local high-frequency detail. The implementation
  keeps the source detail at each target and warps only the residual.
