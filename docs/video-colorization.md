# Video colorization

Open **Operations → Video colorization**. Choose a grayscale picture or
recording and a new output name. Keep references empty for automatic color.
**Compare** compares the first presentation frame with the proposed
result. **Save copy** processes the whole recording. **Cancel export**
discards the staged copy. Existing files are never replaced.

Use PNG for an image with transparency. Opaque pictures can also use binary
PPM. Image inputs include grayscale and color PNG, binary PGM and PPM, JPEG
and BMP. Choose MOV for a recording. The movie contains lossless PNG
pictures at the original dimensions, so allow more disk space than for a
compressed camera recording. The grading reader accepts AVC, HEVC, motion
JPEG and PNG pictures in supported movie containers. The ISO movie path
requires one video track and supports multiple audio tracks. It keeps the
presentation clock, edits, frame durations and original audio packets.
Other supported containers use the grading reader's timeline and audio
conversion. Unsupported tracks or invalid frame positions fail the job.

## Reference frames

**Reference for frame 0** assigns a colored image to the beginning of the
source. With a colored clip, enter the desired **Frame in reference clip**.
**Reference timeline** adds more rows. Each row specifies a source frame
(`at`), a colored image or clip (`path`), and an optional frame inside
that clip (`frame`, default 0). Both indices count from zero in display
order. Each source position can have one reference. A guide should show
the same composition at that position. Different sizes are scaled to fit.
Transparent areas leave room for automatic color.

**Between references** controls the transition. **Blend** interpolates
between adjacent guides. **Nearest** chooses the closer guide, favoring the
earlier one in a tie. **Previous** holds each guide until the next one.
Outside the covered interval the closest endpoint applies. Color is
re-estimated from the grayscale source on every frame. A black or white
endpoint cannot carry visible color without changing its brightness.

## Command and served operation

```text
--video-colorization scan.pgm scan.png --saturation 1.2
--video-colorization film.mp4 film-color.mov --reference paint.mov --reference-frame 8 --propagation 0.7 --workers 6
```

The command also accepts one JSON object. The served tool
`video_colorization` takes the same object directly or under `input`.

```json
{
  "source": "film.mp4",
  "output": "film-color.mov",
  "references": [
    {"at": 0, "path": "opening.png"},
    {"at": 120, "path": "painting.mov", "frame": 12}
  ],
  "reference_selection": "blend",
  "reference_strength": 0.9,
  "propagation": 0.75,
  "saturation": 1.0,
  "search_radius": 12,
  "patch_radius": 2,
  "tolerance": 0.08,
  "scene_threshold": 0.26,
  "workers": 0
}
```

Use the field names with underscores changed to hyphens for command flags.
`--references` takes a JSON array. Save the preferences as a JSON object
under `video_colorization` in Settings. Source, output and reference files
and their frame assignments belong to the current job. Explicit controls
take precedence over saved values.

| Control | Effect |
| --- | --- |
| Saturation | Nonnegative gain. Zero removes chroma. Gamut limits apply at high gains. |
| Reference strength | Share of matched reference color from 0 to 1. |
| Temporal propagation | Share of reliable prior color in areas without confident guide matches, from 0 to 1. Set to 0 to disable history. |
| Motion search radius | Maximum horizontal and vertical displacement in pixels. Zero matches the same coordinate. |
| Patch radius | Pixel spacing for local structure and texture measurements. Zero uses the center alone. |
| Luma match tolerance | Positive scale in normalized luma units. Lower values reject less similar patches more strongly. |
| Scene cut threshold | Reset history when the mean absolute lightness difference exceeds this fraction of full scale, from 0 to 1. |
| CPU workers | Zero selects all available logical CPUs. A positive value requests that exact worker count. |

## Algorithm and research references

Automatic color is a plausible estimate. The [Colorful Image
Colorization](https://arxiv.org/abs/1603.08511) discussion of ambiguity and
texture cues motivates overlapping color choices. The local estimator uses
multi-scale contrast, edge-weighted tone, and image position with a stable
palette for diffuse surfaces, foliage, shadows and sky. These cues can
misidentify materials. Supply a painted guide when actual hues matter.

[Deep Exemplar-Based Video Colorization](https://arxiv.org/abs/1906.09909)
combines reference correspondence with recurrent color. This implementation
searches the **source** at each guide's position and the previous source
frame using luminance and local gradients. Comparing unpainted frames avoids
exposure differences introduced by the artist. Match error and alpha weight
the vote. Direct correspondence limits drift, and history fills weaker
matches. [Consistent Video Colorization via Palette
Guidance](https://arxiv.org/abs/2501.19331) motivates maintaining color
context across frames. Large displacements, occlusion and visually identical
regions may require another guide. The implementation uses deterministic
image analysis without trained weights or external inference.

The [BT.709 signal definition](https://www.itu.int/rec/R-REC-BT.709/en)
provides the default luma coefficients. The decoded frame's matrix takes
precedence when available. A shared chroma gain keeps all channels in gamut,
then the green code is rounded against the source luma. The reported
`max_luma_error` is the maximum absolute difference in normalized coded
luma after quantization. Alpha stays on its original sample grid. RGB
pictures use full range and identity matrix signaling as specified in
[PNG color information](https://www.w3.org/TR/png-3/#11cICP).

The [video sample description](https://developer.apple.com/documentation/quicktime-file-format/video_sample_description)
defines the optional four-byte terminator after the last MOV extension.
Playback metadata is extracted from complete atoms before checking for that terminator.
