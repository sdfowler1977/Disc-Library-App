# Space-time restoration

Open **Operations → Space-time restoration**. Pick a source video and a new
MP4 or MOV file. The first page controls size, cadence, detail and motion.
Use **Next** for matching, scheduling and encoding. **Restore video** starts
the job. **Cancel** stops it before publication. The result includes the
output path, picture count, dimensions, motion statistics and worker count.

The same operation is available as the served tool `space_time_restoration`
and the following CLI command.

```sh
disc-library --space-time-restoration '{"source":"scan.mov","output":"restored.mov","output_width":1920,"target_fps":"60000/1001","detail_strength":0.75,"workers":4}'
```

The tool accepts the same fields as the CLI object. Use `source` (or
`source_path`) and `output` on each call. Save other defaults with
`--settings-set space_time_restoration.detail_strength=0.75` or through
Settings. Request fields override saved values.

To include restoration in a delivery, choose **Add step**. The render queue
supplies the source and output paths. A final restoration step can deliver
MP4 or MOV. Set the raster and codec in that step to preserve its precision
through publication. The queue's H.264 bitrate only supplies a default for
an explicitly selected H.264 encoder.

| Field | Default | Effect |
|---|---|---|
| `output_width`, `output_height` | 0, 0 | Double both dimensions. Set one to derive the other at the source pixel ratio or set both for an exact raster. |
| `target_fps` | `double` | Split each source duration into two, including variable durations. Use `source` for the original cadence. A positive number or fraction such as `60000/1001` sets a fixed cadence with a shortened last sample if needed. |
| `detail_strength` | 0.65 | 0 uses linear filtering. Increasing toward 1 adds complementary subpixel observations at source instants and increases interpolating cubic contrast. |
| `scene_cut_threshold` | 0.2 | Normalized change threshold from 0 to 1. Decrease it if short cuts blend. Increase it if a pan is mistaken for a cut. |
| `occlusion_threshold` | 0.12 | Maximum normalized channel mismatch from 0 to 1. Lower values reject more matches at revealing edges. |
| `search_radius` | 0 | Maximum displacement per axis in source pixels. Automatic uses one twelfth of the longer side, rounded up. |
| `block_size` | 8 | Positive patch width in source pixels. Small patches follow fine movements. Large patches give distinct textures more influence. |
| `workers` | 0 | Automatic CPU scheduling under the active resource mode. A positive integer specifies the worker count, including values above the detected CPU count. |
| `video_codec` | `auto` | Choose `h264`, `yuv16` or `rgba16` to override automatic selection. |
| `bitrate_kbps`, `keyframe_interval` | 0, 0 | H.264 target bitrate and intra period in frames. Zero uses the throughput-based bitrate and the encoder's default interval. |

## Playback and file safety

The operation uses the application's precision video reader. Automatic
encoding selects H.264 for ordinary 8-bit 4:2:0 video at even dimensions
of at least 16 pixels. High-depth RGB and alpha use uncompressed 16-bit RGBA.
Other high-depth, full-chroma or odd-sized video uses uncompressed 16-bit
YUV. These formats need more disk space and a compatible player. Explicit
H.264 converts to 8-bit 4:2:0. Only RGBA preserves alpha. The movie format
requires 16-bit width and height fields and a representable sample clock.

Presentation times are cumulative. The last picture holds to the source
end. Audio stays on its own clock. Supported MP4/MOV soundtracks retain
packet durations, language, default selection and offsets. Audio formats
include AAC-LC, AC-3, ALAC and PCM. An unsupported sound description fails
the operation. Other reader inputs use decoded PCM. MP4/MOV export also
carries the title, chapters, timed text (`tx3g`), color description, available
ICC profile and static mastering and light-level metadata.

The writer stages a unique sibling file. It checks the sample table, track
count and geometry, syncs the movie, then publishes only if the destination
is still absent. An existing destination is always protected. Errors and
cancellation discard the staged file.

## Reconstruction and research references

1. A pyramid of overlapping patches estimates motion in both directions.
   Quadratic refinement locates a fractional displacement. Direct half-sample
   comparisons near zero motion help reject false matches against repeated
   patterns. Each pixel chooses
   a nearby match using local color agreement and patch cost. One pair of
   fields serves every requested instant in the interval, following the
   motion reuse principle in [Many-to-Many Splatting for Efficient Video Frame Interpolation](https://openaccess.thecvf.com/content/CVPR2022/papers/Hu_Many-to-Many_Splatting_for_Efficient_Video_Frame_Interpolation_CVPR_2022_paper.pdf).
2. Visibility depends on bounds, photometric error and the return distance
   after a forward and a backward step. The motion-dependent consistency
   tolerance follows [UnFlow](https://cdn.aaai.org/ojs/12276/12276-13-15804-1-2-20201228.pdf).
   A large picture change with a global color shift or many rejected
   matches marks a cut. Hold the outgoing image until the incoming timestamp.
3. Project samples directly onto the requested spatial and temporal grid.
   Fractional offsets can contribute detail even at original frame times.
   This uses the joint projection principle of [Residual Motion Splatting for Continuous Space-Time Video Super-Resolution](https://arxiv.org/abs/2610.38499).
   The Rust implementation uses explicit trajectories and measured pixels.
4. At each output pixel, gather contributions in a deterministic order.
   Exponential confidence weighting draws on [Softmax Splatting for Video Frame Interpolation](https://openaccess.thecvf.com/content_CVPR_2020/papers/Niklaus_Softmax_Splatting_for_Video_Frame_Interpolation_CVPR_2020_paper.pdf).
   Filter with premultiplied alpha and bound the result to the local range.
   Occluded observations stay on their own side. Where projected support is
   insufficient, reconstruct spatially from the nearer image.

Repeated textures, motion beyond the search radius and large disocclusions
can leave ambiguous matches. Adjust the radius and patch size for the shot.
The method uses measured correspondence without training data or weights.
