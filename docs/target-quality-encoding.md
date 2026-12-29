# Target quality encoding

Open **Operations → Target quality encoding**, choose a source and a new MP4 path, then set the minimum XYB score. **Encode MP4** starts a cancellable job. The panel shows the measured minimum and mean, final size and selected QP for each scene. **Preview** opens the movie. Existing bitrate presets remain available through their usual controls.

The command line and the served `target_quality_encoding` tool use the same fields. For example, to test every H.264 quantizer on a movie with a score floor of 90, run

```sh
disc-library --target-quality-encoding encode '{"source":"input.mov","output":"movie.mp4","target_quality":90}'
```

The tool accepts the object directly or inside `input`. Set standing preferences in Settings or with `--settings-set target_quality_encoding.target_quality=90`. Explicit request fields override saved preferences. Source, output and permission to overwrite apply to one request only.

## How to interpret the result

The encoder compares the decoded candidate against the 8-bit 4:2:0 picture entering H.264. Both are converted to RGB and measured in linear-light luminance and opponent colour coordinates at multiple scales. The score combines local structural similarity and high-frequency detail retention on a 0–100 scale. It measures video compression after input conversion. It excludes alpha, audio and losses from reducing higher-precision sources to 4:2:0. Output is H.264 with AAC soundtracks where present. The MP4 carries playback information only. Scene statistics stay in the response.

Each scene begins with an independent keyframe. A candidate qualifies only if **every frame** meets the floor. Among qualifying candidates the search minimizes sample bytes plus sync table entries. It can discard a losing prefix once a complete passing candidate exists. Equal costs favour higher minimum quality, then higher mean quality. Frame indices are zero-based and `end_frame` is exclusive. `video_bytes` counts compressed samples. `output_bytes` includes sound and container overhead.

With **Stop** (`shortfall: "fail"`, the default), any unreachable scene leaves the destination unchanged and reports its best minimum score, frame, QP and size. **Save + warn** (`"report"`) chooses the highest minimum for that scene. Check `target_met`, `missed_frames`, `warning` and the per-scene results. A score of 100 can be unreachable even at QP 0.

## Search and detection controls

| Field | Default | Effect |
| --- | ---: | --- |
| `target_quality` | 90 | Minimum score from 0 through 100, including fractional values |
| `min_qp`, `max_qp`, `qp_step` | 0, 51, 1 | Inclusive search grid with both endpoints. A larger step tests fewer candidates and can miss a smaller or qualifying encode |
| `keyframe_interval` | 48 | Keyframe interval in frames, with extra keyframes at cuts |
| `audio_kbps` | 192 | AAC bitrate for each soundtrack |
| `workers` | 0 | Automatic CPU scheduling under the current resource mode. Explicit counts apply up to the number of independent jobs |
| `max_frames` | 0 | Whole movie, or a positive number for a prefix |
| `hard_cut_percent` | 30 | Immediate cut when histogram and mean absolute luma changes both reach this percentage of their ranges and the block floor is met. Zero selects adaptive detection alone |
| `adaptive_window`, `cut_margin_percent` | 96, 250 | History length and adaptive margin in percent of the standard deviation |
| `cut_gap_frames` | 1 | Minimum separation of cuts |
| `histogram_bins` | 64 | Luma histogram resolution |
| `block_size`, `block_delta`, `block_change_percent` | 16, 8, 35 | Spatial block edge, change in luma levels and minimum share of changed blocks |
| `overwrite` | false | Allow replacing an existing file after successful encoding |

Allow free space beside the output for the staged movie, one scene of decoded pictures, active compressed candidates and the leading candidate. A full search can take substantially longer than a bitrate encode. Use a short prefix to evaluate the floor before committing to a long export.
