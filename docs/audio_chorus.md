# Audio chorus

Choose **Operations → Audio chorus**. On the first page choose the source
recording or movie, give the output a new filename, and set the sound.
**Next** opens the track, format, CPU and replacement controls. Leave the
track blank to process every soundtrack. **Apply chorus** starts the job.
**Cancel chorus** discards the staged result.

For a stereo recording with a gentle pitch variation, try

```sh
disc-library --audio-chorus recording.wav ensemble.wav --voices 4 --delay-ms 18 --depth-ms 3 --rate-hz 0.7 --stereo-spread 0.8 --feedback -0.12 --mix 0.35
```

The CLI also accepts a JSON object. The served tool is `audio_chorus` and
takes the same fields. This example edits only the second soundtrack.

```sh
disc-library --audio-chorus '{"source":"scene.mp4","output":"ensemble.mp4","track":1,"workers":4}'
```

| Field | Initial value | Effect |
| --- | --- | --- |
| `voices` | 3 | Number of delayed copies. Each has a different modulation phase. |
| `delay_ms` | 20 | Centre delay in milliseconds. |
| `rate_hz` | 0.8 | Modulation cycles per second. Zero holds the delays still. |
| `depth_ms` | 4 | Swing on either side of the centre delay. It cannot exceed the delay. |
| `stereo_spread` | 0.75 | Phase offset between alternating channels, from 0 (together) to 1 (half a cycle). Mono stays mono. |
| `feedback` | 0 | Fraction of the wet signal returned to each channel. Negative values invert the return. The magnitude must be less than 1. |
| `mix` | 0.4 | Wet fraction, from 0 (dry) to 1 (delayed voices only). |
| `track` | All | Zero-based physical audio track index. Other tracks remain in the file. |
| `format` | auto | Inferred from the output extension. An explicit format must agree with the filename. |
| `bitrate_kbps` | 0 | Automatic. Set a positive bitrate only for a format with a bitrate control. |
| `workers` | 0 | Automatic multicore scheduling. A positive count requests that number of workers. |
| `resource_mode` | auto | Use the current budget or choose standard, performance or yolo. Automatic workers in yolo use all available cores. |
| `overwrite` | false | Allow replacement of a separate existing output for this request only. |

Use hyphens in individual CLI flags, such as `--rate-hz` and `--overwrite`.
Persistent defaults use `audio_chorus` or individual keys such as
`audio_chorus.mix`. Explicit request fields take priority. Source, output,
track and replacement permission belong to the current job.

The wet signal is the average of the interpolated voices. Each channel has
its own feedback history. Feedback requires at least one sample of delay at
the shortest point of the swing. The modulation rate must stay below half
the sample rate. The effect keeps the original duration and cuts the delay
tail at the last frame. Strong feedback can clip integer PCM, so allow
headroom in the source.

For a movie, keep its container to preserve its playback tables. MP4 and
MOV edits reuse the picture packets and track timing, with lossless audio
by default. A requested MP4 bitrate selects AAC. Matroska edits retain the
original block timestamps and use floating-point PCM for edited tracks.
An audio-only output cannot carry a source movie. Conversion between
containers uses the available media encoders and can change the codec.
The destination is published only after verification.
