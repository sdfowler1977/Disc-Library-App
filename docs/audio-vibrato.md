# Audio vibrato

In **Operations → Audio vibrato**, choose the source and a different output
file. Choose a waveform and set the pitch controls. **Next** opens the track,
format, processing and overwrite controls. **Run operation** renders the file
and shows the compensated latency for each selected track.

For a gentle sine vibrato that fades in over half a second, run

```sh
disc-library --audio-vibrato voice.wav take.wav --rate-hz 5 --depth-cents 25 --fade-in-ms 500
```

To process only the second soundtrack of a movie, run

```sh
disc-library --audio-vibrato clip.mov mix.mov --track 2 --waveform smoothed_square --square-smoothing 0.25 --stereo-offset-deg 90 --mix 0.75
```

The command also accepts a JSON object. Use the same object as the parameters
for the served `audio_vibrato` method or the arguments of the `audio_vibrato`
tool. For example,

```json
{
  "source": "voice.wav",
  "output": "take.flac",
  "waveform": "triangle",
  "rate_hz": 4.5,
  "depth_cents": 40,
  "phase_deg": -90,
  "fade_in_ms": 100,
  "mix": 0.8,
  "workers": 3
}
```

## Controls

JSON names use underscores where command options use hyphens.

| Option | Default | Effect |
| --- | --- | --- |
| `--waveform` | `sine` | Choose `sine`, `triangle` or `smoothed_square`. |
| `--rate-hz` | 5 | Cycles per second, positive and below half the sample rate. |
| `--depth-cents` | 35 | Half the peak-to-peak pitch interval. Zero bypasses modulation. |
| `--phase-deg` | 0 | Starting phase. At 0° the pitch rises through the midpoint. |
| `--fade-in-ms` | 0 | Time for modulation to reach full strength. |
| `--stereo-offset-deg` | 0 | Additional phase on right speakers. Mono ignores this offset. |
| `--mix` | 1 | Wet fraction from 0 (dry) to 1 (fully processed). |
| `--square-smoothing` | 0.1 | Fraction of the square cycle spent in smooth transitions, greater than 0 and at most 1. |
| `--track` | 0 | All audio tracks, or a one-based audio track number in file order. |
| `--format` | `auto` | Infer from the output extension. An explicit format must match that extension. |
| `--bitrate-kbps` | 0 | Automatic encoding. A positive value requires a format with a bitrate control. |
| `--buffer-frames` | 0 | Automatic block size, or a positive frame count. |
| `--workers` | 0 | Automatic scheduling, or an explicit number of CPU workers. |
| `--resource-mode` | `auto` | Follow the current setting or select `standard`, `performance` or `yolo`. |
| `--overwrite` | off | Permit replacement of this destination after a successful render. |

Save defaults with, for example,
`disc-library --settings-set 'audio_vibrato={"rate_hz":4,"mix":0.6}'`.
Paths and replacement permission belong to individual runs.

## Playback and timing

Vibrato varies the sample read position. The mean read rate over a cycle is
one, so the pitch oscillates without accumulating a timing error. The processor
retains phase and sample history between buffers. It delays delivery until the
interpolation window is available, then drains the remaining frames at the end.
The output keeps its original frame count without a leading gap. The response
includes `latency_frames` and `latency_ms` per track and reports the longest
delay at the top level. Both dry bypass and zero depth have zero latency.

Use WAV to keep the source WAV sample representation and speaker mask. For
movies, keep the same container when possible. Finalized MOV and MP4 inputs
can keep the picture, edit lists, chapters and unselected soundtracks while
replacing a selected track. Matroska delivery carries the picture timestamps
and encodes the sound as FLAC. An unsupported stream or an invalid source
causes a local error. Cancellation and failed renders leave existing output
files in place.
