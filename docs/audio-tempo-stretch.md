# Audio tempo

In **Operations → Audio tempo**, choose the source file and a separate destination. Set **Tempo** to a playback multiplier. At `1.25`, a minute becomes 48 seconds. At `0.8`, it becomes 75 seconds. Leave pitch and transient preservation enabled to keep voices at their original pitch and protect sharp attacks.

The command line accepts one JSON object. The served `audio_tempo_stretch` tool accepts the same fields.

```sh
disc-library --audio-tempo-stretch '{"source":"speech.wav","output":"shorter.wav","tempo":1.25}'
disc-library --audio-tempo-stretch '{"source":"rehearsal.mp4","output":"practice.mov","tempo":0.8,"match_video":true,"workers":4}'
disc-library --settings-set 'audio_tempo_stretch.preserve_transients=true'
```

| Field | Default | Effect |
| --- | --- | --- |
| `source`, `output` | Required | File paths. The output extension selects the container. |
| `tempo` | 1 | Positive speed ratio. Each track gets the nearest whole number of frames at its original sample rate. |
| `preserve_pitch` | true | Align overlapping waveforms across all channels together. Switch off to let pitch follow speed. |
| `preserve_transients` | true | Locate sharp changes and place each protected attack on the new clock. |
| `match_video` | true | Retime video as well. When off, picture timing stays fixed and the soundtracks may end before or after the picture. |
| `window_ms`, `search_ms` | 40, 15 | Window length and alignment search radius for pitch preservation. Longer windows help with low notes. A zero radius disables the search. |
| `transient_ms`, `transient_threshold` | 6, 4 | Protected attack length and onset energy ratio. Increase the ratio to protect fewer events. |
| `sinc_lobes` | 16 | Filter support when pitch follows speed. More lobes sharpen the cutoff and take longer. |
| `bitrate_kbps` | 0 | Automatic by format. For MP4 or M4A, zero selects ALAC and a positive value requests AAC. |
| `workers` | 0 | Automatic CPU count. A positive value requests a specific worker count. |
| `resource_mode` | auto | Inherit the current mode or select `standard`, `performance` or `yolo`. |
| `overwrite` | false | Allow replacing an existing file on this run only. Publication follows encoding, verification and a final cancellation check. |

Settings use the `audio_tempo_stretch.` prefix. Request fields override saved settings. File paths and overwrite permission belong to the request.

Use WAV for a single floating-point track. Use MOV for floating-point soundtracks with picture, MP4 for compressed soundtracks with picture, or MKV for supported pictures with FLAC soundtracks. An audio-only extension extracts the sound. Choose a multitrack container for multiple soundtracks. The operation reports track order, sample rates, channel counts, frame counts, protected attacks and worker participation.

The pitch-preserving path uses one alignment decision for every channel in an interleaved frame. Strong transients are separated from the signal during alignment and restored at their scaled times. Extreme ratios and overlapping pitched sources can produce audible repetition or modulation. A longer search can help when the dominant period is long.

## Research references

The [file audio effects guide](https://audials.com/how-to/en/how-to-improve-music-quality-with-ai-enhancer/) describes speed adjustment through a tempo effect on a selected file. [A Review of Time-Scale Modification of Music Signals, section 4](https://www.mdpi.com/2076-3417/6/2/57) describes waveform similarity overlap-add and explains why successive windows may duplicate or skip transients.
