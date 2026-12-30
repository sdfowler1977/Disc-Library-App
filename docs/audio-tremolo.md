# Tremolo and stereo pan

Open **Operations → Tremolo and stereo pan**. Choose a source, enter a separate output filename and set the effect on the first page. **Next** opens the square edge, track, delivery and processing controls. Leave Track blank to process all audio tracks in their original order. Track 0 selects the first soundtrack. A render writes to a temporary file beside the destination. Selecting **Replace existing file** gives permission for that run only. Cancellation or an error before publication leaves the destination untouched.

The command line reads the same fields as the served `audio_tremolo` operation and the `audio_tremolo` tool. For a two-cycle-per-second pulse at 80% depth, run

```sh
disc-library --audio-tremolo '{"source":"Voice.wav","output":"Pulse.wav","waveform":"triangle","rate_hz":2,"depth":0.8}'
```

To pan just the second soundtrack and keep the first intact, run

```sh
disc-library --audio-tremolo '{"source":"Concert.mov","output":"Mix.mov","track":1,"mode":"auto_pan","waveform":"smoothed_square","square_smoothing":0.15,"rate_hz":0.5,"depth":1,"phase_deg":90,"stereo_offset_deg":0,"mix":1}'
```

## Modulation

| Field | Default | Meaning |
| --- | --- | --- |
| `mode` | `tremolo` | Tremolo varies gain. `auto_pan` moves the balance between left and right. |
| `waveform` | `sine` | `sine`, `triangle` or `smoothed_square`. |
| `rate_hz` | 5 | Cycles per second, positive and below half the selected tracks’ sample rates. |
| `depth` | 0.5 | From 0 for bypass to 1 for full attenuation at the trough or full pan. |
| `phase_deg` | 0 | Starting phase in degrees. Zero is the rising midpoint. At 90° the tremolo reaches its peak and auto pan favors the right. |
| `stereo_offset_deg` | 0 | Additional phase advance on the right. Both angles wrap every 360°. |
| `mix` | 1 | Linear blend from 0 for dry to 1 for wet. |
| `square_smoothing` | 0.05 | Fraction of the period used by each smooth transition, greater than 0 and at most 0.5. |

With zero stereo offset and full depth and mix, panning uses complementary equal-power gains. Active mono panning creates a stereo pair. In surround layouts, center and bass stay fixed during panning. Tremolo applies to every speaker. A zero mix or depth preserves mono. The sample clock advances by complete audio frames and carries across processing buffers.

## Delivery and resources

| Field | Default | Meaning |
| --- | --- | --- |
| `format` | `auto` | Infer from the output filename. An explicit format must match the extension. |
| `bitrate_kbps` | 0 | Automatic encoding. A positive bitrate selects a supported lossy rate, including AAC for MP4. |
| `workers` | 0 | Automatic CPU selection. Positive counts take precedence. Only workers with frames to process are started. |
| `buffer_frames` | 0 | Automatic block length. Set a positive frame count to choose the processing block length. |
| `resource_mode` | `auto` | Follow the current budget or choose `standard`, `performance` or `yolo`. Automatic YOLO uses all available cores. |
| `overwrite` | false | Allow replacing an existing, separate regular file on success. |

WAVE to WAVE keeps PCM precision, channel assignments, cues and loops. Standalone conversions use the application's audio codecs. For a finalized MP4 or MOV movie choose MP4 or MOV delivery. For Matroska movies use MKV. The operation copies picture and subtitle packets and retains their timing. Edited movie audio defaults to PCM or lossless encoding. The selected audio must be decodable. The result includes track order, sample rates, channel counts and the actual worker count for each processed track.

Save reusable controls with `disc-library --settings-set 'audio_tremolo={"rate_hz":3.5,"workers":4}'`. Fields set on the current request take precedence. Supply `source`, `output`, `track` and `overwrite` per run.
