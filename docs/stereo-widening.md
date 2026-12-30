# Stereo widening

In Operations, choose **Stereo widening** and select a source. Track numbers
start at zero in file order. The effect works on front left and right.
A single-channel track has no stereo pair. Identical left and right channels
stay identical.

Use **Stereo preview** to hear the result and **Mono check** to audition its
fold-down. With hardware off, monitoring still processes the entire track
and reports measurements. Check `monitor.hardware_active` to see if an
audio device was used. Neither action writes a file. To save the result,
choose **Render**, specify a different output path, and run the operation.
Overwrite is off by default. Cancel discards staged output.

## Command and RPC

Pass the same fields to the `audio_stereo_widening` tool or the command.
The action defaults to `render`. The command accepts an action before
the JSON object or an `action` key inside it.

```sh
disc-library --audio-stereo-widening preview '{"source":"mix.wav","width":1.2,"bass_mono_hz":110}'
disc-library --audio-stereo-widening mono '{"source":"mix.wav","hardware":false}'
disc-library --audio-stereo-widening render '{"source":"clip.mp4","output":"wide.mp4","track":1,"low_width":0.7,"mid_width":1,"high_width":1.3,"mix":0.8}'
disc-library --settings-set 'audio_stereo_widening={"bass_mono_hz":100,"width":1.2}'
```

| Saved control | Default | Meaning |
| --- | ---: | --- |
| `width` | 1.25 | Overall side gain. Zero gives mono at full mix. One is unity. |
| `low_width`, `mid_width`, `high_width` | 1 each | Independent nonnegative side gains, multiplied by overall width. |
| `low_crossover_hz`, `high_crossover_hz` | 250, 2500 | Ordered positive crossover frequencies. Active cutoffs must be below half the sample rate. |
| `bass_mono_hz` | 0 | Center low frequencies by rolling off the wet side signal. Zero disables centering. |
| `mix` | 1 | Fraction of processed signal, from zero (dry) to one (wet). |
| `meter_window_ms` | 400 | Positive window length for locating local cancellation. |
| `workers` | 0 | Zero uses all available CPU cores. A positive count specifies the team size. |
| `resource_mode` | auto | Inherit the configured mode or select `standard`, `performance` or `yolo`. |

Per-run fields override saved controls. Provide `source` and optionally
`track` for every action. Previews accept `hardware` (on by default).
Render takes `output`, optional `overwrite`, and optional `bitrate_kbps`
for bitrate-controlled encoding. Use zero or omit it for the format default.

## Sound and measurements

The sum channel M = (L + R) / 2 stays on the original sample clock.
Only S = (L − R) / 2 is filtered. Forward and reverse filtering avoids a
relative delay. Two complementary splits reconstruct S at equal unit gains.
The mix blends dry and processed side signals before decoding to M ± S.
At full scale, the effect reduces the added side signal to protect the sum.
`protected_frames` counts affected frames. Integer PCM edits quantize a
single opposite-signed increment, so the sample sum stays exact.

Read `before` and `after` together. Correlation is +1 for identical channels
and −1 for inverse polarity. A negative window flags potential cancellation.
`minimum_at_seconds` locates the start of the worst window.
`mono_energy_fraction` measures the power in M divided by the mean channel
power. Undefined ratios are null, including correlation when one channel
is silent. `mono_peak_error` measures the greatest change in the mono
fold-down. Measurements use the selected pair after PCM quantization for
in-place sample edits and before encoding for codec exports.

Keep the original movie extension. PCM edits in WAV/RF64, AVI, Matroska
and supported movie tracks preserve the surrounding bytes. For continuous
MP4, MOV and M4A sample tables the default replacement soundtrack uses
lossless ALAC. A positive bitrate selects AAC. Other movie tracks retain
their packets, clocks and edit lists. Standalone format conversion uses
the shared audio codecs. Choose a lossless format to avoid codec loss.

For AAC-LC, AC-3, ALAC or FLAC in Matroska, a changed track is stored as
32-bit floating-point PCM. This can increase file size. Its packet boundaries,
timecodes and lacing remain aligned with the source. The other tracks, tags,
captions and chapters stay in place. Existing checksums covering changed
data are verified and updated. Fragmented MP4 and compressed AVI audio
require a continuous movie sample table or a PCM soundtrack respectively.

## Research references

The widening design is written from scratch against published algorithms and
standards:

- The mid/side matrix technique encodes a stereo pair as a sum channel and a
  difference channel. Only the difference channel carries the widening gain,
  so the sum channel stays untouched.
- Second-order magnitude-response sections (the Butterworth design, in the
  trapezoidal state-variable form used by the product) split the difference
  channel into low, mid and high bands. Each section runs forward and then
  reverse over the same block, which squares the magnitude response and
  cancels the phase shift, so the bands recombine at equal unit gain.
- Per-band width gains and the phase-correlation measurement follow the
  published stereo-imaging literature on monophonic compatibility: widening
  must reduce the difference channel without disturbing the sum channel.
- Matroska checksum handling follows
  [RFC 8794, section 11.3.1](https://www.rfc-editor.org/rfc/rfc8794.html#section-11.3.1).
