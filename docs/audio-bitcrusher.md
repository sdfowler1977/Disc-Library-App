# Audio bitcrusher

In **Operations**, choose **Audio bitcrusher** and select an audio or movie file. Use **Preview** to listen to the selected track. Set **Mix** to 0 to hear the original and raise it toward 1 to hear more of the effect. Use **Render** with a different output path when ready. **Cancel** discards work in progress.

For example, this command captures one frame in every four, rounds each channel to an 8-bit grid with triangular dither and blends in 25% of the original signal.

```sh
disc-library --audio-bitcrusher render '{"source":"take.wav","output":"mix.wav","bit_depth":8,"rate_divisor":4,"dither":"triangular","seed":27,"mix":0.75}'
disc-library --audio-bitcrusher preview '{"source":"scene.mp4","track":1,"bit_depth":6,"rate_divisor":2.5}'
```

Use the same object with the served `audio_bitcrusher` tool. Include `"action":"preview"` for playback. The default action is `render`. Each result reports the actual track lengths, channel counts, sample rates, effective capture rates, changed sample counts and worker participation.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Existing media file |
| `output` | Required for render | Destination file, with format selected by extension |
| `overwrite` | false | Permit replacement of a different file after a successful render |
| `track` | All for render, first for preview | Zero-based audio index in container order |
| `bit_depth` | 8 | 1–255 bits per wet sample. One bit uses two symmetric levels |
| `rate_divisor` | 4 | Frames per capture, at least 1. Fractional values alternate hold lengths on the source clock |
| `mix` | 1 | Wet fraction from 0 to 1 |
| `dither` | off | `off`, `rectangular`, `triangular` or `highpass` (high-pass triangular) |
| `seed` | 0 | Unsigned 64-bit seed for reproducible, independent channel noise |
| `workers` | 0 | Positive CPU worker count or 0 for automatic selection |
| `buffer_frames` | 0 | Frames per processing buffer or 0 for automatic sizing |
| `resource_mode` | auto | Use the application policy or select `standard`, `performance` or `yolo` |
| `hardware` | true | Use the sound device for preview. False runs a silent preview and reports the processed frames |
| `bitrate_kbps` | 0 | Optional bitrate for a lossy audio export. Leave at 0 for lossless audio and movie soundtrack edits |

Save preferences through the settings registry. File names, action, track index and overwrite permission belong to the individual request. Explicit fields override saved preferences.

```sh
disc-library --settings-set 'audio_bitcrusher={"dither":"highpass","mix":0.6,"workers":4}'
```

The sample-and-hold clock advances once per input frame across all channels. Each channel keeps its own held value. The dither sequence depends on the seed, channel and capture number, so changing the buffer size or CPU count has no effect on the sound. At 48 kHz with a divisor of 4 the effect takes 12,000 captures per second and still writes 48,000 frames per second. The resulting aliasing is intentional.

WAVE-to-WAVE rendering keeps the original PCM or floating-point layout, sample precision, cue points and channel mask. For flat MP4 or MOV video use MP4 (24-bit ALAC audio) or MOV (floating-point PCM). For Matroska video use MKV (floating-point PCM). The movie paths retain the other tracks and their timestamps. Use supported, decodable audio for the selected tracks. A render cannot replace its source, silently discard video or rewrite a fragmented movie. The destination is published atomically after encoding and validation.

## Research references

The bitcrusher is written from scratch against published algorithms and papers:

- [Investigating the Sensitivity of Pre-trained Audio Embeddings to Common Effects](https://arxiv.org/abs/2501.15900) applies bitcrushing as a parameterized audio effect with adjustable strength.
- The audio-effects workflow describes the 8-bit sound, adjustable strength, preview and separate output. The video soundtrack workflow retains the original movie. These establish the user workflow, without specifying a particular quantizer or dither distribution.
- The bitcrusher controls describe resolution, downsampling without changing playback speed, and dry/wet mixing.
- [Time-domain behavior of dithered quantizers](https://aes.org/publications/elibrary-page/?id=6716) discusses triangular dither and the statistics of quantization error.
