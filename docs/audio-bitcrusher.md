# Audio bitcrusher

In **Operations**, choose **Audio bitcrusher** and select an audio or movie file. Use **Preview** to listen to the selected track. Set **Mix** to 0 to hear the original and raise it toward 1 to hear more of the effect. Use **Render** with a different output path when ready. **Cancel** discards work in progress.

For example, this command drives input gain by +3 dB, quantizes to 5.5 bits with low-bit floor preservation, downsamples to 8 kHz with interpolation smoothing and clock jitter, rolls off aliasing above 6 kHz, and blends in 25% of the original signal.

```sh
disc-library --audio-bitcrusher render '{"source":"take.wav","output":"mix.wav","bit_depth":5.5,"downsample_hz":8000,"low_bit_mode":"preserve","in_gain_db":3,"smooth":0.6,"scale":0.4,"jitter":0.25,"lp_cutoff_hz":6000,"dither":"triangular","seed":27,"mix":0.75}'
disc-library --audio-bitcrusher preview '{"source":"scene.mp4","track":1,"bit_depth":6,"rate_divisor":2.5,"bit_op":"invert","bit_mask":128}'
```

Use the same object with the served `audio_bitcrusher` tool. Include `"action":"preview"` for playback. The default action is `render`. Each result reports the actual track lengths, channel counts, sample rates, effective capture rates, changed sample counts, and worker participation.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Existing media file |
| `output` | Required for render | Destination file, with format selected by extension |
| `overwrite` | false | Permit replacement of a different file after a successful render |
| `track` | All for render, first for preview | Zero-based audio index in container order |
| `bit_depth` | 8 | Continuous bits per wet sample, finite and at least 1 (`log2(2) = 1` bit minimum for binary quantization). Unbounded above 1; depths above IEEE 754 `f64::MAX_EXP` (1024) pass through at full binary64 precision |
| `rate_divisor` | 4 | Frames per capture, finite and at least 1 (decimation cannot exceed the source clock). Fractional values alternate hold lengths on the source clock. Used when `downsample_hz` is 0 |
| `downsample_hz` | 0 | Target decimation rate in Hz (`0` defers to `rate_divisor`). Positive values derive `effective_divisor = max(sample_rate / downsample_hz, 1.0)` |
| `mix` | 1 | Normalized wet blend fraction in `[0, 1]` (`0` dry, `1` wet) |
| `dither` | off | `off`, `rectangular`, `triangular` or `highpass` (high-pass triangular) |
| `low_bit_mode` | truncate | Sub-resolution handling below the 1-LSB floor: `truncate` (discard), `preserve` (retain unquantized), or `noise` (replace with deterministic seeded noise) |
| `smooth` | 0 | Normalized interpolation blend in `[0, 1]` from `0` (stepped zero-order sample-and-hold) to `1` (causal first-order linear interpolation between captures) |
| `in_gain_db` | 0 | Pre-crush input drive in decibels (`gain = 10^(dB / 20)`). Any finite dB with a finite linear gain is accepted |
| `out_gain_db` | 0 | Post-crush wet output gain in decibels (`gain = 10^(dB / 20)`). Any finite dB with a finite linear gain is accepted |
| `scale` | 0 | Normalized low-amplitude quantization scaling in `[0, 1]` using ITU-T G.711 μ-law companding (`μ = 255 * scale`) |
| `jitter` | 0 | Normalized decimation clock randomization depth in `[0, 1]`, bounded to `±((period / 2) - 1)` ticks to guarantee strict monotonic capture ordering |
| `hp_cutoff_hz` | 0 | Post-crush 2nd-order Butterworth high-pass filter cutoff in Hz (`0` off; positive values must stay strictly below Nyquist `sample_rate / 2`) |
| `lp_cutoff_hz` | 0 | Post-crush 2nd-order Butterworth low-pass filter cutoff in Hz (`0` off; positive values must stay strictly below Nyquist `sample_rate / 2`) |
| `bit_op` | none | Bit-grid logic operation on quantized words: `none`, `invert` (XOR `bit_mask`), `zero` (clear `bit_mask`), or `copy` (copy bit `bit_copy_source` into `bit_mask`) |
| `bit_mask` | 0 | Unsigned 64-bit bitmask selecting affected bit positions (bit 0 = LSB; active up to `u64::BITS = 64` bits) |
| `bit_copy_source` | 0 | Zero-based source bit index (`u32`) copied into `bit_mask` when `bit_op` is `copy` |
| `seed` | 0 | Unsigned 64-bit seed for reproducible, independent dither, low-bit noise, and clock jitter |
| `workers` | 0 | Positive CPU worker count or 0 for automatic selection |
| `buffer_frames` | 0 | Frames per processing buffer or 0 for automatic sizing |
| `resource_mode` | auto | Use the application policy or select `standard`, `performance` or `yolo` |
| `hardware` | true | Use the sound device for preview. False runs a silent preview and reports the processed frames |
| `bitrate_kbps` | 0 | Optional bitrate (`u32`, up to `u32::MAX`) for a lossy audio export. Leave at 0 for lossless audio and movie soundtrack edits |

Save preferences through the settings registry. File names, action, track index, and overwrite permission belong to the individual request. Explicit fields override saved preferences.

```sh
disc-library --settings-set 'audio_bitcrusher={"bit_depth":5.5,"low_bit_mode":"preserve","smooth":0.5,"dither":"highpass","mix":0.6,"workers":4}'
```

## Signal path and determinism

The wet path runs in `f64` precision in the following order:

1. **Input gain**: scales the input sample by `10^(in_gain_db / 20)`.
2. **Amplitude scaling (`scale`)**: applies forward ITU-T G.711 μ-law compression (`μ = 255 * scale`) to increase quantization resolution at low signal amplitudes.
3. **Quantization & low-bit floor (`bit_depth`, `dither`, `low_bit_mode`)**: adds capture-indexed dither and quantizes to signed two's-complement N-bit PCM levels `[-2^(B-1), 2^(B-1) - 1]` (or two symmetric levels `±0.5` at `bit_depth = 1`). Below 1 LSB, `truncate` discards residual detail, `preserve` retains the sub-LSB signal, and `noise` substitutes deterministic seeded noise.
4. **Bit-grid logic (`bit_op`, `bit_mask`, `bit_copy_source`)**: applies `invert`, `zero`, or `copy` on the offset-binary quantized word.
5. **Inverse amplitude expansion (`scale`)**: expands the quantized sample back to linear amplitude.
6. **Decimation, clock jitter, and smoothing (`rate_divisor`, `downsample_hz`, `jitter`, `smooth`)**: advances on an exact `2^52`-tick (`f64::MANTISSA_DIGITS - 1`) frame clock. `smooth = 0` performs stepped zero-order sample-and-hold; raising `smooth` toward `1` blends in causal first-order linear interpolation between consecutive captures to tame stair-step aliasing without introducing lookahead latency.
7. **Post-crush filtering (`hp_cutoff_hz`, `lp_cutoff_hz`)**: applies 2nd-order Butterworth (`Q = 1 / sqrt(2)`) high-pass and/or low-pass biquads on each channel independently.
8. **Output gain and mix (`out_gain_db`, `mix`)**: scales the filtered wet signal by `10^(out_gain_db / 20)` and crossfades with the dry signal.

All random sequences (dither, low-bit noise, and clock jitter) are indexed by deterministic capture event number and channel key rather than buffer or worker boundaries, so changing `buffer_frames` or `workers` produces identical output samples.

## Format and numeric bound references

Every fixed numeric bound and format limit in the bitcrusher implementation corresponds to a published standard or mathematical invariant:

- **Minimum `bit_depth` = 1**: binary quantization requires at least 2 levels (`log2(2) = 1` bit); there is no artificial upper cap.
- **Signed PCM range `[-2^(B-1), 2^(B-1) - 1]` and normalized full-scale `[-1, 1]`**: two's-complement integer PCM convention (RIFF WAVE / ISO PCM) and 0 dBFS digital full-scale clip; 8-bit WAVE PCM uses unsigned midpoint 128 (`0x80`); 16-bit preview PCM uses `i16::MIN..=i16::MAX` (`2^15 = 32768`); 32-bit signed PCM uses `2^31 = 2147483648`.
- **Unit-interval controls (`mix`, `smooth`, `scale`, `jitter`) ∈ `[0, 1]`**: normalized linear blend / intensity parameters.
- **ITU-T G.711 μ-law constant `μ = 255`**: ITU-T Recommendation G.711 companding law.
- **Butterworth filter `Q = 1 / sqrt(2)` and cutoff `< sample_rate / 2`**: 2nd-order maximally flat Butterworth biquad (Audio EQ Cookbook) and Nyquist–Shannon sampling theorem.
- **Clock tick scale `2^52` (`f64::MANTISSA_DIGITS - 1`) and `u64` stream divisor ceiling `2^64`**: IEEE 754 binary64 significand width and 64-bit unsigned frame index range.
- **Bit-grid operation word width `<= 64` (`u64::BITS`)**: Rust `u64` bitmask width covering bit positions `0..=63`.
- **Preview hardware pacing `rate / 50` (20 ms)**: RFC 6716 standard 20 ms interactive audio frame duration for prompt cancellation.
- **Container & codec packet boundaries**: EBU Tech 3306 RF64 `ds64` minimum chunk (28 bytes), RFC 2361 `WAVEFORMATEXTENSIBLE` `fmt` chunk (40 bytes), ISO/IEC 14496-3 AAC-LC access unit (1024 samples), ATSC A/52 AC-3 syncframe (1536 samples), ISO/IEC 11172-3 / 13818-3 MPEG audio frames (384 / 576 / 1152 samples), RFC 9639 FLAC block sizes, ISO/IEC 14496-12 `AudioSampleEntry` 16.16 `samplerate` field (`u16::MAX`) and `stsz` 32-bit sample byte count (`u32::MAX`), RFC 8794 EBML 8-octet VINT maximum payload (`2^56 - 2`), and Rust `u32::MAX` for `bitrate_kbps` / `bit_copy_source`.
- **UI outline text rasterizer (`src/ui_font.rs`)**: OpenType 1.9 `sfntVersion` (`0x00010000` / `true`), BMP `cmap` format 4 (`0xFFFF`), `F2DOT14` scale (`2^14 = 16384`), quadratic curve flattening tolerance `<= 1 / u8::MAX` (1 LSB of 8-bit alpha coverage) bounded by IEEE 754 binary32 `f32::MANTISSA_DIGITS` (24) subdivisions and `f32::EPSILON` horizontal-edge threshold, 8-bit sRGB / alpha channel range `0..=255` (`u8::MIN..=u8::MAX`), positive outline height `>= 1` px, and embedded 6×9 fallback bitmap cell minimum 1:1 height `9` px.

WAVE-to-WAVE rendering keeps the original PCM or floating-point layout, sample precision, cue points, and channel mask. For flat MP4 or MOV video use MP4 (24-bit ALAC audio) or MOV (floating-point PCM). For Matroska video use MKV (floating-point PCM). The movie paths retain the other tracks and their timestamps. Use supported, decodable audio for the selected tracks. A render cannot replace its source, silently discard video, or rewrite a fragmented movie. The destination is published atomically after encoding and validation.

## Research references

The bitcrusher is written from scratch against published standards, algorithms, and papers:

- [ITU-T Recommendation G.711](https://www.itu.int/rec/T-REC-G.711) specifies μ-law companding (`μ = 255`) for increased quantization precision at lower signal amplitudes.
- [Audio EQ Cookbook](https://webaudio.github.io/Audio-EQ-Cookbook/audio-eq-cookbook.html) specifies 2nd-order Butterworth high-pass and low-pass biquad filter coefficients (`Q = 1 / sqrt(2)`).
- [Time-domain behavior of dithered quantizers](https://aes.org/publications/elibrary-page/?id=6716) discusses rectangular, triangular, and high-pass triangular dither and quantization error statistics.
- [Investigating the Sensitivity of Pre-trained Audio Embeddings to Common Effects](https://arxiv.org/abs/2501.15900) models bitcrushing as a parameterized audio effect with adjustable strength.
- Published bitcrusher DSP specifications establish the full control floor: continuous fractional bit depth, sub-LSB low-bit floor modes (`truncate`, `preserve`, `noise`), per-bit logic operations (`invert`, `zero`, `copy`), input/output gain staging, sample-rate decimation (`rate_divisor` and `downsample_hz`), interpolation smoothing, low-amplitude scaling, downsampling clock jitter, post high-pass/low-pass filters, and dry/wet mix.
