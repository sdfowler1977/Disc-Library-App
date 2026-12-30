# Audio bandwidth extension

Open **Operations → Audio bandwidth extension**. Start with **Analyze** to see the highest significant frequency on each track. Use **Preview** to compare the same passage with and without the additional harmonics. The preview file contains the original passage at the selected output rate followed by the reconstructed passage. Choose **Render** to process the complete recording or all soundtracks of a movie.

Reconstruction estimates missing partials and extends a measured aperiodic spectral texture from the recorded sound. It cannot recover the exact information lost in an earlier encode. Use a lower strength if sibilants become too bright. A crossover of zero follows the measured edge for partials and uses the octave below that edge to estimate aperiodic texture. To protect a wider band, enter a higher frequency below half the destination rate. Silence, constant signals and spectra with no room above the crossover require no added signal.

## Command line

```sh
disc-library --audio-bandwidth-extension analyze '{"source":"recording.mp3"}'
disc-library --audio-bandwidth-extension preview '{"source":"recording.mp3","output":"comparison.wav","sample_rate":44100,"preview_start_s":15,"preview_duration_s":3}'
disc-library --audio-bandwidth-extension '{"source":"recording.flac","output":"extended.flac","sample_rate":96000,"strength":0.6,"crossover_hz":15500}'
disc-library --audio-bandwidth-extension '{"source":"movie.mp4","output":"soundtrack.mp4","sample_rate":48000,"workers":4}'
```

The served RPC method and tool name are both `audio_bandwidth_extension`. Supply the same fields as JSON parameters or as the arguments to `tools/call`. Omit `action` for a full render. For instance, this request analyzes all tracks without writing a file.

```json
{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"audio_bandwidth_extension","arguments":{"action":"analyze","source":"movie.mkv"}}}
```

Use the operation's **Cancel** control or the RPC `notifications/cancelled` notification with the active request ID. A file is encoded into a private sibling directory, decoded and compared with the render, flushed and then published. The source and output must be separate. Replacing an existing regular file requires `overwrite:true` for that invocation. The operation checks cancellation again just before publication.

## Settings

Each field below can be set on the operation or saved as a default. An explicit value takes precedence. For example, `disc-library --settings-set 'audio_bandwidth_extension={"sample_rate":48000,"strength":0.4}'` changes the default rate and strength. Paths and permission to replace an output stay local to the request.

| Field | Default | Meaning |
| --- | ---: | --- |
| `sample_rate` | 96000 | Destination Hz, a positive integer representable by the selected format |
| `strength` | 0.5 | Gain on the added signal from 0 to 1. Zero gives rate conversion alone |
| `crossover_hz` | 0 | Lower boundary for new harmonics, or zero for automatic detection |
| `threshold_db` | -60 | Negative level relative to the strongest spectral peak. A less negative value ignores more low-level content |
| `fft_size` | 2048 | Window length in samples, a power of two of at least 8. Larger windows resolve closer tones |
| `sinc_radius` | 32 | Resampling filter radius in samples, at least 2. Larger values sharpen the transition band |
| `harmonic_decay` | 1.5 | Positive exponent on harmonic order. Larger values reduce higher overtones |
| `bitrate_kbps` | 0 | Bitrate for MP3, MP2, AAC, AC-3, Ogg Vorbis, Opus, M4A and MP4 audio. Zero keeps the format default |
| `preview_start_s` | 0 | Nonnegative start time within the chosen audio track |
| `preview_duration_s` | 5 | Positive length of each half in seconds, shortened at the track end |
| `preview_track` | 0 | Track index in source audio order, starting at zero |
| `workers` | 0 | Zero uses the resource profile. A positive count requests that many worker slots |
| `resource_mode` | auto | Follow the current profile, or choose `standard`, `performance` or `yolo`. Automatic YOLO uses all available CPU cores |

## Signal, compute, and file handling

- Analysis combines peak powers from overlapping Hann windows across all channels. A three-bin estimator locates spectral peaks between FFT bins. Opposite-polarity channels cannot cancel each other in this measurement.
- A centered Blackman-windowed sinc filter converts the original samples on a rational clock. Downsampling widens the filter support to suppress aliasing. The frame count is rounded once per track.
- Reconstruction separates periodic and aperiodic high-band components in each analysis frame:
  - **Periodic/harmonic path:** multiplies each measured partial's frequency and center phase by integer orders, attenuates occupied bands, and omits orders at or beyond Nyquist.
  - **Aperiodic/consonant texture path:** measures spectral flatness (Wiener entropy) and upper-band spectral tilt in the source band below the edge, extrapolates the broadband spectral envelope above the active boundary with deterministic per-frame phase decorrelation, and attenuates occupied bins so tonal signals experience no broadband leakage while fricatives and broadband air are reconstructed without periodic comb artifacts.
  - Both paths combine in a fixed frame order with a quarter-window hop, preserving the original signal on a separate delay-compensated path.
- Heterogeneous compute discovery inspects available OS GPU/NPU accelerators alongside the active accelerator policy and R16 resource budget, evaluates batched STFT eligibility (preserving `f64` precision on CPU for double-precision sources), dispatches eligible `f32` batched DFT/IDFT transforms through the native GPU compute interface, and falls back deterministically to the multicore CPU SIMD FFT (`AVX-512`, `AVX2`, `SSE2`, `NEON`, or scalar) whenever no compatible accelerator is present, enabled, or eligible. The `compute` receipt object reports discovered accelerators, eligibility, actual backend/device executed, SIMD ISA, batch counts, transferred and resident bytes, precision, elapsed time, and any fallback reason.
- The result reports `detected_bandwidth_hz`, `crossover_hz`, track order, rate, frame counts, channel count, and `compute` telemetry. Renders also give the root mean square of the added signal (`added_rms`) and the linked gain used to prevent clipping on integer export. `comparison_split_frame` locates the second half of a preview.
- Use WAV for floating-point samples, including double-precision WAV sources. FLAC, AIFF, AIFC, and ALAC-family exports use the product's integer codecs. Use MP4 or MOV with ALAC, or MKV with FLAC, for lossless video output. Lossy audio delivery supports MP3, MP2, AAC, AC-3, Ogg Vorbis, Opus, and compatible M4A/MP4 outputs; a positive `bitrate_kbps` selects the requested rate (zero keeps the format default). MP4 movie output with lossy audio rebuilds the movie from decoded soundtracks and the supported picture track. Keep the source container family for track-specific edit lists, ancillary streams, and original picture clocks when retaining the default lossless audio path. Cross-container export uses the destination's available timing resolution. Legacy sources provided as decoded pictures are encoded as AVC. Inputs must be decodable by the built-in media readers. A complete render needs memory for the decoded tracks, output buffers, and verification.

## Research references

- [Audio bandwidth extension by frequency scaling of sinusoidal partials](https://www.multimedia.edu.pl/publications/Audio-bandwidth-extension-by-frequency-scaling-of-sinusoidal-partials.pdf) discusses reconstruction through scaled partial frequencies. Here both frequency and phase are estimated locally from each decoded channel without encoder side information.
- [HWB-plus: Periodic and Aperiodic Modeling for Speech Bandwidth Extension](https://www.isca-archive.org/interspeech_2026/liu26k_interspeech.pdf) motivates modeling periodic (harmonic/vowel) and aperiodic (noise/consonant) high-band energy on distinct paths and validating extended speech against held-out wideband ground truth.

Band-limited resampling follows the published sampling theorem: the original samples are interpolated with a windowed sinc kernel on a rational clock, so a lowered output rate widens the kernel support to suppress aliasing. The raised-cosine analysis window, the Blackman resampling kernel, Wiener-entropy spectral flatness gating, and the three-point parabolic peak estimator are published signal-processing algorithms implemented in pure Rust.

Objective validation compares band-limited and reconstructed outputs against held-out wideband speech and instrumental recordings using high-band log-spectral distance (HF-LSD), full-band log-spectral distance, and Bark-scale perceptual spectral distortion. Output rates of 44.1, 48, and 96 kHz, frequency expansion above the detected limit, lossless and lossy delivery, and 3-, 5-, or 10-second comparisons from any section are controlled through the operation parameters.
