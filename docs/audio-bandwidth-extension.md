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

## Signal and file handling

- Analysis combines peak powers from overlapping Hann windows across all channels. A three-bin estimator locates spectral peaks between FFT bins. Opposite-polarity channels cannot cancel each other in this measurement.
- A centered Blackman-windowed sinc filter converts the original samples on a rational clock. Downsampling widens the filter support to suppress aliasing. The frame count is rounded once per track.
- The processor multiplies each measured partial's frequency and center phase by integer orders, attenuates occupied bands and leaves out orders at or beyond Nyquist. Separately, it maps the measured aperiodic spectrum above the edge and weights that path by measured spectral flatness. It combines both additions with a quarter-window hop in a fixed order, preserving the original signal on its own path.
- The result reports `detected_bandwidth_hz`, `crossover_hz`, track order, rate, frame counts and channel count. Renders also give the root mean square of the added signal (`added_rms`) and the linked gain used to prevent clipping on integer export. `comparison_split_frame` locates the second half of a preview.
- Use WAV for floating-point samples, including double-precision WAV sources. FLAC, AIFF, AIFC and ALAC-family exports use the product's integer codecs. Use MP4 or MOV with ALAC, or MKV with FLAC, for lossless video output. A positive `bitrate_kbps` selects the requested rate for MP3, MP2, AAC, AC-3, Ogg, Opus and compatible M4A/MP4 audio output; MP4 movie output rebuilds the movie from decoded soundtracks and the supported picture track. Keep the source container family for track-specific edit lists, ancillary streams and original picture clocks when retaining the default lossless audio path. Cross-container export uses the destination's available timing resolution. Legacy sources provided as decoded pictures are encoded as AVC. Inputs must be decodable by the built-in media readers. A complete render needs memory for the decoded tracks, output buffers and verification.

## Research references

[Audio bandwidth extension by frequency scaling of sinusoidal partials](https://www.multimedia.edu.pl/publications/Audio-bandwidth-extension-by-frequency-scaling-of-sinusoidal-partials.pdf) discusses reconstruction through scaled partial frequencies. Here both frequency and phase are estimated locally from each decoded channel without encoder side information.

Band-limited resampling follows the published sampling theorem: the original samples are interpolated with a windowed sinc kernel on a rational clock, so a lowered output rate widens the kernel support to suppress aliasing. The raised-cosine analysis window, the Blackman resampling kernel and the three-point parabolic peak estimator are published algorithms applied here.

The feature implements deterministic signal processing. Output rates of 44.1, 48 and 96 kHz, frequency expansion above the detected limit, lossless delivery and comparisons of 3, 5 or 10 seconds from a chosen section are available through the rate, reconstruction and excerpt controls. It makes no claim of an identical trained model or perceptual match.
