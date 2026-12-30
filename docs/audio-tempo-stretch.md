# Audio tempo

In **Operations → Audio tempo**, choose the source file and a separate destination. Set **Tempo** to a playback multiplier. At `1.25`, a minute becomes 48 seconds. At `0.8`, it becomes 75 seconds. Leave pitch and transient preservation enabled to keep voices and harmonic instruments at their original pitch while protecting sharp attacks.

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
| `preserve_pitch` | true | Time-scale audio without shifting pitch. Switch off to let pitch follow speed via windowed-sinc resampling. |
| `preserve_transients` | true | Locate sharp attacks on the percussive layer and place each protected attack once on the scaled clock. |
| `match_video` | true | Retime video as well. When off, picture timing stays fixed and the soundtracks may end before or after the picture. |
| `window_ms`, `search_ms` | 40, 15 | Analysis window length and WSOLA alignment search radius. Longer windows improve low-frequency and close-interval resolution. A zero radius disables waveform search. |
| `transient_ms`, `transient_threshold` | 6, 4 | Protected attack length and onset energy ratio. Increase the ratio to protect fewer events. |
| `harmonic_filter_ms`, `percussive_filter_hz` | 200, 1000 | Time-axis and frequency-axis median filter spans for harmonic-percussive separation (HPSS). Setting either value to zero bypasses HPSS and runs pure channel-linked WSOLA. |
| `sinc_lobes` | 16 | Filter support when pitch follows speed. More lobes sharpen the cutoff and take longer. |
| `bitrate_kbps` | 0 | Automatic by format. For MP4 or M4A, zero selects ALAC and a positive value requests AAC. |
| `workers` | 0 | Automatic CPU count. A positive value requests a specific worker count. |
| `resource_mode` | auto | Inherit the current mode or select `standard`, `performance` or `yolo`. |
| `overwrite` | false | Allow replacing an existing file on this run only. Publication follows encoding, verification and a final cancellation check. |

Settings use the `audio_tempo_stretch.` prefix. Request fields override saved settings. File paths and overwrite permission belong to the request.

Use WAV for a single floating-point track. Use MOV for floating-point soundtracks with picture, MP4 for compressed soundtracks with picture, or MKV for supported pictures with FLAC soundtracks. An audio-only extension extracts the sound. Choose a multitrack container for multiple soundtracks. The operation reports track order, sample rates, channel counts, frame counts, protected attacks and worker participation.

The pitch-preserving path separates sustained harmonic content from broadband percussive content using channel-linked STFT median filtering with an exact residual partition (`harmonic + percussive = input`). The harmonic layer is time-scaled with a channel-coherent identity phase-locked phase vocoder so polyphonic chords and multi-instrument mixes retain stable partial amplitudes and inter-channel phase relationships without grain-rate warble. The percussive layer is time-scaled with channel-linked WSOLA while strong attacks are separated from the percussive bed and restored once at their scaled sample times without pre-echo smearing. Setting either `harmonic_filter_ms` or `percussive_filter_hz` to zero runs pure channel-linked WSOLA for workflows that prefer time-domain alignment only.

## Research references

- [A Review of Time-Scale Modification of Music Signals](https://www.mdpi.com/2076-3417/6/2/57) (Driedger & Müller, *Applied Sciences* 6(2):57, 2016) surveys WSOLA, phase vocoders with identity phase locking, and harmonic-percussive hybrid TSM for polyphonic and percussive music.
- [Improving Time-Scale Modification of Music Signals Using Harmonic-Percussive Separation](https://ieeexplore.ieee.org/document/6685826) (Driedger, Müller & Ewert, *IEEE Signal Processing Letters* 21(1):105–109, 2014) describes median-filter HPSS fusion with phase-locked phase vocoder harmonic stretching and WSOLA percussive stretching.
- [Improved Phase Vocoder Time-Scale Modification of Audio](https://ieeexplore.ieee.org/document/759041) (Laroche & Dolson, *IEEE Transactions on Speech and Audio Processing* 7(3):323–332, 1999) introduces spectral peak tracking and rigid identity phase locking.
- [Harmonic/Percussive Separation using Median Filtering](https://arrow.tudublin.ie/argcon/67/) (Fitzgerald, *DAFx-10*, 2010) presents 2D median filtering on magnitude spectrograms for harmonic-percussive separation.
- [An Overlap-Add Technique Based on Waveform Similarity (WSOLA) for High Quality Time-Scale Modification of Speech](https://ieeexplore.ieee.org/document/319366) (Verhelst & Roelands, *ICASSP*, 1993) introduces waveform-similarity overlap-add alignment.
