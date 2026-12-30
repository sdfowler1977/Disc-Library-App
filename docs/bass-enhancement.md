# Bass enhancement

Open **Operations → Bass enhancement**. Choose **Preview** to hear the processed audio before saving. With **Speaker playback** off, preview measures the audio without opening a sound device. The result identifies the actual playback backend. Choose **Render** and a new file path to save. **Replace output** applies to a single submission. Cancel stops processing before publication and leaves an existing destination intact.

For example, start with a small lift and some output headroom.

```sh
disc-library --audio-bass-enhancement song.wav mix.wav --gain-db 3 --cutoff-hz 160 --harmonics 0.15 --original-bass 1 --output-db -1
disc-library --audio-bass-enhancement film.mp4 --action preview --track 0 --hardware false
disc-library --audio-bass-enhancement film.mp4 mix.mp4 --track 0 --workers 4 --resource-mode performance
```

The served tool and settings key are both `audio_bass_enhancement`. The CLI also accepts a single JSON object. Use `source`, `output` and the following field names. In command-line flags, replace underscores with hyphens.

| Field | Default | Effect |
| --- | --- | --- |
| `action` | render | Render requires an output path. Preview takes no output. |
| `gain_db` | 4 | Gain in dB for the original bass. Negative values attenuate. |
| `cutoff_hz` | 160 | Upper edge of the bass range in Hz. Must be positive and below half the sample rate on each selected track. |
| `original_bass` | 1 | Fraction of the amplified original bass to keep, from 0 to 1. |
| `harmonics` | 0.2 | Amount of generated second and third harmonics, from 0 to 1. Only harmonics inside the chosen band are mixed in. |
| `output_db` | 0 | Gain in dB for the complete mix. |
| `protect_peaks` | true | Reduce added bass as needed to avoid sample clipping. If the original with output gain already overloads, reduce the overall level. |
| `track` | all | Optional audio index in source order, beginning at zero. |
| `workers` | 0 | Zero uses available CPU cores. A positive count requests that many workers. |
| `resource_mode` | auto | Follow the current budget, or choose standard, performance or yolo. |
| `bitrate_kbps` | 0 | Codec default. A positive value selects a supported lossy bitrate for render. |
| `overwrite` | false | Allow replacement of an existing regular file. Cannot replace the source. |
| `hardware` | true | Request speaker output during preview. |

Save reusable defaults with `disc-library --settings-set 'audio_bass_enhancement={"gain_db":3,"cutoff_hz":150}'`. Explicit controls override saved settings.

## Signal and files

The original waveform stays on the dry path. Overlapping, windowed transforms separate each channel's low frequencies. A cosine transition occupies the top fifth of the bass band. The processor adds the difference between the desired and original bass, then applies output gain. The harmonic path follows the low-frequency envelope and phase, filters the generated sound at the same cutoff and excludes DC. The time alignment and frame count stay unchanged. A single peak-protection scale across all channels of a track preserves the stereo image. The reported peaks are sample peaks before encoding. They do not predict inter-sample peaks or lossy codec overshoot.

Use WAV for a direct PCM edit that retains the source sample representation and ancillary chunks. Other standalone formats use the application's audio readers and writers. Lossy encoding can change frequencies across the spectrum. Use a lossless destination for spectral comparisons.

Keep movies in the same container family. Finalized MP4 and MOV retain picture, timing, edits, subtitles and unselected tracks. Selected PCM stays PCM and compressed sound defaults to ALAC. A positive bitrate requests AAC. Matroska retains the source picture and uses FLAC for compressed sound. PCM AVI retains the original layout. Incompatible containers, missing tracks and unsupported encodings produce a local operation error.

## Research references

The [Audials One audio effects guide](https://audials.com/how-to/en/add-audio-effects-to-your-music-with-audials/) describes Bass Enhancer as a low-frequency boost, includes preview before saving and warns that excessive boost can distort. The five controls and processing method here are an independent design. The missing-fundamental rationale and distortion tradeoff are discussed in [Perceptual Quality Improvement and Assessment for Virtual Bass Systems](https://aes.org/publications/elibrary-page/?id=18050).

The [Matroska element specification](https://www.matroska.org/technical/elements.html) defines the playback clock, codec delay and discard padding. To keep gaps and packet timing when changing codecs, the renderer preserves each block's timestamps and matches the number of decoded frames in each packet. [RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html#section-9.1) describes how to number the samples when FLAC packet lengths vary.
