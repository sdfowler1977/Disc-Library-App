# Lip-sync correction

Open **Operations → Lip-sync correction**. Pick a movie with a visible speaker.
Start with **Analyze** to see the audio lag, drift and confidence without writing
a file. Positive lag means the sound arrives late. For example, a measured
+120 ms with a desired lag of 0 advances the sound by 120 ms. At +1,000 ppm
the sound falls another millisecond behind every second.

Use **Shift** for a constant offset or **Drift** to follow a gradual change
in timing. Choose a separate output path. **Manual** uses the supplied lag
and drift when a person has checked the timing, including when automatic
measurement has too little evidence. A desired lag can retain a natural lead
or delay. Reopen the result in **Analyze** to check residual lag.

## Commands

```sh
disc-library --lip-sync-correction --source interview.mov --mode analyze
disc-library --lip-sync-correction --source interview.mov --output aligned.mov --mode drift --workers 4
disc-library --lip-sync-correction --source interview.mov --output delayed.mov --mode constant --offset-mode manual --offset-ms -80
```

The same command accepts one JSON object. For served RPC use the
`lip_sync_correction` tool with that object as arguments. These fields also
appear on the three pages of the operation panel. Named flags replace
underscores with hyphens.

| Field | Default | Meaning |
| --- | --- | --- |
| `source`, `output` | unset | Local movie and destination. Analyze ignores output. |
| `mode` | `drift` | `analyze`, `constant` (Shift) or `drift`. |
| `offset_mode` | `auto` | `auto` measures lag. `manual` applies explicit values. |
| `offset_ms`, `drift_ppm` | 0, 0 | Manual lag at movie time zero and slope. Shift ignores slope. |
| `target_ms` | 0 | Desired residual lag. |
| `sensitivity` | 0.7 | Range 0–1. Increase to keep subtler mouth changes and quieter speech. |
| `max_offset_ms`, `step_ms` | 1000, 5 | Search radius on either side of zero and lag spacing. |
| `window_ms` | 3000 | Duration of overlapping local observations for drift. |
| `min_confidence` | 0.25 | Minimum alignment score from 0 to 1. This is a correlation heuristic. |
| `audio_track` | 0 | Audio stream index in file order, counting from zero. |
| `mouth_mode` | `auto` | Track a candidate automatically or use a fixed `region`. |
| `mouth_x`, `mouth_y` | 0.3, 0.5 | Left and top of the region as fractions of the decoded frame. |
| `mouth_width`, `mouth_height` | 0.4, 0.35 | Fractional extent. Include the lips and surrounding skin. |
| `analysis_width` | 160 | Analysis grid width in pixels, 0 for full resolution. Output resolution is unchanged. |
| `speech_low_hz`, `speech_high_hz` | 100, 3800 | Filter band for speech activity. The upper edge cannot exceed the available bandwidth. |
| `grain_ms`, `search_ms` | 40, 8 | Overlap-add grain duration and waveform matching radius for drift. |
| `workers` | 0 | Automatic CPU scheduling, or an explicit positive worker count. |
| `overwrite` | false | Allow replacement for this run only, after the new movie has been written and checked. |

## Measurement and playback

The detector compares a horizontal opening with the surrounding skin and
tracks it across decoded pictures. It measures both aperture and relative
motion. The speech envelope combines filtered energy across channels so
opposite polarities do not cancel. A parallel lag search compares these
signals on the movie presentation clock. Confidence reflects peak strength
and competing matches. A drift fit needs at least three usable local windows.
The fit is refined against the entire clip and falls back to a single shift
when the line gives no meaningful improvement.

Use a fixed region for small, off-centre or multiple faces. Cuts, occlusion,
non-speech sounds, repetitive gestures and off-camera speakers can make
correlation unreliable. Automatic measurement needs at least six displayed
pictures with changing evidence. A short clip may support only a shift.
The model covers continuous linear drift. Separate segments with abrupt
changes before correcting them.

Shift copies samples at the original rate. Drift aligns overlapping grains
across all channels with a shared waveform match and complementary fades.
The track keeps its presentation length. A correction trims sound shifted
outside that interval and fills uncovered edges with silence. No picture
is re-encoded. Use finalized MP4 or MOV with a supported video decoder,
one clear description per track and simple playback edits, or a single
RIFF AVI segment with PCM. PCM retains its sample format. Corrected AAC-LC,
AC-3 or ALAC audio is stored as 24-bit ALAC, so check playback support.
Other tracks, picture timing, geometry, captions and chapter markers remain
in the movie. A failed or cancelled render discards its staged file.

## Research references

- [The natural statistics of audiovisual speech](https://pubmed.ncbi.nlm.nih.gov/19609344/) and [Modulation transfer functions for audiovisual speech](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010273) motivate comparing mouth aperture and motion to a band-limited speech envelope.
- [The range of audiovisual asynchronies in speech](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003743) explains why the desired residual lag is adjustable.
- [Waveform similarity based overlap-add for time-scale modification of speech](https://www.isca-archive.org/eurospeech_1993/roelands93_eurospeech.html) and [A review of time-scale modification of music signals](https://www.mdpi.com/2076-3417/6/2/57) describe waveform alignment and overlap-add for pitch-preserving duration changes.
