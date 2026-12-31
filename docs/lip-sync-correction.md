# Lip-sync correction

Open **Operations → Lip-sync correction**. Pick a movie with a visible speaker.
Start with **Analyze** to see the audio lag, drift and confidence without writing
a file. Positive lag means the sound arrives late. For example, a measured
+120 ms with a desired lag of 0 advances the sound by 120 ms. At +1,000 ppm
the sound falls another millisecond behind every second.

Use **Shift** for a constant offset, **Drift** to follow a gradual change in
timing, or **Timing segments** (`segments`) to handle abrupt timing jumps
across separate intervals of the same movie. Choose a separate output path.
**Manual** uses the supplied lag and drift when a person has checked the timing,
including when automatic measurement has too little evidence. A desired lag can
retain a natural lead or delay. Reopen the result in **Analyze** to check
residual lag.

## Commands

```sh
disc-library --lip-sync-correction --source interview.mov --mode analyze
disc-library --lip-sync-correction --source interview.mov --output aligned.mov --mode drift --workers 4
disc-library --lip-sync-correction --source interview.mkv --output aligned.mkv --audio-codec flac --audio-bit-depth 24
disc-library --lip-sync-correction --source interview.mov --output aligned.mov --audio-codec alac --audio-bit-depth 32
disc-library --lip-sync-correction --source interview.mov --output jump-fixed.mov --segments '[{"start_ms":0,"end_ms":5000},{"start_ms":5000,"end_ms":10000}]'
disc-library --lip-sync-correction --source interview.mov --output delayed.mov --mode constant --offset-mode manual --offset-ms -80
```

The same command accepts one JSON object. For served RPC use the
`lip_sync_correction` tool with that object as arguments. These fields also
appear across the pages of the operation panel. Named flags replace
underscores with hyphens.

| Field | Default | Meaning |
| --- | --- | --- |
| `source`, `output` | unset | Local movie and destination. Analyze ignores output. |
| `mode` | `drift` | `analyze`, `constant` (Shift) or `drift`. |
| `offset_mode` | `auto` | `auto` measures lag. `manual` applies explicit values. |
| `offset_ms`, `drift_ppm` | 0, 0 | Manual lag at movie time zero and slope. Shift ignores slope. |
| `target_ms` | 0 | Desired residual lag. |
| `segments` | `[]` | Ordered non-overlapping intervals `[{start_ms, end_ms, offset_ms?, drift_ppm?}]` for abrupt timing jumps. Omitting `offset_ms` measures that segment automatically. |
| `audio_track` | 0 | Audio stream index in file order, counting from zero. |
| `audio_codec` | `auto` | Output audio codec: `auto` preserves lossless source codec/precision (or writes ALAC in MP4/MOV, FLAC in MKV, Opus/Vorbis in WebM), or choose `pcm`, `alac`, `flac`, `aac`, `ac3`, `opus`, `vorbis`. |
| `audio_bit_depth` | `auto` | Output sample depth for PCM/ALAC/FLAC: `auto` (preserve source precision), `16`, `24`, `32`, `32f`, `64f`. |
| `audio_bitrate_kbps` | 0 | Target bitrate in kbps for lossy output codecs (`aac`, `ac3`, `opus`, `vorbis`); `0` selects the codec default. |
| `sensitivity` | 0.7 | Range 0–1. Increase to keep subtler mouth changes and quieter speech. |
| `max_offset_ms`, `step_ms` | 1000, 5 | Search radius on either side of zero and lag spacing. |
| `window_ms` | 3000 | Duration of overlapping local observations for drift. |
| `min_confidence` | 0.25 | Minimum alignment score from 0 to 1. This is a correlation heuristic. |
| `mouth_mode` | `auto` | Track a candidate automatically or use a fixed `region`. |
| `mouth_x`, `mouth_y` | 0.3, 0.5 | Left and top of the region as fractions of the decoded frame. |
| `mouth_width`, `mouth_height` | 0.4, 0.35 | Fractional extent. Include the lips and surrounding skin. |
| `analysis_width` | 160 | Analysis grid width in pixels, 0 for full resolution. Output resolution is unchanged. |
| `speech_low_hz`, `speech_high_hz` | 100, 3800 | Filter band for speech activity. The upper edge cannot exceed the available bandwidth. |
| `grain_ms`, `search_ms` | 40, 8 | Overlap-add grain duration and waveform matching radius for drift. |
| `fade_ms` | 4 | Raised-cosine crossfade applied at internal segment boundaries, in milliseconds. `0` hard-cuts the seam; the fade never exceeds `search_ms` or the non-overlapping segment length (`fade_in + fade_out <= segment_frames`). |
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
When a movie has abrupt timing changes (for example across an edit or dropout),
supply ordered intervals in `segments`; each segment is measured or manually
applied independently and crossfaded cleanly at internal boundaries over
`fade_ms` milliseconds.

Shift copies samples at the original rate in `f64` precision. Drift aligns
overlapping grains across all channels with a shared waveform match and
complementary fades. The track keeps its presentation length. A correction trims
sound shifted outside that interval and fills uncovered edges with silence. No
picture is re-encoded.

Supported containers and audio tracks:

- **MP4, MOV, M4V**: PCM (`sowt`, `twos`, `in24`, `in32`, `fl32`, `fl64`),
  16/24/32-bit ALAC, 16/24-bit FLAC, AAC-LC, AC-3, and MPEG audio (MP2/MP3)
  input; output in `pcm`, `alac` (16/24/32-bit), `flac` (16/24-bit), `aac`, or
  `ac3` without downcasting lossless tracks through `f32`.
- **MKV, WebM**: PCM (LE/BE 8/16/24/32-bit int and 32/64-bit float), FLAC,
  ALAC, AAC-LC, AC-3, Opus, Vorbis, and MPEG audio input; output in `pcm`,
  `flac`, `alac`, `aac`, `ac3`, `opus`, or `vorbis` (`opus`/`vorbis` for WebM).
- **AVI (single-segment and OpenDML multi-segment `RIFF AVIX`)**: integer and
  floating-point PCM (8/16/24/32-bit int, 32/64-bit float) patched in place
  across all segments while preserving video, other tracks, and indexes.

Other tracks, picture timing, geometry, captions, attachments, and chapter
markers remain in the movie. A failed or cancelled render discards its staged
file.

## Numeric bounds and specification references

Operational parameters (`workers`, `offset_ms`, `target_ms`, `max_offset_ms`,
`window_ms`, `fade_ms`, `search_ms`, `grain_ms`, `analysis_width`,
`audio_bitrate_kbps`) carry no artificial software ceilings. Every remaining
numeric bound in the feature is required by mathematics, signal geometry, or an
exact container/codec specification:

- **Nyquist frequency (`sample_rate / 2`)**: Upper bound on the speech filter
  band (`speech_low_hz < fs / 2`, `speech_high_hz` capped at `fs / 2`) per the
  Nyquist-Shannon sampling theorem (Shannon 1949).
- **Pearson correlation `[-1, 1]` and confidence `[0, 1]`**: Exact range from
  the Cauchy-Schwarz inequality and normalized convex scoring, guarded against
  IEEE 754 endpoint rounding.
- **Forward audio clock (`drift_ppm > -1,000,000`)**: Required so the playback
  slope `1 + drift_ppm * 1e-6` stays strictly positive.
- **Minimum evidence (`6` pictures, `50%` overlap, `3` drift windows)**: Six
  pictures provide at least 5 inter-frame motion pairs (`df = n - 2 >= 3`) for
  correlation; linear drift regression (`offset + slope * t`) has 2 parameters
  and requires at least 3 windows (`df = n - 2 >= 1`).
- **Discrete audio resolution (`1000 / sample_rate` ms) and WSOLA coarse step
  (`sample_rate / 8000`, min `1`)**: Lag search cannot resolve finer than one
  audio sample; coarse waveform pre-search decimates toward the ITU-T G.711
  8 kHz narrowband speech reference before single-sample refinement.
- **Mouth region and 8-bit ITU-R BT.601 luma (`[0, 1]`, `[0, 255]`, scene-cut
  reset `50 / 255`, exposure floor `1 / 255`, minimum grid `4×4` / ROI `2×2`)**:
  Normalized picture coordinates, 8-bit BT.601 luma full scale (`u8::MAX = 255`),
  non-zero denominator guard on black frames, and integral-image contrast kernel
  minimum dimensions.
- **Segment crossfade geometry (`fade_in + fade_out <= segment_frames`)**:
  Prevents raised-cosine boundary ramps from overlapping inside a segment
  (`segment_frames / 2` per side when both ends fade, `segment_frames` when one
  end fades), bounded by the runtime `search_ms` setting.
- **Integer PCM, ALAC, and FLAC sample ranges (`[-2^(N-1), 2^(N-1) - 1]`, 8-bit
  unsigned `[0, 255]`)**: Exact signed two's-complement and offset-binary ranges
  per Apple ALAC specification (16/24/32-bit), RFC 9639 FLAC (8/16/24-bit;
  `STREAMINFO` 1..=8 channels, 1..=655,350 Hz, 24-bit `0xFF_FFFF` frame size
  fields, `total_samples` padding trim), QuickTime File Format (`sowt`/`twos`/
  `in24`/`in32`), Matroska RFC 9559 (`A_PCM/INT/*`, non-negative unsigned block
  timestamps, 1 ms default `TimestampScale` fallback), and Microsoft RIFF WAVE
  / RFC 2361 (`WAVE_FORMAT_PCM = 0x0001`, `WAVE_FORMAT_IEEE_FLOAT = 0x0003`).
- **ISO/IEC 14496-12 / 14496-1 / 14496-3 / ATSC A/52 / VP9 container limits**:
  `AudioSampleEntry.samplerate` 16.16 fixed-point integer ceiling `65535`
  (ISO/IEC 14496-12 Section 12.2.3), `DecoderConfigDescriptor.avgBitrate`
  `u32` bits/s range (ISO/IEC 14496-1), AAC-LC channel layouts
  `{1, 2, 3, 4, 5, 6, 8}` (ISO/IEC 14496-3 Table 1.19), AC-3 rates
  `{32, 44.1, 48}` kHz and `1..=6` channels (ATSC A/52 Section 5.4.1), and VP9
  8/10/12-bit plane scaling to `u8::MAX = 255` for 8-bit RGB24 analysis frames.

## Research references

- [The natural statistics of audiovisual speech](https://pubmed.ncbi.nlm.nih.gov/19609344/) and [Modulation transfer functions for audiovisual speech](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1010273) motivate comparing mouth aperture and motion to a band-limited speech envelope.
- [The range of audiovisual asynchronies in speech](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003743) explains why the desired residual lag is adjustable.
- [Waveform similarity based overlap-add for time-scale modification of speech](https://www.isca-archive.org/eurospeech_1993/roelands93_eurospeech.html) and [A review of time-scale modification of music signals](https://www.mdpi.com/2076-3417/6/2/57) describe waveform alignment and overlap-add for pitch-preserving duration changes.
