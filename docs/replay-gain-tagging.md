# ReplayGain

In **Operations → ReplayGain**, select a single recording or enter the tracks of one album in playback order. **Analyze** measures without writing. **Write tags** adds track gain, album gain and both peaks to each file. Choose one output file, a destination folder for copies, or **Edit source files** for explicit in-place edits. **Replace existing copies** permits overwrites. **Read tags** shows the saved values. **Remove tags** clears the four gain fields. The same destination rules apply to both edits.

**Playback** sends decoded samples to the audio monitor without changing the files. Track mode evens out individual songs. Album mode keeps the level differences between songs. If only one gain exists, the player uses that gain. Off and untagged playback bypass gain and preamp. Clipping prevention compares the selected peak with the actual sample maximum and reduces the multiplier when necessary. Turn off **Audio device** for silent monitoring. The result identifies the sink, gain applied, output peak and frames sent. An unavailable device falls back to the monitor.

## Commands

The CLI accepts the same JSON object as the served `replay_gain_tagging` tool. For example, run these commands from a folder containing the named recordings.

```sh
disc-library --replay-gain-tagging '{"action":"analyze","sources":["Opening.flac","Finale.wav"]}'
disc-library --replay-gain-tagging '{"action":"write","sources":["Opening.flac","Finale.wav"],"output_directory":"leveled","peak_mode":"true_peak","workers":4}'
disc-library --replay-gain-tagging '{"action":"read","source":"leveled/Opening.flac"}'
disc-library --replay-gain-tagging '{"action":"playback","source":"leveled/Opening.flac","playback_mode":"album","preamp_db":5,"prevent_clipping":true}'
disc-library --replay-gain-tagging '{"action":"remove","source":"leveled/Opening.flac","output":"Opening-clean.flac"}'
disc-library --settings-set 'replay_gain_tagging={"resource_mode":"standard","workers":0,"target_lufs":-18,"hardware":false}'
```

A missing action means analyze. Supply either `source` or an ordered `sources` array. Each element represents one audio file. For writes and removals use exactly one of `output`, `output_directory` and `in_place: true`. A directory keeps each input basename. Collisions and aliases fail before publication. Copies default to `overwrite: false`. The operation stages the complete album beside its destinations, verifies the encoded fields, then publishes. Cancellation or a later publication error rolls back earlier members. Existing targets need a filesystem that supports sibling hard links.

| Preference | Default | Choices or units |
| --- | --- | --- |
| `target_lufs` | −18 | Reference loudness in LUFS |
| `peak_mode` | sample | sample or true_peak |
| `undocumented_channels` | equal | equal or require_layout |
| `playback_mode` | track | track, album or off |
| `preamp_db` | 0 | Additional playback gain in dB |
| `prevent_clipping` | true | Limit the gain to available headroom |
| `hardware` | true | Use the system audio device when available |
| `workers` | 0 | Automatic CPU count or an explicit positive integer |
| `resource_mode` | auto | Follow shared policy, standard, performance or yolo |

Only these preferences can be saved. Explicit request values take precedence. Each track reports the original sample rate, channels and frame count. `analysis` contains unrounded measurements and `tags` shows the values read from the file or the edited bytes. Gains are in dB and peaks are linear amplitudes relative to full scale. A track whose header names no usable speaker layout also reports `channel_weighting`, which states the mode, the channel count, the weight each unnamed channel received, how many channels were dropped and the reference behind those weights.

## Measurement and compatibility

The meter applies K-weighting and speaker weights, then measures overlapping 400 ms blocks every 100 ms. It integrates linear power above the absolute and relative gates. Each track has an independent meter. The album uses its own gates and continuous timeline, including windows that cross track boundaries. It carries filter state between compatible tracks. A change in sample rate or speaker layout starts new filters while keeping the partial window. A clip shorter than one block uses its actual duration. Silence below the gate has no integrated loudness and receives zero gain. Every channel contributes to peak detection, including LFE. True peak uses the in-house eight-phase interpolation filter.

A channel mask a file declares always decides the weights. When a header names nothing usable — a 16-byte non-extensible `fmt` chunk past the published 1–8 order, for example — no surround is documented and no LFE is named, so the [ReplayGain 2.0 specification](https://wiki.hydrogenaudio.org/index.php?title=ReplayGain_2.0_specification) and ITU-R BS.1770-4 Annex 1 leave every channel at weight 1.0 and none of them is dropped or excluded. Nine such channels therefore read 10 log10(9) ≈ 9.54 LU above the same tone carried by one channel, because the standard sums channel powers rather than averaging them. Set `undocumented_channels` to `require_layout` to keep the older behaviour that refuses such a track until the file declares a layout; a declared layout is unaffected either way.

The editor writes `REPLAYGAIN_TRACK_GAIN`, `REPLAYGAIN_TRACK_PEAK`, `REPLAYGAIN_ALBUM_GAIN` and `REPLAYGAIN_ALBUM_PEAK`. It recognizes field names case-insensitively. FLAC and single-stream Ogg Vorbis, Ogg Opus and Ogg FLAC store these fields in Vorbis-compatible comments; Ogg FLAC carries them in a FLAC metadata block. Ogg page checksums and sequence numbers are updated while compressed audio packets stay encoded. MP3, MP2 and ADTS AAC use ID3 user text frames, as do ID3 chunks in RIFF WAVE and AIFF or AIFF-C. Ordinary ID3v2.3 and ID3v2.4 tags are supported. Audio-only, non-fragmented MP4 and M4A use freeform items, with the sample offsets adjusted when the metadata changes size. Files must be readable by the built-in decoders. Ambiguous layouts, protected or extended ID3 framing and unsupported containers produce scoped errors.

On MPEG audio with a trailing [APEv2 tag](https://wiki.hydrogenaudio.org/index.php?title=APEv2_specification), the editor also reads its ReplayGain fields. Writes consolidate them into ID3 and preserve unrelated APEv2 items and ID3v1 trailers.

## Research references

- The [revised ReplayGain specification](https://wiki.hydrogenaudio.org/index.php?title=ReplayGain_2.0_specification) defines the four metadata fields, the −18 LUFS reference, album behavior and playback gain. The [original specification](https://wiki.hydrogenaudio.org/index.php?title=ReplayGain_1.0_specification) explains the historical 89 dB reference. A +5 dB playback preamp offers that difference without changing interoperable tags.
- [ITU-R BS.1770](https://www.itu.int/rec/R-REC-BS.1770/en) describes program loudness and true peak. [RFC 9639 section 8.6](https://www.rfc-editor.org/rfc/rfc9639.html#section-8.6), [Vorbis comments](https://www.xiph.org/vorbis/doc/v-comment.html) and [ID3 user text frames](https://id3.org/id3v2.4.0-frames) describe container storage.
