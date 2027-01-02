# SOL audio import

Open **Operations → SOL audio import**, select a SOL (`.sol`, `.aud`, or `.sfx`) audio file and choose **Analyze file** to review its header and sequential records, or **Import track** to save a decoded `.wav`, `.flac` or `.m4a` copy. The analysis reads the source without modifying it and returns a report. Import decodes the selected record and publishes the copy through a hidden staging file. The source stays in place, and an existing destination is never replaced unless the run asks for the replacement.

The import detects standalone SOL files and sequential `.aud`/`.sfx` SOL resource collections by their binary `SOL\0` record headers, alongside the repository's other audio formats, and converts the decoded samples into every output format the conversion pipeline already supports. A truncated, unaligned, empty, or malformed file stops with a scoped error and writes nothing.

## Command line and served requests

To examine a header or list every sequential record in a `.aud`/`.sfx` resource collection, run

```sh
disc-library --sol_audio_import '{"source":"track.sol"}'
disc-library --sol_audio_import '{"source":"RESOURCE.AUD","action":"analyze"}'
```

To import a decoded copy (or a specific zero-based record from a sequential collection), run

```sh
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.wav"}'
disc-library --sol_audio_import '{"source":"RESOURCE.AUD","action":"import","record_index":3,"output":"track_3.wav"}'
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.m4a","bitrate_kbps":192}'
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.wav","low_pass_filter":true}'
```

The served tool `sol_audio_import` accepts the same object directly or under `input`. The action `analyze` is optional. Use `--settings-set 'sol_audio_import={"pcm_endianness":"big_endian"}'` for a standing preference. Explicit request values override saved values. The source, the output path, `record_index`, and the overwrite consent stay out of saved defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Standalone `.sol` file or sequential `.aud`/`.sfx` SOL resource collection. Both header versions and every documented coding are detected |
| `action` | `analyze` | `analyze` reports the selected header and all sequential records, `import` decodes and publishes the output |
| `record_index` | `0` | Zero-based sequential record index to inspect or import from standalone or multi-record `.aud`/`.sfx` collections |
| `output` | Empty | Destination for `import`, ending in `.wav`, `.flac` or `.m4a` |
| `pcm_endianness` | `little_endian` | Byte order for the 16-bit PCM reading. Also accepts `little`, `le`, `big` and `be` |
| `workers` | `0` | Zero selects all available CPU cores. A positive count requests that exact number of workers without artificial capping |
| `bitrate_kbps` | `0` | M4A bitrate in kbps. Required (must be positive) for `.m4a` output; unused for lossless `.wav` and `.flac` |
| `overwrite` | `false` | Allow atomic replacement of an existing output |
| `low_pass_filter` | `false` | Apply the format reference's low-pass filter to the decoded samples |

## Reading the result

The analysis reports `record_count`, the selected `record_index`, a `records` array summarizing every sequential record in the file, and top-level fields for the selected record: the header version (`classic` or `modern`), the raw version byte, the flag bits, the sample rate, the channel count, the detected coding, the payload offset and size, the frame count and the duration. Import reports the same facts plus the published file, its format, the sample count, the measured `workers_used` count and the byte count.

Two header layouts are documented by the audio container reference. The classic 13-byte `AUDHeader` carries a shift byte `bShift` (`bShift >= 11`, so payload starts at byte `bShift + 2 >= 13`) and a little-endian 32-bit payload size `dwDataSize`, with record end at `offset + dwDataSize + bShift + 2`. The modern 11-byte header carries a 16-bit payload size at offset 9, with audio data starting at `offset + 11` and record end at `offset + 11 + size`.

Because `bShift + 2 >= 13 > 11` and the 32-bit classic size is at least the 16-bit modern size, `classic_end >= modern_end + 2`, so at most one layout can match exact end of file. In sequential `.aud`/`.sfx` resource collections, each subsequent record begins immediately at the previous record's declared end with its own `SOL\0` header, and the final record ends at exact end of file. Every sequential record in the file is validated; files that are shorter than a declared payload, carry unexplained trailing bytes, or contain a malformed record are refused with a scoped error and are never decoded.

The flag bits carry `0x01` DPCM compression, `0x04` 16-bit audio, `0x08` signed audio, and `0x10` stereo audio (per the audio container reference). Uncompressed PCM honors both bit depth (`0x04`) and signedness (`0x08`): unsigned 8-bit (`pcm_u8`), signed 8-bit (`pcm_s8`), unsigned 16-bit (`pcm_u16_le` or `pcm_u16_be`), and signed 16-bit (`pcm_s16_le` or `pcm_s16_be`). Compressed DPCM selects 16-bit ADPCM (`dpcm16`) when `0x04` is set, old-variant 8-bit DPCM (`dpcm8_old`) when the version byte is `0x8D`, and new-variant 8-bit DPCM (`dpcm8_new`) for other version bytes (such as `0x0D`).

No public reference defines a big-endian indicator for 16-bit SOL PCM, so the byte order is a choice. The little-endian reading is the documented default ("Multi-byte numbers are stored in little-endian format"). Both readings decode the same payload; the choice changes the reported coding and the samples.

PCM payloads must carry an exact whole number of samples and channel frames (`data_size % sample_bytes == 0` and `data_size % (sample_bytes * channels) == 0`). An incomplete trailing PCM sample or incomplete stereo PCM frame is rejected with a scoped error rather than dropped. Importing a record that decodes to zero frames is also refused with a scoped error and never publishes an empty output file.

Sample fidelity is exact. Unsigned 8-bit samples convert into the signed 16-bit domain as `(sample - 128) × 256` (`0..=255` -> `-32768..=32512`). Signed 8-bit samples convert as `(sample as i8) × 256` (`-128..=127` -> `-32768..=32512`). Unsigned 16-bit samples convert via `(sample ^ 0x8000) as i16` (`0..=65535` -> `-32768..=32767`). Signed 16-bit samples pass through directly (`-32768..=32767`). The 8-bit DPCM states start at `0x80` (128), clip to the documented unsigned 8-bit domain (`0..=255`), and convert via `(sample - 128) × 256`. 16-bit SOL ADPCM states start at `0`, use the 128-entry `SOLTable7bit` with `0x80` sign bit and `0x7F` index mask, and clip to the signed 16-bit domain (`-32768..=32767`). Stereo 8-bit DPCM carries the left channel in the higher nibble and the right in the lower one. Stereo 16-bit ADPCM carries the left channel in the first byte of each pair and the right in the second, each with its own state; an odd trailing byte in stereo 16-bit ADPCM drops that incomplete frame, as the frame count implies.

The audio container reference documents a low-pass filter for compressed 8-bit SOL ADPCM that averages every sample with the one two positions later, `FilteredSound[i] = (Sound[i] + Sound[i+2]) / 2` (leaving the last two samples undefined, which pass through unchanged here), and notes that compressed 16-bit files do not appear to need it. The optional `low_pass_filter` setting is off by default; when explicitly enabled by the user, it applies this averaging step to the decoded track of the import.

Decoded PCM payloads spread across worker threads in frame-aligned chunks across both direct imports and connected conversion, track-splitting, and sound-analysis paths. Only as many worker threads as there are frame tasks (`min(total_frames, workers)`) are started, so small payloads do not spawn idle worker threads, while the caller's requested `workers` setting is honored without artificial capping. DPCM payloads are a stateful recurrence and decode on the calling thread with cancellation checks.

M4A output validates explicit `bitrate_kbps` values against ISO/IEC 14496-3 AAC-LC channel bitrate bounds and requires the caller (or saved `sol_audio_import` defaults) to choose a positive bitrate rather than inventing a fallback value. Memory reservations account for co-resident raw record payload, parallel PCM chunk, decoded `i16`, widened `i32`, and encoder buffers (`file_convert::write_wav_input` 4096-frame WAV chunks, RFC 9639 4096-frame FLAC blocks, and `.m4a` resampling to 32/44.1/48 kHz plus ISO/IEC 14496-3 1024-sample / 6144-bit-per-channel AAC-LC frame bounds).

## Research references

- Audio container write-up — <https://wiki.multimedia.cx/index.php/Sierra_Audio>
- DPCM coding write-up — <https://wiki.multimedia.cx/index.php/Sierra_DPCM>
- AUD/SFX resource layout write-up — <https://www.wiki.sierrahelp.com/index.php/AUD>
- Sequential SOL collection notes — <https://old-file-viewer.bobpritchett.com/docs/sierra-audio-format/>

Every header constant, flag bit, sequential record rule, and delta table in the import traces to those published references, and the unit tests verify the delta tables against the reference formulation.
