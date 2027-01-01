# SOL audio import

Open **Operations → SOL audio import**, select a SOL (.sol) audio file and choose **Analyze file** to review its header, or **Import track** to save a decoded .wav, .flac or .m4a copy. The analysis reads the source without modifying it and returns a report. Import decodes the payload and publishes the copy through a hidden staging file. The source stays in place, and an existing destination is never replaced unless the run asks for the replacement.

The import detects SOL content by its header, alongside the repository's other audio formats, and converts the decoded samples into every output format the conversion pipeline already supports. A truncated or malformed file stops with a scoped error and writes nothing.

## Command line and served requests

To examine a header, run

```sh
disc-library --sol_audio_import '{"source":"track.sol"}'
```

To import a decoded copy, run

```sh
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.wav"}'
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.m4a","bitrate_kbps":192}'
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.wav","low_pass_filter":true}'
```

The served tool `sol_audio_import` accepts the same object directly or under `input`. The action `analyze` is optional. Use `--settings-set 'sol_audio_import={"pcm_endianness":"big_endian"}'` for a standing preference. Explicit request values override saved values. The source, the output path and the overwrite consent stay out of saved defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | SOL audio file. Both header versions and every documented coding are detected |
| `action` | `analyze` | `analyze` reports the header, `import` decodes and publishes the output |
| `output` | Empty | Destination for `import`, ending in `.wav`, `.flac` or `.m4a` |
| `pcm_endianness` | `little_endian` | Byte order for the 16-bit PCM reading. Also accepts `little`, `le`, `big` and `be` |
| `workers` | 0 | Zero selects all available CPU cores. A positive count requests that exact number of workers |
| `bitrate_kbps` | 0 | M4A bitrate in kbps. Required (must be positive) for `.m4a` output; unused for lossless `.wav` and `.flac` |
| `overwrite` | false | Allow atomic replacement of an existing output |
| `low_pass_filter` | false | Apply the format reference's low-pass filter to the decoded samples |

## Reading the result

The analysis reports the header version (`classic` or `modern`), the raw version byte, the flag bits, the sample rate, the channel count, the detected coding, the payload offset and size, the frame count and the duration. Import reports the same facts plus the published file, its format, the sample count, the measured `workers_used` count and the byte count.

Two header layouts are documented by the Sierra Audio reference. The classic 13-byte `AUDHeader` carries a shift byte `bShift` and a little-endian 32-bit payload size `dwDataSize`, with the audio data starting at `bShift + 2` (at least 13) and an exact file length of `dwDataSize + bShift + 2`. The modern 11-byte header carries a 16-bit payload size at offset 9, with the audio data starting at offset 11 and an exact file length of `11 + size`.

Because `bShift + 2 >= 13 > 11` and the 32-bit classic size is at least the 16-bit modern size, `classic_end >= modern_end + 2`, so at most one layout can match a given file length. Files that are shorter than the declared payload or carry unexplained trailing bytes past it are refused with a scoped error and are never decoded.

The flag bits carry `0x01` DPCM compression, `0x04` 16-bit audio and `0x10` stereo audio (per the Sierra Audio reference). Files with the version byte `0x8D` route to the old DPCM variant or plain unsigned 8-bit PCM. Every other version byte routes through the 16-bit DPCM, new 8-bit DPCM, 16-bit PCM and 8-bit PCM combinations. The reported coding is one of `pcm_u8`, `pcm_s16_le`, `pcm_s16_be`, `dpcm8_old`, `dpcm8_new` or `dpcm16`.

No public reference defines a big-endian indicator for 16-bit SOL PCM, so the byte order is a choice. The little-endian reading is the documented default. Both readings decode the same payload; the choice changes the reported coding and the samples.

Sample fidelity is exact. Unsigned 8-bit samples convert into the signed 16-bit domain as `(sample - 128) × 256`, which loses nothing. The 8-bit DPCM states clip to their documented unsigned 8-bit domain (`0..=255`) and convert the same way. 16-bit SOL ADPCM states clip to the signed 16-bit domain (`-32768..=32767`). Stereo 8-bit DPCM carries the left channel in the higher nibble and the right in the lower one. Stereo 16-bit ADPCM carries the left channel in the first byte of each pair and the right in the second, each with its own state. A stereo payload with an odd trailing byte drops that byte, as the frame count implies.

The Sierra Audio reference documents a low-pass filter for compressed 8-bit SOL ADPCM that averages every sample with the one two positions later, `FilteredSound[i] = (Sound[i] + Sound[i+2]) / 2` (leaving the last two samples undefined, which pass through unchanged here), and notes that compressed 16-bit files do not appear to need it. The optional `low_pass_filter` setting is off by default; when explicitly enabled by the user, it applies this averaging step to the decoded track of the import.

Decoded PCM payloads spread across worker threads in frame-aligned chunks (one chunk per worker) across both direct imports and connected conversion, track-splitting, and sound-analysis paths. DPCM payloads are a stateful recurrence and decode on the calling thread with cancellation checks. Zero workers selects all available cores and a positive count is honored explicitly.

M4A output validates explicit `bitrate_kbps` values against ISO/IEC 14496-3 AAC-LC channel bitrate bounds and requires the caller (or saved `sol_audio_import` defaults) to choose a positive bitrate rather than inventing a fallback value. Memory reservations account for co-resident raw file, parallel PCM chunk, decoded `i16`, widened `i32`, and encoder buffers (`file_convert::write_wav_input` 4096-frame WAV chunks, RFC 9639 4096-frame FLAC blocks, and `.m4a` resampling to 32/44.1/48 kHz plus ISO/IEC 14496-3 1024-sample / 6144-bit-per-channel AAC-LC frame bounds).

## Research references

- Audio container write-up — <https://wiki.multimedia.cx/index.php/Sierra_Audio>
- DPCM coding write-up — <https://wiki.multimedia.cx/index.php/Sierra_DPCM>

Every header constant, flag bit and delta table in the import traces to those two pages, and the unit tests verify the delta tables against the reference formulation.
