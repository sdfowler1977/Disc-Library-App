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
| `bitrate_kbps` | 0 | M4A bitrate. Zero keeps 256 |
| `overwrite` | false | Allow atomic replacement of an existing output |
| `low_pass_filter` | false | Apply the format reference's low-pass filter to the decoded samples |

## Reading the result

The analysis reports the header version (`classic` or `modern`), the raw version byte, the flag bits, the sample rate, the channel count, the detected coding, the payload offset and size, any trailing bytes past the declared payload, the frame count and the duration. Import reports the same facts plus the published file, its format, the sample count and the byte count.

Two header layouts are documented for the format. The classic 13-byte `AUDHeader` carries a shift byte and a little-endian 32-bit payload size, with the audio data at the shift plus two. The modern 11-byte header carries an 11-byte header size and a 16-bit payload size, with the data at offset 11.

Both layouts are checked against the file length. A reading is credible when the declared payload fits the file and leaves no more trailing bytes than the layout allows: two for the classic header, four for the modern one, because the modern header is two bytes shorter and the two layouts therefore differ by two bytes of accounting. When exactly one reading is credible, that reading is adopted. When both are credible, the classic reading is adopted only when it accounts for the file exactly, with no trailing byte; otherwise the modern reading is adopted, because it starts the payload at the end of its own header. A file that neither reading explains is reported as truncated and is never decoded.

Two files remain indistinguishable in principle: a classic file whose payload is smaller than 64 KiB and whose shift byte is 11 is byte-for-byte identical to a modern file whose payload begins with two zero bytes and which carries exactly two trailing bytes. Such a file is read as classic, because the classic reading accounts for it exactly.

The flag bits carry `0x01` DPCM compression, `0x04` stereo and `0x10` 16-bit. Files with the version byte `0x8D` route to the old DPCM variant or plain unsigned 8-bit PCM. Every other version byte routes through the 16-bit DPCM, new 8-bit DPCM, 16-bit PCM and 8-bit PCM combinations. The reported coding is one of `pcm_u8`, `pcm_s16_le`, `pcm_s16_be`, `dpcm8_old`, `dpcm8_new` or `dpcm16`.

No public reference defines a big-endian indicator for 16-bit SOL PCM, so the byte order is a choice. The little-endian reading is the documented default. Both readings decode the same payload; the choice changes the reported coding and the samples.

Sample fidelity is exact. Unsigned 8-bit samples convert into the signed 16-bit domain as `(sample - 128) × 256`, which loses nothing. The 8-bit DPCM states clip to their documented 0..255 domain and convert the same way. Stereo 8-bit DPCM carries the left channel in the higher nibble and the right in the lower one. Stereo 16-bit ADPCM carries the left channel in the first byte of each pair and the right in the second, each with its own state. A stereo payload with an odd trailing byte drops that byte, as the frame count implies.

The format reference also documents a low-pass filter that averages every sample with the one two positions later, `FilteredSound[i] = (Sound[i] + Sound[i+2]) / 2`, leaving the last two samples undefined. The `low_pass_filter` setting applies that filter to the decoded samples of an import. It is off by default, so the published samples are the decoded samples unless the setting asks for the filter.

Decoded PCM payloads spread across worker threads in frame-aligned chunks. DPCM payloads are a stateful recurrence and decode on the calling thread with cancellation checks. Zero workers selects all available cores and a positive count is honored exactly.

## Research references

- Audio container write-up — <https://wiki.multimedia.cx/index.php/Sierra_Audio>
- DPCM coding write-up — <https://wiki.multimedia.cx/index.php/Sierra_DPCM>

Every header constant, flag bit and delta table in the import traces to those two pages, and the unit tests verify the delta tables against the reference formulation.
