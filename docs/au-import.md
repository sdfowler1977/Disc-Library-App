# Sun/NeXT AU audio import

Open **Operations → AU import**, select a Sun/NeXT `.au` or `.snd` file and choose an output path. The decoder reads the file by content, so the name and extension of the source do not matter. Decoding preserves the declared sample rate and channel count exactly, carries an annotation title through to the output track, and writes the result to any published audio or video container format. Start with the defaults: automatic multicore scheduling and the output extension selecting the format.

Malformed, truncated or non-AU input is refused with a scoped error naming the offending field. A file whose declared data size exceeds the file, whose payload is not a whole number of frames, or whose encoding this decoder does not expand is reported rather than guessed at.

## Encodings

| Encoding | Code | Reported bit depth |
| --- | ---: | ---: |
| 8-bit ISDN mu-law (G.711) | 1 | 16 |
| 8-bit signed linear PCM | 2 | 8 |
| 16-bit signed big-endian linear PCM | 3 | 16 |
| 24-bit signed big-endian linear PCM | 4 | 24 |
| 32-bit signed big-endian linear PCM | 5 | 32 |
| 32-bit big-endian IEEE float | 6 | 32 |
| 64-bit big-endian IEEE float | 7 | 64 |
| 8-bit ISDN A-law (G.711) | 27 | 16 |

The G.722 and G.726 ADPCM families the NeXT table reserves (codes 23–26 and `0x37323632`) are recognized and named in the refusal, but not expanded. All sample data is big-endian. G.711 samples expand to 16-bit linear PCM. A Float64 source keeps its exact 64-bit samples through to writers that support them; every other encoding reports the significant bit depth it carried so fidelity survives retiming and re-encoding.

## Command line and served requests

For example, to convert a mu-law recording to a 16-bit WAV at a fixed bitrate, run

```sh
disc-library --au-import '{"source":"greeting.au","output":"greeting.wav","bitrate_kbps":0}'
```

The served tool `au_import` accepts the same object. Use `--settings-set au_import.workers=4` for a standing preference. Explicit request values override saved values. The operation name, the source and output paths stay out of saved defaults; the settings fields are the format, track, workers, resource mode, bitrate and overwrite consent.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Sun/NeXT AU file. Detected by the `.snd` magic, whatever it is named |
| `output` | Required | Destination path. The extension selects the format, or `format` forces one |
| `track` | 0 | A Sun/NeXT AU file carries a single audio track. Any other value is refused |
| `format` | auto | Follow the output extension, or force `wav`, `flac`, `alac`, `m4a`, `mp4`, `mov`, `mp3`, `mp2`, `aac`, `ac3`, `aiff`, `aifc`, `ogg` or `opus` |
| `bitrate_kbps` | 0 | Explicit bitrate for lossy output. Zero selects the encoder default; lossless formats ignore it |
| `workers` | 0 | Automatic multicore decoding across the host CPU cores. A positive count bounds the parallel workers |
| `resource_mode` | auto | `auto`, `standard`, `performance` or `yolo` memory budget policy for the run |
| `overwrite` | false | Allow replacement of an existing output file |

## Safety and scheduling

The source is never overwritten, and the output must differ from it. An existing output is protected: without `overwrite` the import refuses and leaves it untouched, and even with `overwrite` a self-replacement (`output` equal to `source`) is refused as its own error. Symlinked output ancestors are rejected before any decoding starts, so a bad symlink cannot redirect the write.

Per-sample decoding is split into frame-aligned chunks that decode independently and concatenate bit-exactly, so the worker count never changes the result. The conversion schedule bounds concurrency and I/O against the measured memory budget, and the report states both the requested `workers` and the observed `workers_used`.

## Reading the result

The report echoes the operation, the resolved `source` and `output` paths, the written `format` and `bytes`, and `audio_tracks`. It states the decoded `sample_rate`, `channels`, `frames`, `duration_seconds`, `encoding` name, `bit_depth` and `float` flag of the source, the `annotation` block as one readable string, the `workers` and `workers_used` counts and the `resource_mode` in force. The annotation `title` record, when present, becomes the name of the output track.
