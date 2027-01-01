# IRCAM audio import

In Operations, choose **IRCAM audio import** and select a source `.sf` file
together with a new output path. The file is decoded with the in-house
multicore reader — no third-party decoder — and published through the
library's verified audio writer. The operation is also reachable from the
command line and the served RPC surface, and `.sf` files are recognized by
the library organizer (`ircam-sf`) so they can be browsed and converted with
the ordinary conversion pipeline.

Overwrite is off by default: the import refuses an existing output path
unless `overwrite` is true, and the staged file is published with a single
atomic rename (or a hard link for a new file). Cancel discards the staged
output and leaves the destination untouched.

## Command and RPC

Pass the same fields to the `ircam_audio_import` tool or the command.

```sh
disc-library --ircam-audio-import '{"source":"field.sf","output":"field.wav"}'
disc-library --ircam-audio-import '{"source":"field.sf","output":"field.flac","workers":4}'
disc-library --ircam-audio-import '{"source":"field.sf","output":"field.mp3","format":"mp3","bitrate_kbps":192,"gain_db":-3}'
disc-library --settings-set 'ircam_audio_import={"gain_db":3,"workers":2,"resource_mode":"yolo"}'
```

| Saved control | Default | Meaning |
| --- | ---: | --- |
| `format` | auto | Output container. Auto takes the output file's extension; an explicit value must match it. |
| `bitrate_kbps` | 0 | Bitrate for lossy outputs. Zero uses the format default; lossless outputs refuse a positive bitrate. |
| `gain_db` | 0 | Trim applied to every sample, from −24 to +24 dB. |
| `workers` | 0 | Zero uses the budget's multicore parallelism (all CPU cores in `yolo`). A positive count is honored exactly. |
| `resource_mode` | auto | Inherit the configured mode or select `standard`, `performance` or `yolo`. |
| `overwrite` | false | Replace an existing output file. A retry never re-applies a stale switch. |

`source` and `output` travel with every request; they are refused as saved
defaults. Per-run fields override saved controls.

## The `.sf` format

An IRCAM sound file is a libsndfile-style container with a 1024-byte header
followed by pure interleaved sample data. There is no frame index and no
footer: the frame count is `(file length − 1024) / block size`, and it must
divide evenly.

- The first four bytes identify the format and the file's endianness with one
  masked marker pair: big-endian `64 A3 <01..04> 00`, little-endian
  `00 <01..04> A3 64`.
- Header bytes `[4..8]` hold the sample rate as a 32-bit float, `[8..12]`
  the channel count and `[12..16]` the encoding code, in the file's
  endianness.
- Supported encodings: 16-bit PCM (`0x00000002`), 32-bit float
  (`0x00000004`), A-law (`0x00010001`), mu-law (`0x00020001`) and 32-bit
  PCM (`0x00040004`). Up to 1024 channels are supported.

## Fidelity

Decoding normalizes every encoding to the pipeline's 32-bit floating-point
representation:

- 16-bit PCM and G.711 mu-law/A-law expand to the native 16-bit path, so a
  16-bit target receives the values bit-exactly and wider targets are
  quantized deterministically.
- 32-bit PCM is carried as 32-bit float, the pipeline's own representation.
- 32-bit float is carried end-to-end unchanged.

WAV output stores 32-bit float; lossy and other compressed targets follow
their format's usual conversion. The receipt reports the encoding,
endianness, sample rate, channels, frames, duration, audio track count and
the worker count actually used.
