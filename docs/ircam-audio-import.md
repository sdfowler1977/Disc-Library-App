# IRCAM audio import

In Operations, choose **IRCAM audio import** and select a source `.sf` file
together with a new output path. The file is decoded with the in-house
multicore reader — no third-party decoder — and published through the
library's verified audio writer. The operation is also reachable from the
command line and the served RPC surface. `.sf` files are recognized by the
library organizer (`ircam-sf`), indexed by library search as `audio` using
their actual sample codec (`pcm`, `pcm_float`, `aLaw`, `uLaw`), converted
by the ordinary conversion pipeline, and queued automatically by
watch-folder conversion.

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
| `bitrate_kbps` | 0 | Bitrate for lossy outputs (`0..=u32::MAX`, matching the `u32` writer parameter). Zero uses the format default; lossless outputs refuse a positive bitrate. |
| `gain_db` | 0 | Linear gain trim applied to every sample (`10^(gain_db / 20)`). Any finite dB value whose IEEE-754 32-bit float amplitude ratio is finite is accepted. |
| `workers` | 0 | Zero uses the budget's multicore parallelism (all CPU cores in `yolo`). A positive count is honored exactly. |
| `resource_mode` | auto | Inherit the configured mode or select `standard`, `performance` or `yolo`. |
| `overwrite` | false | Replace an existing output file. A retry never re-applies a stale switch. |

`source` and `output` travel with every request; they are refused as saved
defaults. Per-run fields override saved controls.

## The `.sf` format

An IRCAM sound file follows the libsndfile `src/ircam.c` container contract:
a fixed 1024-byte header (`IRCAM_DATA_OFFSET = 1024`) followed by pure
interleaved sample data. There is no frame index and no footer: the frame
count is `(file length − 1024) / block size`, and unlike upstream truncation
this decoder requires it to divide evenly and refuses partial trailing
frames.

- The first four bytes identify the format and the file's endianness with
  libsndfile's masked marker pair (`IRCAM_BE_MASK = 0xFFFF00FF` /
  `IRCAM_BE_MARKER = 0x64A30000` and `IRCAM_LE_MASK = 0xFF00FFFF` /
  `IRCAM_LE_MARKER = 0x0000A364`). The mask drops the varying byte
  completely (conventionally `0x01..=0x04`, though any byte value is
  accepted): big-endian `64 A3 <xx> 00`, little-endian `00 <xx> A3 64`.
- Header bytes `[4..8]` hold the sample rate as an IEEE-754 32-bit float
  (rounded to the nearest integer, matching `psf_lrintf(samplerate)` in
  libsndfile `src/ircam.c`), `[8..12]` hold the channel count and `[12..16]`
  hold the encoding code, all in the file's endianness.
- Supported encodings (libsndfile `src/ircam.c`): 16-bit PCM (`0x00000002`),
  32-bit float (`0x00000004`), A-law (`0x00010001`), mu-law (`0x00020001`),
  and 32-bit PCM (`0x00040004`). Up to `SF_MAX_CHANNELS = 1024` channels
  (libsndfile `src/common.h` / `src/ircam.c`) are supported. ITU-T G.711
  mu-law and A-law expand to exact signed 16-bit linear ranges `±32124` and
  `±32256`.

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
