# ISS audio import

**Operations → ISS audio import** takes a FunCom Interactive Sound System
(`.iss`) stream and turns it into an ordinary library track. Choose the source
— one stream or a whole folder — and the destination file or folder. **Next**
opens the format, frame window, worker and overwrite controls. **Run
operation** decodes the stream and shows the header it read, how many frames
survived, and where the track landed.

For a single stream, run

```sh
disc-library --iss-audio-import voice.iss voice.wav
```

To import a folder of streams into a library folder as FLAC, run

```sh
disc-library --iss-audio-import inbox library --format flac --workers 8
```

The command also accepts a JSON object. Use the same object as the parameters
for the served `iss_audio_import` method or the arguments of the
`iss_audio_import` tool. For example,

```json
{
  "source": "inbox",
  "output": "library",
  "format": "flac",
  "start_frame": 0,
  "end_frame": 4096,
  "trim_to_declared": true,
  "workers": 4,
  "resource_mode": "performance"
}
```

## Controls

JSON names use underscores where command options use hyphens.

| Option | Default | Effect |
| --- | --- | --- |
| `--source` | — | One `.iss` stream, or a folder whose direct children are streams. Content decides, so a mislabelled extension still imports. |
| `--output` | — | The destination file, or the destination folder of a folder import. |
| `--format` | `auto` | Infer from the output extension. An explicit format must match that extension. A folder import needs one, because a folder has no extension. |
| `--bitrate-kbps` | 0 | Automatic encoding. A positive value requires a format with a bitrate control. |
| `--start-frame` | 0 | First frame to import, counted after the trim below. |
| `--end-frame` | 0 | Frame after the last one to import. Zero means the end of the stream. |
| `--trim-to-declared` | on | Honor the stream length declared in the header. Adaptive decoders append a constant-padding tail past the real audio; turning this off keeps every decoded frame. |
| `--workers` | 0 | Automatic multicore scheduling, or an explicit worker count. |
| `--resource-mode` | `auto` | Follow the current setting or select `standard`, `performance` or `yolo`. |
| `--overwrite` | off | Permit replacement of an existing destination. Without it an existing file is kept and the run fails. |

Save defaults with, for example,
`disc-library --settings-set 'iss_audio_import={"format":"flac","workers":4}'`.
Paths, the frame window and replacement permission belong to individual runs.

## The format

The reference is the FunCom Interactive Sound System description published at
`wiki.multimedia.cx`, *ISS (Interactive Sound System)*, together with the
adaptive differential expansion in FFmpeg's `libavcodec/adpcm.c`, which lists
this container among its users. The implementation in `src/iss_audio.rs`
follows both; the tables there are the ones named below.

A stream is a textual header followed by the audio. The header is ten
space-separated fields:

| Field | Name | Meaning |
| --- | --- | --- |
| 0 | Identifier | `IMA_ADPCM_Sound` for adaptive differential packets, `PCM_Sound` for raw sixteen-bit samples. Anything else is refused. |
| 1 | BlockSize | Bytes per block, at least four per channel and at most 1 MiB. |
| 2 | File id | Free text; reported with the receipt. |
| 3 | OutSize | Declared output length, in samples for mono and in frames for stereo. Zero keeps everything decoded. |
| 4 | Stereo | Zero for mono, one for stereo. |
| 5 | Unused | Reserved by the format. |
| 6 | RateDivisor | The rate `44100` is divided by to obtain the sample rate. |
| 7 | Unused | Reserved by the format. |
| 8 | Version | Free text; reported with the receipt. |
| 9 | Size | Bytes of audio following the header. |

The audio starts after the header, past at most one separating space. Every
block of an adaptive stream opens with a four-byte-per-channel anchor holding
the predictor sample and the step index as a little-endian unsigned value; the
remaining bytes are nibbles, two per byte for mono and one shared byte per
stereo frame otherwise. A raw block carries nothing but interleaved
little-endian samples.

Blocks reset their state from the anchor, so they decode independently and can
be split across worker threads. The declared length trims the constant-padding
tail the adaptive decoders append, counted in samples for mono and in frames
for stereo.

## Fidelity and errors

Sixteen-bit samples are carried through untouched: no resampling, no gain and
no dithering is applied between the decoder and the writer, and the receipt
reports the source depth alongside the header. A wave, FLAC or ALAC
destination therefore holds the decoded values exactly; a lossy destination
encodes them as usual.

The identifier, block size, output size, channel count and rate divisor are
validated before a single sample is produced, and the declared stream size is
checked against the bytes that actually follow the header. A damaged or
truncated stream, an odd raw block, a frame window that selects nothing, a
missing source and an existing destination are each reported as a scoped
error. Cancellation and failed imports leave existing output files in place,
because the writer works in a private sibling directory and a single atomic
operation publishes the result.