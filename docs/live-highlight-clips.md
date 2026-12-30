# Live highlight clips

Start a capture or stream, then open **Operations → Live highlight clips**.
Select the running feed and browse to an existing clip folder. Use **Next**
to adjust the audio and motion weights, baseline, crop centre and resource
mode. Choose **Start clipping** when ready.
Clipping begins with the next picture, so start it early to build up pre-roll.
**Status** shows the frame and event counts, pending work and saved movies.
**Stop** saves the last event with the available post-roll. **Cancel** discards
the pending event. Both leave the parent recording or stream running. An
ordinary recorder stop drains its attached clipper automatically.

Each saved MOV contains independently decodable, lossless H.264 pictures and
uncompressed sound. This prioritizes picture fidelity and exact cuts and can
use substantial disk space. A file name combines the prefix with the first
selected presentation tick. Use a new prefix or folder for another pass.
Publication requires a folder that supports hard links. Existing files are
never replaced. Failure or cancellation of a file pass discards its staged
movies. Movies already delivered by a live session remain available.

## Headless use

A saved program can run through the same detector. The source can be an
MP4 or MOV with 8-bit 4:2:0 AVC, HEVC or AV1 pictures and PCM, AAC-LC,
AC-3 or lossless ALAC audio. The reader follows presentation order and the
source clock, including variable picture durations. The file path retains
all sound tracks, their sample rates, channel counts, default selections
and language codes. Clip chapters use the new time origin.
The live feed uses the selected program mix.

```sh
disc-library --live-highlight-clips process '{"source":"match.mov","output":"clips","sensitivity":0.8,"orientation":"portrait","workers":4}'
disc-library --settings-set 'live_highlight_clips={"pre_roll_ms":3500,"post_roll_ms":1500,"merge_gap_ms":2000}'
```

Use the same running server as the capture for live controls. The served
tool accepts direct arguments and the standard input envelope. The paired
CLI sends the same requests.

```sh
disc-library --studio studio.peer live_highlight_clips '{"action":"start","feed":"capture","output":"clips","prefix":"Match"}'
disc-library --studio studio.peer live_highlight_clips '{"action":"status"}'
disc-library --studio studio.peer live_highlight_clips '{"action":"stop"}'
```

| Field | Meaning |
| --- | --- |
| `action` | `start`, `status`, `stop`, `cancel` or `process`. A file request defaults to `process`. |
| `feed` | `capture` or `stream` for `start`. One active highlight session per host. |
| `source`, `output` | File for `process` and destination folder for `start` or `process`. |
| `prefix` | A file name stem, default `Highlight`. |
| `sensitivity` | Zero to one. Larger values pick up smaller changes. Default 0.75. |
| `audio_weight`, `visual_weight` | Nonnegative contributions, both initially one. Set either to zero to isolate the other cue. |
| `baseline_ms` | Background adaptation time, initially 3000 ms. |
| `pre_roll_ms`, `post_roll_ms` | Leading and trailing context, initially 5000 and 3000 ms. Cuts include whole overlapping pictures. |
| `merge_gap_ms` | Join bursts up to this far apart, initially 2000 ms. Overlapping padded intervals also coalesce. |
| `orientation` | `source` keeps the original geometry. `landscape` or `portrait` keeps a matching orientation or crops to 16:9 or 9:16 on the even chroma grid. |
| `focus_x`, `focus_y` | Crop centre from zero to one, initially 0.5 on each axis. The rectangle stops at picture edges. |
| `workers`, `yolo` | Zero workers selects all available CPU cores. A positive number specifies the pool size. YOLO uses the uncapped resource policy. |

Actions, paths and feed selection belong to the individual request. Other
fields can be saved in the operation setting. Explicit selections override
saved defaults. A quiet program can produce no clips.

## Detection and references

The detector measures the geometric mean of PCM RMS and peak amplitude per
track and the RMS change of corresponding luma and chroma samples. It compares
each with its own time-weighted exponential background. The Euclidean norm of
the weighted positive rises must exceed one minus sensitivity. This gives
either cue a way to trigger independently. It also lets two smaller concurrent
changes trigger together. The first picture establishes the sound baseline.

A burst ends on the last hot picture. A movie becomes public when the feed
has advanced beyond both the merge gap and the sum of the two rolls since
that burst. This extra lookahead avoids duplicate footage and does not
lengthen the saved movie. An open movie streams to disk. Memory holds the
recent pre-roll and any gap still eligible to be bridged.

- [Clip settings and live generation](https://support.restream.io/en/articles/11794605-customize-the-settings-for-your-clips)
  informed the live delivery, framing choices and reusable settings.
- [Live clip review during a broadcast](https://help.wayin.ai/en/articles/18551825-how-to-use-ai-live-clipping)
  describes opening finished clips while the original broadcast continues.
  The live capture and loopback stream tests exercise that workflow locally.
- [Audio for Sports Highlight Detection](https://arxiv.org/abs/2609.17923)
  reports the relevance of RMS and peak loudness and the benefits of
  complementary visual cues.
- [Multi-modal highlight extraction](https://personal.utdallas.edu/~John.Hansen/Publications/CP-ICASSP12-SportsVideo-0002381.pdf)
  motivates using motion activity and measuring change against the ambient
  program level.
