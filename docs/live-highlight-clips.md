# Live highlight clips

Start a capture or stream, then open **Operations → Live highlight clips**.
Select the running feed and browse to an existing clip folder. Use **Next**
to adjust the audio and motion weights, baseline, crop centre, resource
mode, and output encoding (container, video codec, rate control, quality,
bitrates, keyframe interval, output depth, and audio format). Choose
**Start clipping** when ready.
Clipping begins with the next picture, so start it early to build up pre-roll.
**Status** shows the frame and event counts, pending work and saved movies.
**Stop** saves the last event with the available post-roll. **Cancel** discards
the pending event. Both leave the parent recording or stream running. An
ordinary recorder stop drains its attached clipper automatically.

Output encoding is configurable at runtime. By default each saved MOV
contains independently decodable lossless H.264 pictures and uncompressed PCM
sound for bit-exact cuts. H.264 and HEVC expose lossless, CRF, CQP, VBR, and
CBR controls, including the configured peak bitrate. AV1 exposes lossless and
CQP controls. ProRes and DNxHR expose CQP controls; neither codec has a
mathematically lossless mode or a bitrate controller. FFV1 is mathematically
lossless. Unsupported codec and rate-control combinations fail before a clip
is written. Callers can select MP4 or Matroska containers, H.264, HEVC, AV1,
ProRes, DNxHR, or FFV1 video, GOP keyframe intervals, 8/10/12-bit output
precision, and PCM, ALAC, AAC-LC, or AC-3 audio. A file name combines the prefix with the
first selected presentation tick and container extension. Use a new prefix or
folder for another pass. Publication requires a folder that supports hard
links. Existing files are never replaced. Failure or cancellation of a file
pass discards its staged movies. Movies already delivered by a live session
remain available.

## Headless use

A saved program can run through the same detector. Supported inputs include
MP4, MOV, and Matroska/WebM containers across 8-bit, 10-bit, 12-bit, and
16-bit integer picture precision (`u8`/`u16`, `8`–`16` bits) and 4:0:0, 4:2:0,
4:2:2, and 4:4:4 chroma subsampling. Output dimensions must be even, at least
one `16x16` macroblock (ITU-T H.264 §6.2, SMPTE RDD 36, SMPTE ST 2019-1), and
at most `65535` pixels per side (ISO/IEC 14496-12 §12.1.3.2).
Supported input video codecs include AVC (H.264; Matroska presentation
reordering uses the 16-frame `MaxDpbFrames` ceiling from ITU-T H.264 Annex A
§A.3.1), HEVC (H.265), AV1, VP9, VP8, ProRes (SMPTE RDD 36), DNxHR (VC-3),
FFV1, MPEG-2 (streamed frame by frame in both MP4/MOV and Matroska), and DV.
Supported input audio codecs include PCM (MP4/MOV 16/24-bit signed integer and
32/64-bit IEEE float; Matroska 8-bit unsigned integer, 16/24/32-bit signed
little/big-endian integer, and 32/64-bit IEEE float per RFC 9559), AAC-LC,
AC-3, ALAC, FLAC, Opus, MP2, and MP3. Matroska/WebM inputs stream Segment `Info`, `Tracks`, `Chapters`, and cluster
blocks directly from disk under the active R16 memory budget without collecting
full-file block indexes into RAM or imposing a fixed metadata-size cap; single
blocks and laced frames share a reusable budgeted buffer. EBML element IDs
(`1`–`4` octets, RFC 8794 §5), VINT data sizes (`1`–`8` octets, RFC 8794 §4),
unsigned integers (`0`–`8` octets, RFC 8794 §7.2), floats (`0`/`4`/`8` octets,
RFC 8794 §7.3), and Matroska Block/SimpleBlock headers (`4`–`11` octets, RFC
9559 §10.1/§10.2) follow their specification widths, and Matroska audio tracks
require positive `SamplingFrequency` and `Channels >= 1` (RFC 9559
§5.1.4.1.30.1, §5.1.4.1.30.3). Matroska `BitDepth` (`0x6264`, RFC 9559
§5.1.4.1.30.5) is parsed and validated at full RFC 8794 §7.2 `u64` width (0–8
octets) without narrowing, so oversized values (such as `65552` or `65536`) and
unsupported PCM bit depths are rejected rather than wrapping or misdecoding.
The reader follows presentation order and the source clock (positive
`sample_delta >= 1` tick per ISO/IEC 14496-12 §8.6.1.2, and minimum `1` ms
block/segment ticks at the RFC 9559 Matroska `TimestampScale = 1_000_000` ns
millisecond clock; when `DefaultDuration` is absent, Matroska timing probes a
stack window of `MaxDpbFrames + 2` (`18`) timestamps derived from ITU-T H.264
Annex A §A.3.1 before falling back to `33` ms / 30 fps on single-frame tracks). The file path retains all sound tracks,
their channel counts, default selections and language codes. Clip chapters use
the new time origin. The live feed uses the selected program mix.

```sh
disc-library --live-highlight-clips process '{"source":"match.mov","output":"clips","sensitivity":0.8,"orientation":"portrait","container":"mp4","video_codec":"h264","rate_control":"crf","quality":20,"audio_codec":"aac","audio_bitrate_kbps":160,"workers":4}'
disc-library --settings-set 'live_highlight_clips={"pre_roll_ms":3500,"post_roll_ms":1500,"merge_gap_ms":2000,"video_codec":"hevc","rate_control":"crf","quality":18,"audio_codec":"alac"}'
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
| `baseline_ms` | Positive background adaptation time (`>= 1` ms), initially 3000 ms. |
| `pre_roll_ms`, `post_roll_ms` | Leading and trailing context, initially 5000 and 3000 ms. Cuts include whole overlapping pictures. |
| `merge_gap_ms` | Join bursts up to this far apart, initially 2000 ms. Overlapping padded intervals also coalesce. |
| `orientation` | `source` keeps the original geometry. `landscape` or `portrait` keeps a matching orientation or crops to 16:9 or 9:16 on the even chroma grid. |
| `focus_x`, `focus_y` | Crop centre from zero to one, initially 0.5 on each axis. The rectangle stops at picture edges. |
| `workers`, `yolo` | Zero workers selects all available CPU cores. A positive number specifies the pool size. YOLO uses the uncapped resource policy. |
| `container` | Output container: `mov` (default), `mp4`, or `mkv`. |
| `video_codec` | Output video codec: `h264` (default), `hevc`, `av1`, `prores`, `dnxhr`, or `ffv1`. |
| `rate_control` | Video rate control: `lossless` (default), `crf`, `cqp`, `vbr`, or `cbr`, subject to the selected codec's supported controls above. |
| `quality` | Quality target on the ITU-T H.264 §7.4.2.2 / H.265 §7.4.3.2.2 `0`–`51` QP scale (default `18.0`), mapped linearly to H.264/HEVC `crf`/`cqp` (`0`–`51` / `0`–`510` tenths), AV1 `base_q_idx` (`0`–`255`, AV1 Bitstream Specification §5.9.12), ProRes `qscale` (`1`–`224`, SMPTE RDD 36 §6.4), and DNxHR `qscale` (`1`–`255`, 8-bit encoder scale within SMPTE ST 2019-1). |
| `video_bitrate_kbps` | Target video bitrate in kbps (default `8000`) for `vbr` and `cbr`. |
| `max_bitrate_kbps` | Optional peak video bitrate ceiling in kbps (`0` disables the cap); available with H.264 and HEVC rate control. |
| `keyframe_interval` | Positive maximum frames between independent keyframes (`>= 1`, default `1` for all-intra cuts). |
| `output_depth` | Output bit depth: `source` (default, preserves input bit depth when the chosen codec supports it), `8`, `10`, or `12` (H.264 encoder: `8`; HEVC Main/Main10/Main12 per ITU-T H.265: `8`/`10`/`12`; AV1 §6.4.1, DNxHR per SMPTE ST 2019-1, and FFV1: `8`/`10`; ProRes per SMPTE RDD 36 §6: `10`). |
| `audio_codec` | Output audio codec: `pcm` (default, preserves source PCM depth across MOV, MP4, and Matroska including 16-bit signed `[-32768, 32767]`, 24-bit signed `[-8388608, 8388607]`, 32-bit float, and 64-bit float, with 32-bit integer sources preserved losslessly in 64-bit float and 8-bit unsigned sources in 16-bit signed), `pcm_16`, `pcm_24`, `pcm_f32`, `alac`, `aac` (`1`, `2`, `3`, `4`, `5`, `6`, or `8` channels per ISO/IEC 14496-3 Table 1.19), or `ac3`. Matroska PCM tracks record their exact `BitDepth` (`0x6264`, RFC 9559). |
| `audio_bitrate_kbps` | Target audio bitrate in kbps (default `192`) for `aac` and `ac3`. |

Actions, paths and feed selection belong to the individual request. Other
fields can be saved in the operation setting. Explicit selections override
saved defaults. A quiet program can produce no clips.

## Detection and references

The detector measures the geometric mean of PCM RMS and peak amplitude per
track and the RMS change of corresponding luma and chroma samples at the
source's native bit depth and chroma layout. It compares each with its own
time-weighted exponential background. The Euclidean norm of the weighted
positive rises must exceed one minus sensitivity. This gives either cue a
way to trigger independently. It also lets two smaller concurrent changes
trigger together. The first picture establishes the sound baseline.

A burst ends on the last hot picture. A movie becomes public when the feed
has advanced beyond both the merge gap and the sum of the two rolls since
that burst. This extra lookahead avoids duplicate footage and does not
lengthen the saved movie. An open movie streams to disk. Memory holds the
recent pre-roll and any gap still eligible to be bridged.

- [Audio for Sports Highlight Detection](https://arxiv.org/abs/2609.17923)
  reports the relevance of RMS and peak loudness and the benefits of
  complementary visual cues.
- [Multi-modal highlight extraction](https://personal.utdallas.edu/~John.Hansen/Publications/CP-ICASSP12-SportsVideo-0002381.pdf)
  motivates using motion activity and measuring change against the ambient
  program level.
