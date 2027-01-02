# Custom capture profiles

Open **Operations → Capture profiles** to create, inspect, update, duplicate,
rename, archive, import, export, validate, apply, and record with named local
capture profiles. Each profile groups container, video codec, audio codec,
rate control, bitrate or quantizer quality, resolution and scaling, fractional
frame rate, frame timing, audio layout, and live-streaming transport settings
for **Basic capture**, **Studio recording**, and **Live streaming**.

Local capture profiles are stored as JSON documents under the application data
directory (`capture-profiles/` by default, or an explicit `directory`). Deleting
a profile is non-destructive: the file moves to `archived/` instead of being
unlinked. Built-in delivery profiles and delivery presets are read-only and
protected from mutation, deletion, or name collisions; duplicate or seed from
any built-in entry to create a customized local profile.

## Actions

Every action is available in **Operations → Capture profiles**, from the
command line (`--custom-capture-profiles`), and over the served
`custom_capture_profiles` JSON-RPC / MCP tool.

| Action | Purpose |
| --- | --- |
| `list` | List local capture profiles, built-in delivery profiles and presets (`delivery_preset_ids`), and active target assignments. |
| `show` | Inspect one local profile or built-in delivery profile/preset (including a 1-minute delivery size estimate and target compatibility report for delivery presets). |
| `create` | Create a new local profile from saved defaults or `from_builtin`, applying any field overrides. |
| `update` | Modify fields of an existing local profile after full compatibility validation. |
| `duplicate` | Clone a local profile or built-in delivery profile/preset to `new_name`, with optional field overrides. |
| `rename` | Atomically rename a local profile and update active target assignments if it was active. |
| `delete` | Move a local profile to `archived/`. Refuses active profiles unless `force` is true. |
| `export` | Export a local profile (`disc-library.capture-profile`) or the built-in delivery preset catalog (`disc-delivery-presets`) with a SHA-256 receipt. |
| `import` | Import a `disc-library.capture-profile` or `disc-delivery-presets` JSON file into the local store. |
| `validate` | Validate a local profile, inline field set, or built-in delivery preset (with optional overrides) for target compatibility and 1-minute size estimation without writing state. |
| `apply` | Apply a validated profile to `basic`, `studio`, `streaming`, or `all` settings; rolls back persisted settings on failure. Optionally runs real-media recording when `source` and `output` (or streaming `endpoint`) are supplied. |
| `record` | Execute a profile directly against a real MP4, MKV, or FLV `source` into a local container `output` or a live streaming `endpoint`. |

## Command and RPC examples

The command line accepts an action before a JSON object or an `action` field
inside the JSON object. The served `custom_capture_profiles` tool takes the
same JSON object.

```sh
disc-library --custom-capture-profiles list
disc-library --custom-capture-profiles create '{"name":"Studio-1080p60","container":"mp4","video_codec":"h264","rate_control":"vbr","bitrate_kbps":12000,"max_bitrate_kbps":16000,"width":1920,"height":1080,"scaling_mode":"fit","scaling_filter":"lanczos","fps_num":60000,"fps_den":1001,"frame_timing":"cfr","audio_codec":"aac","audio_channels":"stereo","audio_sample_rate_hz":48000,"audio_bitrate_kbps":256}'
disc-library --custom-capture-profiles validate '{"profile":"Studio-1080p60","target":"all"}'
disc-library --custom-capture-profiles apply '{"profile":"Studio-1080p60","target":"studio"}'
disc-library --custom-capture-profiles record '{"profile":"Studio-1080p60","target":"studio","source":"clip.mp4","output":"recorded.mp4"}'
disc-library --custom-capture-profiles export '{"profile":"Studio-1080p60","path":"exports/studio-1080p60.json"}'
disc-library --custom-capture-profiles import '{"path":"exports/studio-1080p60.json","new_name":"Studio-Copy"}'
```

Built-in delivery presets (`archival-master`, `broadcast-mastering`,
`web-streaming`, `mobile-playback`, `optical-dvd`, `optical-bluray`, and
`editing-intermediate`) can be inspected, validated with field overrides,
exported in `disc-delivery-presets` format, and imported as local capture
profiles:

```sh
disc-library --custom-capture-profiles show '{"profile":"optical-dvd"}'
disc-library --custom-capture-profiles validate '{"profile":"optical-dvd","bitrate_kbps":15000}'
disc-library --custom-capture-profiles export '{"profile":"delivery-presets","path":"exports/delivery-presets.json"}'
disc-library --custom-capture-profiles import '{"path":"exports/delivery-presets.json","profile":"web-streaming","new_name":"Web-Custom"}'
```

## Settings and runtime controls

Save default operation values under `custom_capture_profiles` or via the
individual `custom_capture_profiles.*` keys in Settings (`--settings-describe`
lists all keys and defaults):

- `custom_capture_profiles.directory` — local profile store folder (empty uses
  the application data directory's `capture-profiles` folder).
- `custom_capture_profiles.default_target` — default `apply` target (`studio`,
  `basic`, `streaming`, or `all`).
- `custom_capture_profiles.default_container`,
  `custom_capture_profiles.default_video_codec`,
  `custom_capture_profiles.default_audio_codec`,
  `custom_capture_profiles.default_scaling_mode`,
  `custom_capture_profiles.default_scaling_filter` — defaults for new profiles.
- `custom_capture_profiles.batch_frames` (default `0`, automatic),
  `custom_capture_profiles.audio_packet_batch` (default `0`, automatic; `32` in
  Standard/Performance auto mode),
  `custom_capture_profiles.stream_connect_timeout_ms` (default `5000` ms,
  minimum `1`), and `custom_capture_profiles.digest_buffer_bytes` (default
  `65536` bytes, minimum `1`).
- `video.scaling_mode` (`source`, `fit`, `fill`, `stretch`, `upscale`; default
  `stretch`) controls how Studio capture maps source frames onto the output
  geometry.
- `output.bframes` (default `2`) sets consecutive B-frames across capture
  recording and is validated at save time against the encoder's 8-bit unsigned
  field range (`0..=255`).

Resource policy (`resource_mode`: `auto`, `standard`, `performance`, or `yolo`)
and CPU worker count (`workers`, `0` for automatic) control execution budgets
independently of profile encoding quality:

- **Standard** enforces the shared resident-memory ceiling (50% of measured
  usable system capacity) and schedules multicore CPU workers automatically.
- **Performance** schedules all available CPU cores within the configured
  resident-memory ceiling.
- **YOLO** lifts software batch caps, worker caps, and resident-memory ceiling
  refusals while preserving allocation-failure recovery and output integrity.

## Formats, scaling, timing, and cited numeric bounds

Profile names have no length cap; only empty names and control characters are
rejected. Bitrates, dimensions above the minimum, frame rates, keyframe
intervals, worker counts, batch sizes, connect timeouts, and digest buffer
sizes carry no artificial upper ceilings. Every enforced numeric bound follows
an exact published specification or storage-field requirement:

| Parameter | Enforced bound | Published standard / storage reference |
| --- | --- | --- |
| `width`, `height` | `0` (keep source) or even integer `>= 16` | ITU-T H.264 clauses 6.2 and 7.4.2.1.1 (16×16 luma macroblock minimum and 4:2:0 2×2 chroma subsampling alignment). Studio `plan_scale_geometry` aligns output extents to the same rule. |
| `quality` (`h264`, `h264_intra`, `avc_intra`) | `0..=51` | ITU-T H.264 clause 7.4.1 (8-bit `Qp` range `0..=51`; `QpBdOffsetY = 6 * (BitDepthY - 8)` above 8-bit; this product's H.264 path is 8-bit). |
| `quality` (`hevc`) | `0..=51` | ITU-T H.265 clause 8.6 (8-bit `Qp` range `0..=51`; this product's custom-capture HEVC path is 8-bit). |
| `quality` (`av1`) | `0..=255` | AV1 Bitstream Specification `base_q_idx` (8-bit unsigned quantization index `0..=255`). |
| `quality` (`vp8`) | `0..=51` | Mapped onto the 7-bit VP8 `q_index` (`0..=127`) from H.264-style QP `0..=51`. |
| `quality` (`mjpeg`) | `0..=51` | ITU-T T.81 quantization tables scaled from QP `0..=51`. |
| `quality` (`prores_*`, `dnxhr_*`, `dnxhd`, `vc3_hd`, `vc3_hr`, `ffv1`) | `0..=255` (`u8`) | Variant-based mezzanine / lossless codecs (SMPTE RDD 36, SMPTE ST 2019 VC-3, RFC 9043) define no QP quantizer; bounded only by the `u8` field. |
| `bframes`, `output.bframes` | `0..=255` (`u8`) | No video codec standard in this set defines a separate B-frame count ceiling; bounded only by the unsigned 8-bit encoder field (`u8::MIN..=u8::MAX`). Validated at save time in settings and profile definitions. |
| `audio_sample_rate_hz` (`aac`) | `>= 8000` Hz | ISO/IEC 14496-3 Table 1.18 (MPEG-4 AAC-LC Sampling Frequency Index `0x0..=0xB`, spanning 96000 Hz down to 8000 Hz). |
| `audio_sample_rate_hz` (`ac3`) | `32000`, `44100`, or `48000` Hz | ATSC A/52 (ETSI TS 102 366) Table 4.1 (`fscod`). |
| `audio_channels` (`flv` PCM, `rtmp`/`rtmps`) | `<= 2` | Adobe FLV Specification v10.1 Annex E.4.2.1 (1-bit `SoundType` encodes mono or stereo only). |
| `audio_channels` (`ac3`, `srt`/`rist` AC-3) | `<= 6` | ATSC A/52 (ETSI TS 102 366) clause 4.3.2 (`acmod` up to 5 + `lfeon` = 6 channels / 5.1). |
| `audio_channels` (`whip`) | `<= 2` | Stereo WebRTC audio packetizer (`mono` or `stereo`). |
| `audio_bit_depth` | `16` or `24` | Integer PCM container writers (`sowt` 16-bit and `in24` 24-bit in ISO BMFF / QuickTime and `A_PCM/INT/*` in Matroska). |
| VFR sample duration (90 kHz ticks) | `1..=4294967295` (`u32`) | ISO/IEC 14496-12 `stts` `sample_delta` (`unsigned int(32)`, positive for monotonic VFR frame durations). |
| ProRes 4444 color tags | `0..=255` (`u8`) | SMPTE RDD 36 ProRes frame header 1-byte unsigned ITU-T H.273 code points (`color_primaries`, `transfer_characteristics`, `matrix_coefficients`). |
| Optical disc delivery preset compatibility | DVD: 9.8 Mbps video / 10.08 Mbps muxed, 720×576, 6 ch / 1.536 Mbps audio, 18-frame GOP, 4.7/8.5 GB; Blu-ray: 40 Mbps, 3840×2160, 8 ch / 9.216 Mbps audio, 25/50 GB | DVD-Video Book B and Blu-ray Disc format specifications; reported as advisory compatibility checks in `delivery_compatibility` without refusing overrides. |

Incompatible codec, container, rate-control, audio, or transport combinations
fail with a scoped error and never mutate saved profiles or persisted runtime
settings.
