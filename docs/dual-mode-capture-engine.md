# Dual-Mode Capture & Broadcast Studio Engine (Current SOTA)

Updated: 2026-12-24 (PR #21 – PR #40 merged on `master`).
See **[../BUILD_PLAN.md](../BUILD_PLAN.md)** for the full workspace build plan and agent handoff rules.

## Overview

One unified pure-Rust capture and broadcast engine with two operating modes—**Basic / Standard Mode** (automated, streamlined controls, full SOTA quality) and **Professional Studio Mode** (full OBS-exceeding multi-scene broadcast studio with granular controls)—plus **Window / Direct Capture**, all sharing one stop path, one unified Live VSR upscaler, one hardware-accelerated encoding pipeline, and zero external binaries.

## Standard Auto guided recording

Open **Capture** in Basic mode. **Save a VHS tape or DVD** looks for a loaded DVD,
a single recording in the configured intake folder, an open tape preview or a
recognized Windows analog adapter with its own sound input. Use **Choose file**
to select a recording directly. If candidates are ambiguous, choose the source
instead of letting the app pick a tape or sound device arbitrarily.

* DVD intake uses the feature selected by the disc scanner, adaptive MPEG field
  processing and the local conversion queue. The disc clock keeps the picture
  and sound together. For AC-3 DVDs, the movie includes a restored listening
  track and a copy of the synchronized disc track. MP2 audio is cleaned during
  its existing conversion.
* Tape files use the VHS restoration pipeline, including line timing correction,
  field reconstruction and sound cleanup. Live adapters and tape preview windows
  feed the Studio recorder. The latter uses desktop audio, so mute unrelated apps.
* **Record a game, podcast or stream** uses the active window, playback title
  hints and window size, excluding the app itself. The primary display is the
  fallback. Turn off **Auto grab** to use the monitor picker and region.
  **Auto-start** waits for sustained picture changes or sound. Cancelling while
  waiting opens no movie. Bar detection uses several frames, trims each edge
  independently and fixes the output size before opening the writer.
* Guided recordings are local. They do not activate saved broadcast destinations
  or replace the saved scene collection. The Professional toolbar controls the
  same automation on the current scene, with manual controls still available.

The six shared settings are `capture.auto_grab`, `capture.auto_crop`,
`capture.auto_upscale`, `capture.auto_start`, `capture.auto_levels` and
`capture.auto_calculate`. They default on for guided Basic sessions and off
in Professional. Explicit choices survive mode changes. Automatic scaling
aims for at least 1080 lines and preserves larger pictures. The resource profile
controls scheduling and memory use independently of recording quality.

```text
disc-library --guided digitize
disc-library --guided digitize --source D:\VIDEO_TS --directory C:\Movies
disc-library --guided record --duration-ms 30000
disc-library --guided record --source C:\Movies\playback.mp4
disc-library --settings-set capture.auto_start=false
disc-library --settings-describe
```

For live sources press Enter to stop or use `--duration-ms` to bound the entire
session, including time spent waiting. A movie supplied to `record` plays on
the Studio clock with its own soundtrack. The CLI prints a JSON receipt.

The RPC tool `guided_start` takes `workflow` (`digitize` or `record`) and
optional `source` and `directory` paths. Files and DVD jobs return the saved
output when done. A live start returns `state=starting`. Read
`studio_status.capture` to check for `waiting` and the frame count. Call
`capture_stop` to collect the saved path or a recording error.

## Engine Module Map

| Module | Ownership |
| --- | --- |
| `src/capture/studio.rs` | `StudioSession`: scenes, sources, 16-bit `video_filters` grades, cached 16-bit `motion_graphics` lower-thirds, unified `LiveVsrUpscaler`, camera/mic effects, packet scheduler |
| `src/capture/studio/scene.rs` | Scene ordering, transitions, activation, persistence |
| `src/capture/studio/sources.rs` | Display, window, camera, media file, SRT listener, SDI, `SourceKind::NetworkStream` (live HLS/DASH/RTSP/MPEG-TS), and color sources |
| `src/capture/studio/compositor.rs` | Layer fit, opacity, chroma key, opaque canvas compositing |
| `src/capture/studio/filters.rs` | Color and geometry filters over composed frames |
| `src/capture/studio/effects.rs` | Deterministic hardware-agnostic camera and microphone effects |
| `src/capture/studio/encoder.rs` | Encoder profile negotiation (`H.264`/`HEVC`/`AV1`, `NV12`/`P010`), encode receipts, packet scheduling |
| `src/capture/studio/stream.rs` | Adobe RTMP 1.0 / RTMPS (OS-native `TlsStream`), FLV v10.1, Enhanced RTMP v2 (`hvc1`/`av01` with AMF0 `fourCcList` & FourCC `videocodecid`), pure-Rust AAC-LC (`AacPcmStream`), SRT sender/listener, `ReconnectController`, `Endpoint` parser (`rtmp://`, `rtmps://`, `srt://`, `whip://`, `whips://`, HTTPS WHIP) |
| `src/capture/studio/whip.rs` | Pure-Rust **WHIP (RFC 9725)** WebRTC ingest: HTTP/HTTPS `POST`/`DELETE`, Jacobian NIST P-256 ECDHE/ECDSA + X.509v3, NIST SP 800-38D AES-128-GCM, RFC 6347/5764 DTLS 1.2 (`use_srtp`), RFC 3711 **SRTP + SRTCP** (`AES_128_CM_HMAC_SHA1_80`), RFC 5389/8445 STUN/ICE, **RFC 6184 H.264 / RFC 7798 HEVC / AOMedia AV1 OBU RTP**, full-band 48 kHz stereo **Opus (RFC 6716 CELT)** (`src/media_pipeline/opus_celt.rs`) with PCMU fallback, 512-packet **SRTP NACK** retransmission ring, and **RTCP PLI/FIR/REMB/TWCC** live congestion feedback |
| `src/capture/studio/sdi.rs` | SDI timecode, key and fill over probed devices |
| `src/capture/studio/recorder.rs` | Live capture host: dual-track OS audio capture, 5-stage `RestorationRack` + ITU-R BS.1770-4 K-weighted LUFS, hardware-accelerated multi-codec `EncodedStreamSink` (MF HW H.264/HEVC/AV1 MFT / Linux NVENC v12.0 → Vulkan Video → VA-API H.264+HEVC+AV1 → pure-Rust CABAC fallback), multi-destination simulcast (`stream.extra_endpoints`) with per-target `ResilientSink`, Audials-grade commercial ad auto-skip (`AdGateSink`) & automatic `.chapters.json` markers, **6-Track Multi-Track Replay Buffer** (`Program Mix`, `Microphone`, `VOD Clean`, `Desktop Audio`), Virtual Camera ring + Windows Virtual Camera COM (`vcam_win.rs` / `vcam_com.rs` / `disc_vcam_source.dll`) + Linux `v4l2loopback` |
| `src/stream_ingest.rs` | Pure-Rust Direct Stream Capture Engine (`--stream-ingest`, `[Stream URL]` GUI, Studio `NetworkStream`): HLS (RFC 8216 + AES-128-CBC + discontinuity episode auto-split + DRM refusal), MPEG-DASH (`<MPD>` + `<ContentProtection>` DRM refusal), RTSP/RTP (RFC 2326 + RFC 6184 H.264 FU-A/STAP-A + MPEG-TS), HTTP/UDP MPEG-TS (`TSC != 0` check + `DrmBlackFrameGuard`), and shared Movies/TV `media_organizer` filing |
| `src/capture/upscale.rs` | Shared stateful `LiveVsrUpscaler` wired into Basic, Studio, and Direct Capture (`src/capture.rs`) |
| `src/capture/engine.rs` | Unified handle driving Basic or Professional Studio sessions |

## OS Boundary (`crates/disc-os-ffi`)

All `unsafe` OS calls remain strictly inside `crates/disc-os-ffi`:
- **Windows Video, Virtual Camera COM & Audio**: `capture_win.rs` (Zero-Copy `WgcZeroCopyPipeline` D3D11 WGC → `Mp4SinkWriter` via `IMFDXGIDeviceManager` + DXGI / WASAPI Desktop Loopback + WASAPI Live Microphone), `media_mf.rs` (`D3d11BgraToVideoProcessor` + `MfLiveVideoEncoder` `open_codec` / `open_codec_d3d11` HW-first H.264 / HEVC 8&10-bit / AV1 MFT — live-verified at **151.1 fps @ 1080p** zero-copy GPU VRAM H.264, **145–226 fps** H.264, and **101–154 fps @ 1080p** HW AV1 on Qualcomm VPU), `vcam_win.rs` + `vcam_com.rs` + `crates/disc-vcam-source` (`disc_vcam_source.dll` pure-Rust `IClassFactory`/`IMFMediaSource`/`IMFMediaStream` reading BGRA from `Local\DiscLibraryVirtualCamera_v1` → BT.709 NV12 `IMFSample`, per-user `HKCU` registration, plus Windows 11 `mfsensorgroup.dll` `MFCreateVirtualCamera`).
- **Linux Video, GUI & Audio**: `wayland_pipewire.rs` (pure-Rust D-Bus 1.0 binary wire client + SASL `EXTERNAL` + `SCM_RIGHTS` FD passing for `org.freedesktop.portal.ScreenCast` + SPA Pod + dynamic `libpipewire-0.3.so.0`), `capture_devices.rs` (`LinuxDisplaySession` unifying Wayland PipeWire + `X11CaptureSession`), `platform_linux.rs` / `src/linux_platform.rs` (HiDPI scaling, `WM_CLASS`/`_NET_WM_NAME`, `PMinSize`, X11 mouse-wheel translation to `0x020A`), `audio_linux.rs` (runtime-loaded PipeWire/PulseAudio `libpulse-simple.so.0` `@DEFAULT_MONITOR@` & `@DEFAULT_SOURCE@` + ALSA `libasound.so.2` fallback with latency-bounded `AudioRingBuffer`), `vulkan_video.rs` (`VulkanVideoLiveEncoder` dynamic `libvulkan.so.1` `VK_KHR_video_encode_h264`/`h265`), `media_linux.rs` (`NvencLiveVideoEncoder` dynamic `libcuda.so.1` + `libnvidia-encode.so.1` NVENC v12.0 H.264/HEVC 8&10-bit/AV1 + `VaapiLiveVideoEncoder` dynamic `libva.so.2`/`libva-drm.so.2` H.264/HEVC/**AV1 `VAProfileAV1Profile0`** NV12 & P010).
- **Encrypted Network Transport**: `tls_http.rs` (`TlsStream` over Windows Schannel / Linux OpenSSL with SNI + System Root CA verification, plus HTTP response header parsing for RFC 9725 WHIP `Location` / `ETag` and HTTPS direct stream ingest).
- **Shared Bitstream Packing**: `h264_annexb.rs` (`LiveVideoCodec`, `H264AnnexBPacker` → `avcC`, `HevcAnnexBPacker` → `hvcC`, `Av1ObuPacker` → `av1C`, `LiveBitstreamPacker`, plus packed Annex-B H.264/HEVC VPS/SPS/PPS header builders for VA-API).

## Use the program camera

Choose the scene first, then enable **Virtual Camera** in Pro Studio. The camera can run on its own. During capture, Program uses the same composition as the monitor, including filters, overlays and transitions. The device worker takes the latest picture. Recording also feeds the in-process camera ring. Set its depth with the `vcam` action's `buffer_frames` field in `streaming_outputs`. The `stream.max_buffer_frames` ceiling applies unless zero or YOLO removes it.

The **Camera** row in Controls selects the feed. **Program** follows the live mix, **Preview** follows the next scene you cue, and **Pin preview** keeps the currently cued scene on camera while you work with other scenes. In a compact layout, use `output.virtual_camera_source` and `output.virtual_camera_scene` in Settings. To cue a source remotely, send `{"source":"preview","preview_scene":"Front"}` to `studio_camera`. To pin it, send `{"source":"scene","scene":"Front"}`. A missing preview file is reported on the camera. The recording continues while you repair the source.

For a machine installation, build the native provider with `cargo build --release --manifest-path crates/disc-vcam-source/Cargo.toml`. Install the matching `disc_vcam_source.dll` beside the executable in a trusted location readable by the camera service. Run `disc-library --vcam-register-machine` with installation privileges. Use `--vcam-status` to inspect registration and platform support. Once installed, an ordinary non-admin Studio process publishes the shared program feed through the cross-session rendezvous pipe (`\\.\pipe\DiscLibraryProgramCamera`) and a delete-on-close file-backed shared-memory buffer readable by the camera service without needing `SeCreateGlobalPrivilege`. An installer can undo the machine registration with `--vcam-unregister-machine`.

When Studio reports **Camera live**, choose **Studio Program** in the calling application. If activation fails, read `studio_camera` for the reason. The `ring_frames`, `ring_depth` and `ring_error` fields describe accepted pictures, current queue depth and any ring failure. The `ipc_frames` counter measures internal transfers. Only an active OS output advances `frames_published`. These counters cannot confirm that a particular caller is reading the device. Recording and streaming can continue while the camera is unavailable.

## Manage collections and profiles

Open **Scene Collections** in Operations or pass an operation object to `--scene-collections`. The `scene_collections` RPC accepts the same actions. Use `create`, `duplicate`, `rename`, `import`, `export` and `switch` for layouts. Prefix these actions with `profiles_` for profiles.

Switching a collection loads its saved active scene and associated profile, if present. To change just the output settings, use `{"action":"profiles_switch","profile":"Travel"}`. The collection document stays intact. Use `profiles_apply` with a collection to save an association.

## Connect a local controller

Enable `studio.remote_enabled` in the running Studio to control that session. The default is off. A headless session can also host the endpoint via `--serve`. For a separate standalone session, run `disc-library --studio-remote [port]`. The default port is `studio.remote_port` (4455). Pass port 0 on the command line to select a free port and read the URL from stdout.

The default limits are 24 simultaneous Studio connections and 65,536 bytes per command. Adjust `studio.remote_max_connections` and `studio.remote_max_command_bytes` in Settings, or pass `--max-connections` and `--max-command-bytes` to `--studio-remote`. Zero removes the corresponding limit. YOLO removes both. The `remote` section of `studio_status` reports the configured and effective limits. A null effective value means unlimited. At capacity the listener rejects new connections with HTTP 503 and keeps existing sessions running.

Use a native WebSocket client at `ws://127.0.0.1:4455/studio`. Send the upgrade header `Authorization: Bearer <token>` with the trimmed contents of the data directory's `server.key`. Keep that key private. Connections from outside loopback and requests with an Origin header are rejected. Send one UTF-8 JSON-RPC request per text message. Each request needs an id.

```jsonl
{"jsonrpc":"2.0","id":1,"method":"studio_status","params":{}}
{"jsonrpc":"2.0","id":2,"method":"scene_switch","params":{"scene":"Front","transition":"cut"}}
{"jsonrpc":"2.0","id":3,"method":"studio_camera","params":{"enabled":true}}
```

The paired command line uses `disc-library --studio CONNECTION_FILE METHOD [JSON]`. Both interfaces share the same recording, stream, scene and camera state when connected to the same process. Configure the stream destination before using its shortcut. An explicit `endpoint` parameter can select the destination for `stream_start`.

| Action | Method | Default shortcut |
| --- | --- | --- |
| Start and stop recording | `capture_start`, `capture_stop` | Ctrl+Shift+R, Ctrl+Shift+S |
| Start and stop streaming | `stream_start`, `stream_stop` | Ctrl+Shift+L, Ctrl+Shift+K |
| Next scene | `studio_hotkey` with `{"stroke":"Ctrl+Space"}` | Ctrl+Space |
| Read status | `studio_status` | Ctrl+Shift+I |

An explicit binding in the active hotkey profile takes precedence for that stroke. Focus policies still apply. Check the returned `result` or `error` for each request. Another connection can read status or cancel startup with `stream_stop` while a destination is connecting.

## Key `studio.json` Settings & UI Surfaces

- **Broadcast & Streaming**: `stream.extra_endpoints` (semicolon-separated RTMP/RTMPS/SRT/WHIP simulcast URLs), `stream.whip_bearer_token` (redacted everywhere), `stream.dynamic_bitrate`, `stream.audio_track`, `stream.vod_track_enabled`, `stream.vod_track_index`, `capture.auto_skip_ads`, `capture.auto_chapter_markers`.
- **Audio & Video**: `audio.restoration_preset` (`off`, `voice`, `broadcast`, `vinyl_tape`, `aggressive`), `video.filter_preset` (`none`, `cinema_warm`, `broadcast_crisp`, `noir`, `hdr_punch`, `vintage_film`), `video.overlay_lower_third` (`"Headline | Subtitle"`), `upscale.capture_live_vsr`, `upscale.capture_latency_budget_ms`.
- **Pro Studio UI (`src/ui_pro_workspace.rs`)**: Live VSR architecture badge in the Broadcast Pipeline deck, one-click Audio Restoration toggle in the Audio Mixer footer with live K-weighted LUFS readout, and 16-bit Filter Grade / Lower-Third / Ad Auto-Skip / Live VSR controls in the Edit & Color dock.

## Scene transitions

Standard starts with a 300 ms fade. In Professional, cue a scene in Preview, open **More…** beside the transition buttons, and choose **Global default** or **Cued scene**. The latter edits the destination only. **Default** on a scene row restores inheritance for that field. **Use global settings** clears that scene's overrides. **Automatic fade** restores the global fade and automatic timing. The same choices apply to recording, streaming and automatic scene rules.

For a local take, pass a JSON object to `--studio-transition`. For a running studio, send the same object to `studio_transition` or `scene_switch`. A take uses the global settings, then the destination's saved fields, then any one-time fields in the request. The last supplied value for each field wins. An invalid clip or transition point leaves Program on its current scene.

| Operation | Example request |
| --- | --- |
| Replace the destination settings with `--studio-transition-override` or `studio_transition_override` | `{"scene":"Closing","transition":"stinger","stinger_path":"C:/Media/end.avi","point_ms":425,"audio":"fade_out_in"}` |
| Inspect a frame without changing Program using `--studio-transition-frame` or `studio_transition_frame` | `{"from":"Camera","scene":"Closing","elapsed_ms":425}` |
| Take with a one-time wipe | `{"scene":"Camera","transition":"luma_wipe","luma_path":"C:/Media/gradient.png","invert":true,"softness_px":32,"duration_ms":600}` |
| Restore inheritance with the override command | `{"scene":"Closing","clear":true}` |

Frame inspection returns the canvas size, interleaved RGBA8 in `rgba_base64`, effective kind and duration, and outgoing and incoming gains from 0 to 65535. Omit `from` to use Program. Use `--settings-describe` to find the corresponding `video.transition_*` settings, their choices and their `scene_parameter` names. For example, `--settings-set video.transition_kind=slide` sets the global slide.

- Choose `cut`, `fade`, `fade_to_color`, `swipe`, `slide`, `luma_wipe` or `stinger`. Cut is immediate. Fade color accepts RRGGBB or RRGGBBAA. Direction is left, right, up or down. Luma accepts PNG, BMP or PPM, or uses a directional gradient when the path is empty. Zero softness gives a hard edge and −1 selects automatic softness.
- For `matte=embedded`, supply straight-alpha, uncompressed 32-bit BGRA AVI. For `side_by_side` or `top_bottom`, use equal halves in a video the built-in picture decoder can read. Put color on the left or top and a grayscale matte on the right or bottom. White is opaque. Automatic duration follows the clip's frame rate. A manual duration stretches the clip to fit. The point defaults to the midpoint (−1). Overlay fade times are measured from the start and back from the end.
- Stinger scene audio can switch at the point (`none`), fade down then up (`fade_out_in`), or mix across the clip (`crossfade`). Choose a linear, equal-power or smooth curve. Automatic fade-out ends at the transition point and automatic fade-in uses the remaining time. Shared sources, desktop audio and the microphone keep their normal fader levels. The clip supplies the picture and matte. Its own soundtrack is not added to the mix.
