# Dual-Mode Capture & Broadcast Studio Engine (Current SOTA)

Updated: 2026-12-24 (PR #21 – PR #40 merged on `master`).
See **[../BUILD_PLAN.md](../BUILD_PLAN.md)** for the full workspace build plan and agent handoff rules.

## Overview

One unified pure-Rust capture and broadcast engine with two operating modes—**Basic / Standard Mode** (automated, streamlined controls) and **Professional Studio Mode** (multi-scene broadcast studio with granular controls)—plus **Window / Direct Capture**, all sharing one stop path, one unified Live VSR upscaler, one hardware-accelerated encoding pipeline, and zero external binaries.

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
| `src/capture/studio/compositor.rs` | Live layer adapters, show and scene selection, still export and no-replace publication |
| `src/studio_compositor/surface.rs` | Shared floating-point surfaces, filter chains, transforms, alpha compositing and nested scenes |
| `src/capture/studio/filters.rs` | Color and geometry filters over composed frames |
| `src/capture/studio/effects.rs` | Deterministic hardware-agnostic camera and microphone effects |
| `src/capture/studio/encoder.rs` | Encoder profile negotiation (`H.264`/`HEVC`/`AV1`, `NV12`/`P010`), encode receipts, packet scheduling |
| `src/capture/studio/stream.rs` | RTMP 1.0 / RTMPS (OS-native `TlsStream`), FLV v10.1, Enhanced RTMP v2 (`hvc1`/`av01` with AMF0 `fourCcList` & FourCC `videocodecid`), pure-Rust AAC-LC (`AacPcmStream`), SRT sender/listener, `ReconnectController`, `Endpoint` parser (`rtmp://`, `rtmps://`, `srt://`, `whip://`, `whips://`, HTTPS WHIP) |
| `src/capture/studio/whip.rs` | Pure-Rust **WHIP (RFC 9725)** WebRTC ingest: HTTP/HTTPS `POST`/`DELETE`, Jacobian NIST P-256 ECDHE/ECDSA + X.509v3, NIST SP 800-38D AES-128-GCM, RFC 6347/5764 DTLS 1.2 (`use_srtp`), RFC 3711 **SRTP + SRTCP** (`AES_128_CM_HMAC_SHA1_80`), RFC 5389/8445 STUN/ICE, **RFC 6184 H.264 / RFC 7798 HEVC / AOMedia AV1 OBU RTP**, full-band 48 kHz stereo **Opus (RFC 6716 CELT)** (`src/media_pipeline/opus_celt.rs`) with PCMU fallback, 512-packet **SRTP NACK** retransmission ring, and **RTCP PLI/FIR/REMB/TWCC** live congestion feedback |
| `src/capture/studio/sdi.rs` | SDI timecode, key and fill over probed devices |
| `src/capture/studio/recorder.rs` | Live capture host: dual-track OS audio capture, 5-stage `RestorationRack` + ITU-R BS.1770-4 K-weighted LUFS, hardware-accelerated multi-codec `EncodedStreamSink` (MF HW H.264/HEVC/AV1 MFT / Linux NVENC v12.0 → Vulkan Video → VA-API H.264+HEVC+AV1 → pure-Rust CABAC fallback), multi-destination simulcast (`stream.extra_endpoints`) with per-target `ResilientSink`, automated commercial ad auto-skip (`AdGateSink`) & automatic `.chapters.json` markers, **6-Track Multi-Track Replay Buffer** (`Program Mix`, `Microphone`, `VOD Clean`, `Desktop Audio`), Virtual Camera ring + Windows Virtual Camera COM (`vcam_win.rs` / `vcam_com.rs` / `disc_vcam_source.dll`) + Linux `v4l2loopback` |
| `src/stream_ingest.rs` | Pure-Rust Direct Stream Capture Engine (`--stream-ingest`, `[Stream URL]` GUI, Studio `NetworkStream`): HLS (RFC 8216 + AES-128-CBC + discontinuity episode auto-split + DRM refusal), MPEG-DASH (`<MPD>` + `<ContentProtection>` DRM refusal), RTSP/RTP (RFC 2326 + RFC 6184 H.264 FU-A/STAP-A + MPEG-TS), HTTP/UDP MPEG-TS (`TSC != 0` check + `DrmBlackFrameGuard`), and shared Movies/TV `media_organizer` filing |
| `src/capture/upscale.rs` | Shared stateful `LiveVsrUpscaler` wired into Basic, Studio, and Direct Capture (`src/capture.rs`) |
| `src/capture/engine.rs` | Unified handle driving Basic or Professional Studio sessions |

## Studio compositor

In **Operations → Studio compositor**, choose **Status** to find the live scene store. Choose **Render** to select a show, a scene and a new output path. The last render fields stay in the form when switching actions. Status ignores them. The same operations are available through the command line and the `studio_compositor` tool.

```sh
disc-library --studio-compositor status
disc-library --studio-compositor render '{"show_file":"show.json","output":"card.png","transparent":true,"bit_depth":16}'
```

To try the command, save the following live scene set as `show.json`. A saved `capture-scenes` file uses the same structure. The active scene supplies its canvas unless you request a different final width or height.

```json
{
  "active": 0,
  "scenes": [{
    "name": "Program", "width": 640, "height": 360,
    "layers": [{
      "name": "Card", "source": {"kind": "color", "id": "#e07028"},
      "opacity": 0.75, "rotation": 15, "blend_mode": "normal", "filters": []
    }]
  }]
}
```

The other supported show format, `scene-collection`, stores `format`, `name`, `profiles` and `scenes`. Its scenes have unique IDs and ordered `sources`, including references to nested scenes. It defaults to the first scene and a 1920 × 1080 canvas. Use `scene` to select an unambiguous name or show scene ID. The tool `layer_style` edits a named live layer's opacity, rotation, blend mode or ordered filters. An empty filter array clears the chain.

Provide one of `show_file` and `show` (an inline object or JSON text). Optional `sources_file` or inline `sources` maps source IDs to objects such as `{"image":"plate.png"}` or `{"color":"#e07028ff"}`. Source images accept binary P6 PPM (8 or 16 bit), PNG (8 or 16 bit with full channel precision), and uncompressed 24/32-bit BMP. Hex RGB and RGBA accept two or four digits per channel. Explicit inputs override saved render preferences, including a saved file when an inline object is supplied. Tool calls accept direct fields or an `input` envelope.

The result identifies missing visible sources, including nested sources and every preview or multiview panel, in `sources_without_frames`. When that list is nonempty, `partial` is true. Check it before using an export as a finished picture. Hidden and fully transparent layers do not require frames.

The Settings panel, CLI, RPC and MCP expose `studio.image_budget_bytes`, `studio.png_chunk_limit` and `video.fps_limit`. Zero leaves each limit unset. A positive value sets a per-image decoded byte budget, a per-PNG chunk count or a maximum rational frame rate. For example, `disc-library --settings-set video.fps_limit=480` permits rates through 480 fps. Standard and Performance modes also enforce the active memory budget. YOLO ignores all three optional limits. Invalid formats, arithmetic overflow and allocation failures still stop the affected export.

PNG accepts transparency. PNG and PPM accept 8 or 16 bits per channel. BMP and JPEG use 8 bits. MP4 and QuickTime MOV exports support single-frame and multi-frame constant frame rate (`cfr`, rational `fps_num`/`fps_den`), `h264`, edit-ready intraframe mezzanine `h264_intra` and `hevc_intra`, real VBR 1-pass and 2-pass with target (`bitrate_kbps`) and peak (`max_bitrate_kbps`) limits, CBR, CQP, CRF, lossless, colourimetry (`bt709`, `bt601`, `bt2020_pq`, `bt2020_hlg`), multi-track AAC audio (`audio_source` / `audio_tracks`), and lossless or GCC-PHAT reference audio resynchronization (`audio_resync`). Scene transitions (`cut`, `fade`, `swipe`, `slide`, `luma_wipe`) and `program`, `studio_mode`, and `multiview` layouts render on the same floating-point surface pipeline. Live scene composition preserves 16-bit RGBA precision end-to-end into 10-bit P010 hardware encoders. CPU workers are bounded across concurrent threads and processes, and eligible spatial kernels dispatch to verified GPU/NPU accelerators by default with measured execution and fallback receipts (`compute`). JPEG dimensions must fit 16 bits and MP4/MOV requires even extents from 16 through 65534 pixels. The compositor refuses existing destinations, including aliases of input media. Choose a fresh path for each take. To cancel an operation, name a currently absent `cancel_file` and create it to request cancellation. A cancellation or memory refusal leaves the destination unpublished. Standard and Performance enforce the active memory policy. YOLO lifts software limits while retaining allocation checks and format constraints.

## OS Boundary (`crates/disc-os-ffi`)

All `unsafe` OS calls remain strictly inside `crates/disc-os-ffi`:
- **Windows Video, Virtual Camera COM & Audio**: `capture_win.rs` (Zero-Copy `WgcZeroCopyPipeline` D3D11 WGC → `Mp4SinkWriter` via `IMFDXGIDeviceManager` + DXGI / WASAPI Desktop Loopback + WASAPI Live Microphone), `media_mf.rs` (`D3d11BgraToVideoProcessor` + `MfLiveVideoEncoder` `open_codec` / `open_codec_d3d11` HW-first H.264 / HEVC 8&10-bit / AV1 MFT — live-verified at **151.1 fps @ 1080p** zero-copy GPU VRAM H.264, **145–226 fps** H.264, and **101–154 fps @ 1080p** HW AV1 on Qualcomm VPU), `vcam_win.rs` + `vcam_com.rs` + `crates/disc-vcam-source` (`disc_vcam_source.dll` pure-Rust `IClassFactory`/`IMFMediaSource`/`IMFMediaStream` reading BGRA from `Local\DiscLibraryVirtualCamera_v1` → BT.709 NV12 `IMFSample`, per-user `HKCU` registration, plus Windows 11 `mfsensorgroup.dll` `MFCreateVirtualCamera`).
- **Linux Video, GUI & Audio**: `wayland_pipewire.rs` (pure-Rust D-Bus 1.0 binary wire client + SASL `EXTERNAL` + `SCM_RIGHTS` FD passing for `org.freedesktop.portal.ScreenCast` + SPA Pod + dynamic `libpipewire-0.3.so.0`), `capture_devices.rs` (`LinuxDisplaySession` unifying Wayland PipeWire + `X11CaptureSession`), `platform_linux.rs` / `src/linux_platform.rs` (HiDPI scaling, `WM_CLASS`/`_NET_WM_NAME`, `PMinSize`, X11 mouse-wheel translation to `0x020A`), `audio_linux.rs` (runtime-loaded PipeWire/PulseAudio `libpulse-simple.so.0` `@DEFAULT_MONITOR@` & `@DEFAULT_SOURCE@` + ALSA `libasound.so.2` fallback with latency-bounded `AudioRingBuffer`), `vulkan_video.rs` (`VulkanVideoLiveEncoder` dynamic `libvulkan.so.1` `VK_KHR_video_encode_h264`/`h265`), `media_linux.rs` (`NvencLiveVideoEncoder` dynamic `libcuda.so.1` + `libnvidia-encode.so.1` NVENC v12.0 H.264/HEVC 8&10-bit/AV1 + `VaapiLiveVideoEncoder` dynamic `libva.so.2`/`libva-drm.so.2` H.264/HEVC/**AV1 `VAProfileAV1Profile0`** NV12 & P010).
- **Encrypted Network Transport**: `tls_http.rs` (`TlsStream` over Windows Schannel / Linux OpenSSL with SNI + System Root CA verification, plus HTTP response header parsing for RFC 9725 WHIP `Location` / `ETag` and HTTPS direct stream ingest).
- **Shared Bitstream Packing**: `h264_annexb.rs` (`LiveVideoCodec`, `H264AnnexBPacker` → `avcC`, `HevcAnnexBPacker` → `hvcC`, `Av1ObuPacker` → `av1C`, `LiveBitstreamPacker`, plus packed Annex-B H.264/HEVC VPS/SPS/PPS header builders for VA-API).

## Key `studio.json` Settings & UI Surfaces

- **Broadcast & Streaming**: `stream.extra_endpoints` (semicolon-separated RTMP/RTMPS/SRT/WHIP simulcast URLs), `stream.whip_bearer_token` (redacted everywhere), `stream.dynamic_bitrate`, `stream.audio_track`, `stream.vod_track_enabled`, `stream.vod_track_index`, `capture.auto_skip_ads`, `capture.auto_chapter_markers`.
- **Audio & Video**: `audio.restoration_preset` (`off`, `voice`, `broadcast`, `vinyl_tape`, `aggressive`), `video.filter_preset` (`none`, `cinema_warm`, `broadcast_crisp`, `noir`, `hdr_punch`, `vintage_film`), `video.overlay_lower_third` (`"Headline | Subtitle"`), `upscale.capture_live_vsr`, `upscale.capture_latency_budget_ms`.
- **Pro Studio UI (`src/ui_pro_workspace.rs`)**: Live VSR architecture badge in the Broadcast Pipeline deck, one-click Audio Restoration toggle in the Audio Mixer footer with live K-weighted LUFS readout, and 16-bit Filter Grade / Lower-Third / Ad Auto-Skip / Live VSR controls in the Edit & Color dock.
