# Dual-Mode Capture & Broadcast Studio Engine (Current SOTA)

Updated: 2026-12-24 (PR #21 – PR #33 merged on `master`).
See **[../BUILD_PLAN.md](../BUILD_PLAN.md)** for the full workspace build plan and agent handoff rules.

## Overview

One unified pure-Rust capture and broadcast engine with two operating modes—**Basic / Standard Mode** (automated, streamlined controls, full SOTA quality) and **Professional Studio Mode** (full OBS-exceeding multi-scene broadcast studio with granular controls)—plus **Window / Direct Capture**, all sharing one stop path, one unified Live VSR upscaler, one hardware-accelerated encoding pipeline, and zero external binaries.

## Engine Module Map

| Module | Ownership |
| --- | --- |
| `src/capture/studio.rs` | `StudioSession`: scenes, sources, 16-bit `video_filters` grades, cached 16-bit `motion_graphics` lower-thirds, unified `LiveVsrUpscaler`, camera/mic effects, packet scheduler |
| `src/capture/studio/scene.rs` | Scene ordering, transitions, activation, persistence |
| `src/capture/studio/sources.rs` | Display, window, camera, media file, SRT listener, SDI, and color sources |
| `src/capture/studio/compositor.rs` | Layer fit, opacity, chroma key, opaque canvas compositing |
| `src/capture/studio/filters.rs` | Color and geometry filters over composed frames |
| `src/capture/studio/effects.rs` | Deterministic hardware-agnostic camera and microphone effects |
| `src/capture/studio/encoder.rs` | Encoder profile negotiation (`H.264`/`HEVC`/`AV1`, `NV12`/`P010`), encode receipts, packet scheduling |
| `src/capture/studio/stream.rs` | Adobe RTMP 1.0 / RTMPS (OS-native `TlsStream`), FLV v10.1, Enhanced RTMP v2 (`hvc1`/`av01` with AMF0 `fourCcList` & FourCC `videocodecid`), pure-Rust AAC-LC (`AacPcmStream`), SRT sender/listener, `ReconnectController`, `Endpoint` parser (`rtmp://`, `rtmps://`, `srt://`, `whip://`, `whips://`, HTTPS WHIP) |
| `src/capture/studio/whip.rs` | Pure-Rust **WHIP (RFC 9725)** WebRTC ingest: HTTP/HTTPS `POST`/`DELETE`, Jacobian NIST P-256 ECDHE/ECDSA + X.509v3, NIST SP 800-38D AES-128-GCM, RFC 6347/5764 DTLS 1.2 (`use_srtp`), RFC 3711 SRTP (`AES_128_CM_HMAC_SHA1_80`), RFC 5389/8445 STUN/ICE, RFC 6184 H.264 RTP (STAP-A + FU-A), full-band 48 kHz stereo **Opus (RFC 6716 CELT)** (`src/media_pipeline/opus_celt.rs`) with G.711 μ-law (`PCMU`) fallback |
| `src/capture/studio/sdi.rs` | SDI timecode, key and fill over probed devices |
| `src/capture/studio/recorder.rs` | Live capture host: dual-track OS audio capture, 5-stage `RestorationRack` + ITU-R BS.1770-4 K-weighted LUFS, hardware-accelerated multi-codec `EncodedStreamSink` (MF HW H.264/HEVC/AV1 MFT / Linux NVENC v12.0 / Linux VA-API H.264+HEVC / pure-Rust CABAC fallback), multi-destination simulcast (`stream.extra_endpoints`) with per-target `ResilientSink`, Audials-grade commercial ad auto-skip (`AdGateSink`) & automatic `.chapters.json` markers, Replay Buffer, Virtual Camera ring + Windows Virtual Camera (`vcam_win.rs`) + Linux `v4l2loopback` |
| `src/stream_ingest.rs` | Pure-Rust Direct Stream Capture Engine (`--stream-ingest`): HLS (RFC 8216 + AES-128-CBC + discontinuity episode auto-split + DRM refusal), MPEG-DASH (`<MPD>` + `<ContentProtection>` DRM refusal), RTSP/RTP (RFC 2326 + RFC 6184 H.264 FU-A/STAP-A + MPEG-TS), HTTP/UDP MPEG-TS (`TSC != 0` check + `DrmBlackFrameGuard`), and shared Movies/TV `media_organizer` filing |
| `src/capture/upscale.rs` | Shared stateful `LiveVsrUpscaler` wired into Basic, Studio, and Direct Capture (`src/capture.rs`) |
| `src/capture/engine.rs` | Unified handle driving Basic or Professional Studio sessions |

## OS Boundary (`crates/disc-os-ffi`)

All `unsafe` OS calls remain strictly inside `crates/disc-os-ffi`:
- **Windows Video, Virtual Camera & Audio**: `capture_win.rs` (Zero-Copy `WgcZeroCopyPipeline` D3D11 WGC → `Mp4SinkWriter` via `IMFDXGIDeviceManager` + DXGI / WASAPI Desktop Loopback + WASAPI Live Microphone), `media_mf.rs` (`D3d11BgraToVideoProcessor` + `MfLiveVideoEncoder` `open_codec` / `open_codec_d3d11` HW-first H.264 / HEVC 8&10-bit / AV1 MFT — live-verified at **151.1 fps @ 1080p** zero-copy GPU VRAM H.264, **145–226 fps** H.264, and **101–154 fps @ 1080p** HW AV1 on Qualcomm VPU), `vcam_win.rs` (64-byte `VcamSharedHeader` double-buffered Win32 shared-memory IPC `Local\DiscLibraryVirtualCamera_v1` + `WindowsVirtualCameraReader` + Windows 11 `mfsensorgroup.dll` `MFIsVirtualCameraTypeSupported` / `MFCreateVirtualCamera`).
- **Linux Video & Audio**: `wayland_pipewire.rs` (pure-Rust D-Bus 1.0 binary wire client + SASL `EXTERNAL` + `SCM_RIGHTS` FD passing for `org.freedesktop.portal.ScreenCast` + SPA Pod + dynamic `libpipewire-0.3.so.0`), `capture_devices.rs` (`LinuxDisplaySession` unifying Wayland PipeWire + `X11CaptureSession`), `audio_linux.rs` (runtime-loaded PipeWire/PulseAudio `libpulse-simple.so.0` `@DEFAULT_MONITOR@` & `@DEFAULT_SOURCE@` + ALSA `libasound.so.2` fallback with latency-bounded `AudioRingBuffer`), `media_linux.rs` (`NvencLiveVideoEncoder` dynamic `libcuda.so.1` + `libnvidia-encode.so.1` NVENC v12.0 H.264/HEVC 8&10-bit/AV1 + `VaapiLiveVideoEncoder` dynamic `libva.so.2`/`libva-drm.so.2` H.264/HEVC + Vulkan Video discovery).
- **Encrypted Network Transport**: `tls_http.rs` (`TlsStream` over Windows Schannel / Linux OpenSSL with SNI + System Root CA verification, plus HTTP response header parsing for RFC 9725 WHIP `Location` / `ETag` and HTTPS direct stream ingest).
- **Shared Bitstream Packing**: `h264_annexb.rs` (`LiveVideoCodec`, `H264AnnexBPacker` → `avcC`, `HevcAnnexBPacker` → `hvcC`, `Av1ObuPacker` → `av1C`, `LiveBitstreamPacker`, plus packed Annex-B H.264/HEVC VPS/SPS/PPS header builders for VA-API).

## Key `studio.json` Settings & UI Surfaces

- **Broadcast & Streaming**: `stream.extra_endpoints` (semicolon-separated RTMP/RTMPS/SRT/WHIP simulcast URLs), `stream.whip_bearer_token` (redacted everywhere), `stream.dynamic_bitrate`, `stream.audio_track`, `stream.vod_track_enabled`, `stream.vod_track_index`, `capture.auto_skip_ads`, `capture.auto_chapter_markers`.
- **Audio & Video**: `audio.restoration_preset` (`off`, `voice`, `broadcast`, `vinyl_tape`, `aggressive`), `video.filter_preset` (`none`, `cinema_warm`, `broadcast_crisp`, `noir`, `hdr_punch`, `vintage_film`), `video.overlay_lower_third` (`"Headline | Subtitle"`), `upscale.capture_live_vsr`, `upscale.capture_latency_budget_ms`.
- **Pro Studio UI (`src/ui_pro_workspace.rs`)**: Live VSR architecture badge in the Broadcast Pipeline deck, one-click Audio Restoration toggle in the Audio Mixer footer with live K-weighted LUFS readout, and 16-bit Filter Grade / Lower-Third / Ad Auto-Skip / Live VSR controls in the Edit & Color dock.
