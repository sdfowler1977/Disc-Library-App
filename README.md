# Disc Library

Pure-Rust, zero-third-party-binary optical disc intake (DVD-Video & Blu-ray AACS/BD+), universal file & Hi-Res audio converter, unified multi-architecture AI video super-resolution (Hexagon NPU / DirectML / CUDA / CPU), and OBS/Audials-exceeding dual-mode live capture & broadcast studio engine for **Windows (ARM64 & x64)** and **Linux (x86_64 & ARM64)**.

> **Master Architecture, Completed Progress & Agent Handoff:** See **[BUILD_PLAN.md](BUILD_PLAN.md)** before making architectural changes or starting new features.

## Highlights

- **Optical Disc & Damaged-DVD Recovery**: Pure-Rust SCSI MMC 16× pipelined DVD extraction, Blu-ray AACS/BD+ decryption (`KEYDB.cfg` + volume ID), lossless MKV/MP4 preservation with PGS & selectable DVD VobSub (`mp4s`) subtitles, multi-track preferred-language audio (never defaults to commentary), adaptive progressive-aware BWDIF + zero-drift mixed-cadence `120,000 Hz` NTSC timing, pure-Rust bidirectional optical-flow AI missing-frame gap repair, automatic clean-title delivery to the Movies library, and lossless in-place MP4 title editing (`--set-title`).
- **Unified Multi-Architecture AI Super-Resolution (`--vsr-status`)**: One pure-Rust causal VSR runtime powering Disc, File Converter, Basic Capture, Pro Studio, and `disc-node` workers across `SRVGGNetCompact` (fused 34-layer FP16 QNN HTP / DirectML / CUDA PTX + Temporal Neural VSR @ ~49 fps on Snapdragon X Elite), `RecurrentMultiFrame` (`npu-sr` class), `DeformableMamba` (BasicVSR++/MambaVSR class), and `StreamingDiffusion` (FlashVSR/InfVSR/STAR 480p→4K class). Dynamic Windows ML QNN EP discovery picks up OS-installed `v73`/`v79`/`v81` runtimes automatically with zero bundled DLLs.
- **Universal File & Hi-Res Audio Converter (`--convert`)**: Bidirectional `.mp4`/`.mkv`/`.mov`/`.m2ts`/`.ts` conversion & AI upscaling with chapter preservation, pure-Rust RFC 9639 compressed lossless FLAC (16/24-bit), Hi-Res WAV, AAC-LC `.m4a`, `.ac3`, `.srt` export, chapter-split albums, EBU R128 mastering, and 5-stage `RestorationRack` audio cleanup.
- **Dual-Mode Live Capture, Direct Stream Ingest & Broadcast Studio**:
  - **Capture & Virtual Camera**: Windows **Zero-Copy D3D11 WGC → `ID3D11VideoProcessor` → HW MFT/SinkWriter** (`151.1 fps @ 1080p` zero-copy GPU VRAM H.264 on Snapdragon X Elite) + **Windows Virtual Camera** (`mfsensorgroup.dll` + shared-memory IPC); Linux native **Wayland PipeWire ScreenCast** (`xdg-desktop-portal` D-Bus + `libpipewire-0.3.so.0`) + X11 + `v4l2loopback`.
  - **Audio**: Windows WASAPI Desktop Loopback + Mic and Linux PipeWire/PulseAudio (`libpulse-simple.so.0`) + ALSA (`libasound.so.2`) live dual-track capture with streaming-safe 5-stage `RestorationRack` and ITU-R BS.1770-4 K-weighted LUFS metering.
  - **Live Hardware Multi-Codec Encoding**: Windows Media Foundation Hardware **H.264 / HEVC (8&10-bit) / AV1** MFT (`145–226 fps` H.264, `101–154 fps` HW AV1 @ 1080p on Snapdragon X Elite), Linux dynamic NVIDIA **NVENC v12.0** (H.264/HEVC/AV1), and Linux **VA-API** (`libva.so.2`/`libva-drm.so.2` H.264/HEVC) with automatic zero-drop pure-Rust parallel CABAC fallback.
  - **Broadcast Protocols & Direct Stream Ingest (`--stream-ingest`)**: OS-native TLS 1.2/1.3 (`TlsStream`), Adobe RTMP 1.0 / RTMPS / **Enhanced RTMP v2 (`hvc1` / `av01`)** + AAC-LC, SRT, pure-Rust **WHIP (RFC 9725)** WebRTC sub-second ingest with full-band 48 kHz stereo **Opus (RFC 6716 CELT)** + PCMU fallback, simultaneous multi-destination simulcast, and pure-Rust **Direct Stream Capture Engine** (**HLS** AES-128-CBC + discontinuity episode auto-split, **MPEG-DASH**, **RTSP/RTP**, **MPEG-TS** HTTP/UDP + DRM Black-Frame Guard + Movies/TV organizer).
  - **Smart Automation**: Live 16-bit broadcast filter grades, analytic motion-graphics lower-thirds, unified Live VSR, Audials-grade commercial ad auto-skip, and automatic chapter markers.

## Quick Build & Verification

See **[Build.md](Build.md)** for full Windows ARM64/x64 and Linux x86_64/ARM64 build, cross-check, and test instructions.
