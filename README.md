# Disc Library

Pure-Rust desktop and command-line media conversion, optical disc archival, audio extraction, internet radio/podcast recording, and live streaming capture software for Windows and Linux (`x86_64` and `aarch64`).

> **Architecture and development reference:** See **[BUILD_PLAN.md](BUILD_PLAN.md)** before making architectural changes.

## Capabilities

- **Optical Disc Archival & Recovery**: Native SCSI optical drive reading, DVD-Video and Blu-ray disc extraction with key database management, lossless MP4/MKV preservation with selectable subtitle tracks and preferred-language multi-track audio ordering, adaptive deinterlacing with mixed-cadence timing preservation, optical-flow missing-frame gap repair, and disc mastering/burning.
- **File & Audio Conversion**: In-process conversion across `.mp4`, `.m4v`, `.mov`, `.mkv`, `.m2ts`, `.ts`, `.mpg`, `.mpeg`, `.vob`, `.m2v`, `.avi`, `.wmv`, `.flac`, `.wav`, `.m4a`, `.ac3`, `.mp3`, `.ogg`, and `.srt`. Supports constant frame rate (CFR) cadence enforcement, 1-pass and 2-pass VBR with target and maximum bitrate ceilings, CBR, CQP, CRF, edit-ready All-Intra mezzanine output, lossless container-level A/V resynchronization with waveform cross-correlation auto-sync, EBU R128 loudness mastering, multi-stage audio restoration, and chapter-split album export.
- **Super-Resolution & Tape Restoration**: In-process multicore CPU and hardware-accelerated video enhancement and legacy analog tape restoration (interlaced field handling, chroma alignment, temporal denoising, dropout and hum cleanup) across disc, file conversion, and live capture paths.
- **Internet Radio & Podcast Recording (`--radio-podcast`)**: Searchable station directory with `.m3u`/`.m3u8`/`.pls` playlist import, live HTTP/HTTPS stream recording with interleaved metadata track splitting and tagging, radio wishlists, recurring scheduled recordings, and RSS 2.0 / Atom 1.0 podcast subscriptions with automatic episode downloading and verification.
- **Live Capture & Broadcast Studio**: Standard Mode (automated defaults with full tuning access) and Professional Mode (multi-pane studio workspace), both exposing sources, scenes, transitions, video/audio filters, multi-track audio mixing, hotkeys, replay buffers, output projectors, scene collections/profiles, crash-safe hybrid MP4 recording, virtual camera output, hardware H.264/HEVC/AV1 encoding with multicore CPU fallback, and native RTMP/RTMPS, SRT, WHIP/WHEP, HLS, MPEG-DASH, RTSP, and MPEG-TS stream protocols.
- **Native Desktop Interface & Headless Automation**: Native Windows GUI and native Linux X11/Wayland wire-protocol GUI (zero external UI toolkits), paired with full CLI parity and local JSON-RPC/MCP/ACP/A2A operation surfaces, measured Autopilot planning with explicit review/acceptance and reversible review-folder undo.

## Build & Verification

See **[Build.md](Build.md)** for Windows and Linux build, cross-compilation, and test commands.
