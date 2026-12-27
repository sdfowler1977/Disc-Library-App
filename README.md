# Disc Library

Pure-Rust, zero-third-party-binary optical disc intake (DVD-Video & Blu-ray AACS/BD+), universal file & Hi-Res audio converter, unified multi-architecture AI video super-resolution (Hexagon NPU / DirectML / CUDA / CPU), and OBS/Audials-exceeding dual-mode live capture & broadcast studio engine for **Windows (ARM64 & x64)** and **Linux (x86_64 & ARM64)**.

> **Master Architecture, Completed Progress & Agent Handoff:** See **[BUILD_PLAN.md](BUILD_PLAN.md)** before making architectural changes or starting new features.

## Highlights

- **Optical Disc & Damaged-DVD Recovery**: Pure-Rust SCSI MMC 16× pipelined DVD extraction, Blu-ray AACS/BD+ decryption (`KEYDB.cfg` Manager UI + `--aacs-status`/`--aacs-import` + volume ID), lossless MKV/MP4 preservation with PGS & selectable DVD VobSub (`mp4s`) subtitles, multi-track preferred-language audio (never defaults to commentary), adaptive progressive-aware BWDIF + zero-drift mixed-cadence `120,000 Hz` NTSC timing, pure-Rust bidirectional optical-flow AI missing-frame gap repair, automatic clean-title delivery to the Movies library, and lossless in-place MP4 title editing (`--set-title`).
- **Unified Multi-Architecture AI Super-Resolution (`--vsr-status`)**: One pure-Rust causal VSR runtime powering Disc, File Converter, Basic Capture, Pro Studio, and `disc-node` workers across `SRVGGNetCompact` (fused 34-layer FP16 QNN HTP / DirectML / CUDA PTX + Temporal Neural VSR @ ~49 fps on Snapdragon X Elite), `RecurrentMultiFrame` (`npu-sr` class), `DeformableMamba` (BasicVSR++/MambaVSR class), and `StreamingDiffusion` (FlashVSR/InfVSR/STAR 480p→4K class). Dynamic Windows ML QNN EP discovery picks up OS-installed `v73`/`v79`/`v81` runtimes automatically with zero bundled DLLs.
- **Universal File & Hi-Res Audio Converter (`--convert`)**: Bidirectional `.mp4`/`.mkv`/`.mov`/`.m2ts`/`.ts` conversion & AI upscaling with chapter preservation, pure-Rust RFC 9639 compressed lossless FLAC (16/24-bit), Hi-Res WAV, AAC-LC `.m4a`, `.ac3`, `.srt` export, chapter-split albums, EBU R128 mastering, and 5-stage `RestorationRack` audio cleanup.
- **Dual-Mode Live Capture, Direct Stream Ingest & Broadcast Studio**:
  - **[Application audio](docs/application_audio.md)** records selected processes or windows to separate files or labeled Studio tracks with independent program, stream, VOD and isolated routing.
  - **Capture & Virtual Camera**: Windows **Zero-Copy D3D11 WGC → `ID3D11VideoProcessor` → HW MFT/SinkWriter** (`151.1 fps @ 1080p` zero-copy GPU VRAM H.264 on Snapdragon X Elite) + **Windows Virtual Camera In-Process COM `IMFMediaSource` DLL (`disc_vcam_source.dll` + `--vcam-register`/`--vcam-status`)**; Linux native **Wayland PipeWire ScreenCast** (`xdg-desktop-portal` D-Bus + `libpipewire-0.3.so.0`) + X11 + `v4l2loopback` + HiDPI GTK3/Cairo GUI parity with cross-platform mouse-wheel scrolling.
  - **Audio & Multi-Track Replay**: Windows WASAPI Desktop Loopback + Mic and Linux PipeWire/PulseAudio (`libpulse-simple.so.0`) + ALSA (`libasound.so.2`) live dual-track capture with streaming-safe 5-stage `RestorationRack`, ITU-R BS.1770-4 K-weighted LUFS metering, and **Multi-Track Studio Replay Buffer** (`Program Mix`, `Microphone`, `VOD Clean`, `Desktop Audio` saved in one selectable ISO BMFF MP4).
  - **Live Hardware Multi-Codec Encoding**: Windows Media Foundation Hardware **H.264 / HEVC (8&10-bit) / AV1** MFT (`145–226 fps` H.264, `101–154 fps` HW AV1 @ 1080p on Snapdragon X Elite), Linux dynamic NVIDIA **NVENC v12.0** (H.264/HEVC/AV1), **Linux Vulkan Video (`VK_KHR_video_encode_h264`/`h265`)**, and **Linux VA-API** (`libva.so.2`/`libva-drm.so.2` H.264/HEVC/AV1) with automatic zero-drop pure-Rust parallel CABAC fallback.
  - **Broadcast Protocols & Direct Stream Ingest (`--stream-ingest` + Desktop GUI + Studio Network Source)**: OS-native TLS 1.2/1.3 (`TlsStream`), Adobe RTMP 1.0 / RTMPS / **Enhanced RTMP v2 (`hvc1` / `av01`)** + AAC-LC, SRT, pure-Rust **WHIP (RFC 9725)** WebRTC sub-second ingest with **H.264 / HEVC (RFC 7798) / AV1 OBU RTP**, full-band 48 kHz stereo **Opus (RFC 6716 CELT)** + PCMU fallback, **RFC 3711 SRTCP** + **RTCP NACK/PLI/FIR/REMB/TWCC** live congestion control, simultaneous multi-destination simulcast, and pure-Rust **Direct Stream Capture Engine** (**HLS** AES-128-CBC + discontinuity episode auto-split, **MPEG-DASH**, **RTSP/RTP**, **MPEG-TS** HTTP/UDP + DRM Black-Frame Guard + Movies/TV organizer) wired into the `[Stream URL]` GUI and Studio `SourceKind::NetworkStream`.
  - **Hardware Verification & Packaging**: Built-in pure-Rust **`--hw-verify`** live hardware matrix & micro-benchmark harness, turnkey **QNAP QTS/QuTS hero QPKG** (`packaging/qnap/`), and modernized **Linux x86_64 & aarch64 (DGX Spark / dual-RTX)** systemd packaging (`packaging/linux/`, `Install Linux.sh`).

## Remove commercial breaks or mark chapters

Choose **Operations → Ad breaks & chapters**. In Standard, choose a finished recording and run **Auto cut**. The app saves a separate `name.clean.ext` and an adjacent `.chapters.json` file. Existing files are never overwritten. Enable `capture.clean_copy` to request the same edit when a Studio capture stops. This is independent of live recording pause.

In Professional, use **Analyze** to inspect the evidence for each break. Quiet or black intervals alone create chapter points. A change in sound, picture, logo or repeated material must also support removal. Music, station IDs and scene transitions can resemble ads. Use **Export → Cuts** to adjust, remove or add intervals and **Markers** to name chapters. **Chapters** exports just the marker file on the original timeline.

The command line and the `ad_breaks` RPC method use the same parameters. For RPC, put the action in the request object. The default is `analyze`.

```sh
disc-library --ad-breaks analyze '{"source":"episode.wav","silence_db":-50}'
disc-library --ad-breaks auto '{"source":"recording.mp4"}'
disc-library --ad-breaks export '{"source":"episode.wav","cuts":[{"start_ms":9000,"end_ms":24000}],"markers":[{"at_ms":26000,"label":"Interview"}]}'
disc-library --ad-breaks chapters '{"source":"capture.ts"}'
```

Times are source milliseconds. Each cut includes its start and excludes its end. For `export`, supplying `cuts` replaces all proposals. An empty array keeps everything. A marker inside a removal is an error. The response separates `proposed_cuts` from actual sample-aligned `cuts` and reports markers on the delivered timeline. Use `--settings-describe` for ranges and defaults or `--settings-set ad_breaks.score=80` to require stronger evidence. Explicit request values take priority.

Wave and native tape exports preserve retained sample words or picture planes. Finalized single-angle MP4, MOV and audio-only M4A files with supported audio, video and subtitle tracks use sample copying with adjusted edit lists and trimmed subtitles. If there is no safe sync point within `snap_ms`, adjust the interval or export chapters. Other decodable audio becomes float WAV. MPEG-2 program and elementary video use lossless FFV1 in Matroska. Other decoded video uses uncompressed RGB in Matroska and preserves trimmed Matroska/transport subtitle tracks; uncompressed video can require substantial memory and disk space. Keep the original for archival metadata. The sidecar holds the full chapter list even when a container cannot embed every marker.

## Photo slideshow movies

In **Operations → Photo slideshow**, choose a folder or add photos to a list in
playback order. Choose where to save the movie and optionally select a soundtrack.
**Fill** covers the frame by cropping edges. **Fit** shows the full photo with a
matte where needed. Auto uses four seconds per photo, gentle motion, a 750 ms
crossfade and 30 frames per second. The first photo sets the canvas orientation.
The long edge starts at 1920 pixels and grows to accommodate larger photos.

```text
disc-library --photo-slideshow "D:\Pictures\Trip" "D:\Movies\Trip.mp4" --soundtrack "D:\Music\Trip.wav"
```

Folders use case-insensitive filename order, with the original name breaking ties.
The reader accepts baseline grayscale or YCbCr JPEG, PNG, uncompressed 24/32-bit BMP
and binary PPM. PNG and PPM retain up to 16 bits per channel during composition.
The export repeats short soundtracks and trims long ones to the movie clock.
Choose a file with one audio track. Unreadable audio stops that export.
An existing destination stays untouched.

**Professional** exposes the same automatic choices plus timing, motion, framing,
size, rate, encoding and sound fades. The CLI also accepts a JSON object, shared
with the `photo_slideshow` RPC method and tool. For example, use the following
object with `--photo-slideshow` to export a 10-bit 4:2:2 editing copy.

```json
{
  "images": ["arrival.jpg", {"path":"view.png", "duration_ms":6000}, "home.ppm"],
  "output": "trip.mov", "soundtrack": "trip.flac",
  "duration_ms": 4000, "transition": "crossfade", "transition_ms": 750,
  "fit": "fill", "motion": "manual", "zoom_start": 100, "zoom_end": 112,
  "pan_x": 40, "pan_y": -20, "width": 1920, "height": 1080,
  "fps": 30000, "denominator": 1001, "codec": "prores", "container": "mov",
  "fade_in_ms": 250, "fade_out_ms": 1000
}
```

Use `folder` instead of `images` for a directory. Each photo's time includes its
outgoing transition. The engine rounds cumulative times to frame boundaries and
keeps at least one unblended frame per photo. Transitions are `crossfade`, `cut`,
`wipe`, `slide` or `dip`. Motion can be `gentle`, `still` or `manual`. Manual zoom
uses percentages from 100 upward. Signed pan values from −100 to 100 control travel
within the available image margins. Set both dimensions to zero for automatic
sizing or choose even pixel dimensions of at least 16. The frame rate is
`fps / denominator`. Automatic encoding uses H.264 in MP4 and ProRes 422 HQ in MOV.
MOV also accepts `h264`. Use `--settings-describe` to inspect the `slideshow.*`
defaults and `--settings-set slideshow.duration_ms=5000` to change the hold time.
Explicit request fields take priority over saved preferences.

## Quick Build & Verification

See **[Build.md](Build.md)** for full Windows ARM64/x64 and Linux x86_64/ARM64 build, cross-check, and test instructions.
