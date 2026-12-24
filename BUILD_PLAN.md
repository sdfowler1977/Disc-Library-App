# Disc Library — Canonical State-of-the-Art Master Build Plan & Agent Handoff

> **READ THIS FIRST (FOR ALL AGENTS: GROK, DEEPSEEK, MINIMAX, CLAUDE, GEMINI):**
> This file is the **single source of truth** for the current State-of-the-Art (SOTA) architecture, completed implementation progress, non-negotiable engineering rules, and remaining next-wave backlog in `sdfowler1977/Disc-Library-App`.
>
> **DO NOT REVERT, DOWNGRADE, OR RE-IMPLEMENT COMPLETED PRs (#1–#33).** Every item marked **[DONE]** below is implemented in pure Rust, verified by automated tests and/or live hardware benchmarks, and merged on `master`. Only replace a completed subsystem if replacing it with a strictly higher-quality, faster, or more standards-compliant pure-Rust SOTA upgrade.

---

## 1. Non-Negotiable Engineering Rules ("R Rules")

1. **100% Pure-Rust White-Room Engine — Zero Third-Party Runtime Binaries or Downloads**:
   - **Never** spawn, bundle, require, or download `ffmpeg`, `ffprobe`, `vlc`/`libvlc`, `obs`, `yt-dlp`, `python`/`python3`, `mp4box`, `mkvmerge`, or static third-party QNN/SDK DLL sets.
   - All `unsafe` FFI code is strictly isolated inside `crates/disc-os-ffi`. Product code under `src/` must contain **zero `unsafe` blocks**.
   - OS-native hardware/driver APIs loaded dynamically or via system ABI are explicitly sanctioned inside `crates/disc-os-ffi`: Windows ML QNN EP (`QnnHtp.dll` dynamically discovered from OS AppModel packages), DirectML/D3D12/DXCore, Windows Media Foundation (`mfplat.dll`, `mfsensorgroup.dll`), D3D11 Video Processor / DXGI / WGC / WASAPI, Windows Schannel/WinHTTP, Linux CUDA (`libcuda.so.1`), Linux NVENC (`libnvidia-encode.so.1`), VA-API (`libva.so.2` / `libva-drm.so.2`), Vulkan Video (`libvulkan.so.1`), Wayland PipeWire (`libpipewire-0.3.so.0` + `xdg-desktop-portal` D-Bus), PipeWire/PulseAudio (`libpulse-simple.so.0`), ALSA (`libasound.so.2`), X11/GTK3/Cairo/Pango, and system OpenSSL (`libssl`).
2. **Quality First, Speed Second — Never Lower Standards or Remove Features**:
   - **OBS Studio** and **Audials One** are the **minimum feature floor**, never the ceiling.
   - Standard/Basic Mode is **not** lower quality or missing features—it is **more automated and simpler to operate** while delivering the highest feasible quality/speed balance for the host hardware. Professional Mode exposes full fine-grained tuning across **both** Disc/File/VSR and Capture/Studio workflows.
   - **Never downgrade source resolution**: target height (`1080p`, `4K`) is a **minimum floor**, never a downscale cap (`1080p`, `2K`, `4K`, `8K`, HDR, 10/12-bit sources remain native unless explicitly upscaled higher).
3. **LLM / AI Provider Agnosticism**:
   - **Never** hardcode a single LLM vendor or model (such as Qwen-only). Optional external planner/advisor integrations (`ai_providers.rs`, `queen.peer`, RLLM, Minimax, DeepSeek, Grok, Claude, Gemini, etc.) must work with any configured provider and must **never block** local deterministic/neural execution when offline.
4. **Clean Shipping Builds**:
   - All tests live strictly under `#[cfg(test)]` or `tests/`. Release binaries (`disc-library`, `disc-node`, `disc-client`) compile stripped with ThinLTO (`opt-level = 3`, `lto = "thin"`, `strip = true`) and cross-check cleanly for Windows ARM64, Windows x64, and Linux x86_64.

---

## 2. Multi-Platform Hardware & Compute Strategy (Current SOTA)

| Target Platform | Neural Super-Resolution / VSR | Live & File Video Encoding | Audio Capture & Output |
|---|---|---|---|
| **Snapdragon X Elite / X2 (Windows ARM64)** | Dynamic OS-installed **WinML QNN EP** (`v73` / `v79` / `v81` discovered at runtime via `HKCU` AppModel Packages, **zero bundled DLLs**); fused 34-layer FP16 HTP graph (`O3 + DLBC + max VTCM`) + **Temporal Neural VSR** (`49.37 fps`, `47.93 dB` on real `DUNE` frames) + **RecurrentMultiFrame** (`npu-sr` class); zero-loss active letterbox auto-crop; avoids NPU+iGPU LPDDR5X contention | **Zero-Copy D3D11 WGC → `ID3D11VideoProcessor` → Windows Media Foundation HW H.264 / HEVC (8/10-bit) / AV1 MFT** (`MfLiveVideoEncoder` live-benchmarked at **151.1 fps @ 1080p** zero-copy GPU VRAM H.264, **145–226 fps** CPU-NV12 H.264, and **101–154 fps @ 1080p** HW AV1 on Qualcomm VPU!) + Pure-Rust parallel CABAC H.264 fallback | **WASAPI** Desktop Loopback (Track 1) + **WASAPI** Live Microphone (Track 2) + 5-stage live `RestorationRack` + ITU-R BS.1770-4 K-weighted LUFS + 48 kHz stereo Opus (CELT) WHIP + Windows Virtual Camera (`mfsensorgroup.dll` + shared-memory IPC) |
| **RTX 3090 / 4090 / 5090 (Windows x64 & Linux x86_64)** | **Windows**: persistent DirectML D3D12 graph (all discrete GPUs, zero per-frame allocs). **Linux**: `libcuda.so.1` `sm_50+` forward-compatible 16×16 shared-memory tiled PTX kernels (`conv3x3_bias_prelu`, `gemm_f32`, `deformable_align_f32`) with per-device multi-GPU cache (`GPU 0` + `GPU 1` concurrent). Auto-selects **Max AI / DeformableMamba / StreamingDiffusion (FlashVSR/InfVSR/STAR)** on 24 GB+ VRAM | **Linux**: dynamic **`libnvidia-encode.so.1` NVENC v12.0** (`NvencLiveVideoEncoder` H.264/HEVC 8&10-bit/AV1, `P4 + ULTRA_LOW_LATENCY`, live bitrate reconfig) + **`VaapiLiveVideoEncoder`** (`libva.so.2`/`libva-drm.so.2` Intel/AMD H.264/HEVC) + Vulkan Video discovery. **Windows**: Zero-Copy D3D11 WGC + Media Foundation HW H.264/HEVC/AV1 MFT. Automatic Pure-Rust CABAC fallback | **Windows**: WASAPI Desktop + Mic + Windows Virtual Camera. **Linux**: Wayland PipeWire ScreenCast + X11 capture, runtime-loaded **PipeWire / PulseAudio (`libpulse-simple.so.0` `@DEFAULT_MONITOR@` / `@DEFAULT_SOURCE@`)** with **ALSA (`libasound.so.2`)** fallback + `v4l2loopback` |
| **NVIDIA DGX Spark (GB10 ARM64 Linux, 128 GB UMA)** | `HardwareProfile` classifies GB10 UMA cleanly; runs Linux CUDA PTX + **StreamingDiffusion (480p → 4K)** & **DeformableMamba** with unified memory headroom protection | Linux NVENC v12.0 HW H.264/HEVC/AV1 live encoding + VA-API + Pure-Rust parallel CABAC H.264 | Wayland PipeWire ScreenCast / X11 + PipeWire / PulseAudio / ALSA live capture |
| **CPU-Only / Legacy (Surface Pro 3, Laptops without dGPU/NPU, QNAP NAS)** | AVX2+FMA / ARM64 NEON Winograd CPU kernels + **Fast SOTA Restoration** (Detail Reconstruction + Lanczos-3 + BT.709 + parallel CAS + deblocked H.264) auto-selected by `Auto` mode | OS HW MFT / VA-API (`VaapiLiveVideoEncoder`) when present; Pure-Rust 10-core parallel CABAC H.264 fallback | WASAPI (Windows) / PipeWire-Pulse-ALSA (Linux) |

---

## 3. Completed Implementation Progress Ledger (PR #1 – PR #33 — All Merged on `master`)

### A. Optical Disc Intake, Damaged-DVD Recovery & Blu-ray Engine
- **[DONE — PR #1, #7, #8, #9, #10, #11, #12, #13, #14, #18, #19, #20, #24]** Pure-Rust DVD & Blu-ray Engine:
  - **16× Pipelined Optical Reader (`src/dvd_reader.rs`)**: 1 MB (`512`-sector) double-buffered async CSS descramble/filter pipeline; exponential bad-sector bisection (`512→128→32→8→1`), reverse-approach sector rescue (`ddrescue`-style), shared VTS CSS title key authentication (`VTS_xx_1.VOB` first), fast dead-zone bailout & patchy dying-sector CRC density bailout, mid-cell `seek_ms` interpolation, and 180s stall watchdog (`src/dvd_queue.rs`).
  - **Blu-ray AACS & BD+ (`src/aacs.rs`, `crates/disc-os-ffi/src/dvd_css_io.rs`, `src/disc.rs`)**: Zero-dependency FIPS-197 AES-128 / AES-G3, FIPS-180-4 SHA-1 Disc ID, `Unit_Key_RO.inf` & `MKB_RO.inf` parsers, multi-path `KEYDB.cfg` resolution + `IOCTL_AACS_READ_VOLUME_ID`, 6,144-byte aligned-unit decryption, and `.convtab` BD+ patching.
  - **Multi-Track Audio & Selectable Subtitles (`src/disc_optical/ifo.rs`, `src/audio_route.rs`, `src/dvd_subtitles.rs`, `src/pgs_subtitles.rs`)**: Preferred-language main-feature selection (never defaults to commentary), multi-track selectable AC-3/AAC preservation, pure-Rust lossless DVD VobSub (`mp4s` + CLUT) and Blu-ray `S_HDMV/PGS` (lossless in MKV, auto-converted to selectable VobSub in MP4), multi-track DTS+AC-3 auto-pinning (`src/media_pipeline.rs`).
  - **Adaptive Mixed-Cadence NTSC & MPEG-2 EOF Recovery (`src/media_pipeline/{mpeg2,deinterlace,mux}.rs`, `src/media_pipeline.rs`)**: Per-picture `progressive_frame` BWDIF deinterlacing, zero-drift `120,000 Hz` variable `stts` mixed `29.97i + 23.976p` timing, mixed-timescale MP4 concat (`mux::concat_with_tracks`), EOF-tolerant trailing-slice flush, pure-Rust `source::probe` verification (removing Windows MF AC-3 GUID failures), and persistent verified section render cache (`rendered-parts/`).
  - **AI Missing-Frame Gap Repair & Clean Library Delivery (`src/frame_repair.rs`, `src/chapter_rescue.rs`, `src/recovery.rs`, `src/media_pipeline/mp4.rs`)**: Bidirectional quarter-pixel optical flow + occlusion-aware 12-core parallel gap synthesis (`80 ms..=8,000 ms`) with matching silent multi-channel AC-3; delivers completed repaired movies **directly into the Movies library (`cfg.dest`) under `<Clean Original Title>.mp4`** with clean `©nam` metadata (never `"INCOMPLETE DVD RECOVERY"` or `"(AI-Repaired Recovery)"`); includes pure-Rust lossless in-place MP4 title editor (`read_mp4_title` / `set_mp4_title` / `--set-title`), damage disclaimer notifications, live rolling ETA (`format_eta`), and `disc.auto_damage_recovery` toggle.
  - **Folder-Synced Saved Library & Never-Downgrade Floor (`src/queue.rs`, `src/preserve.rs`, `src/restoration.rs`)**: Populates Saved tab from actual folder contents (`Clear finished`, `Remove`, `Delete file`), `effective_target_height` resolution floor (`1080p/2K/4K/8K` never downgraded), 8K bitrate ladder (`80/110/150 Mbps`), and `disc.output_container` (`auto` | `mp4` | `mkv`).

### B. Unified Multi-Architecture Neural VSR & Accelerator Compute
- **[DONE — PR #1, #2, #3, #4, #5, #6, #21]** Pure-Rust Compute & VSR Runtime:
  - **Dynamic WinML QNN EP Discovery (`crates/disc-os-ffi/src/compute/npu_package.rs`, `npu_graph.rs`)**: Discovers latest Windows OS-installed Qualcomm QNN package (`v73` / `v79` / `v81`, live-verified upgrading to QNN `core=2.40.0 / backend=5.51.0`), fused 34-layer FP16 HTP graph (`O3 + DLBC + max VTCM`, `69.82 dB` PSNR), silenced C stdout noise.
  - **Unified Multi-Architecture VSR Engine (`src/vsr_engine.rs`, `src/temporal_vsr.rs`, `src/sr_engine.rs`, `src/upscale_rust.rs`, `src/capture/upscale.rs`)**: Causal 0-lookahead unified runtime powering Disc/Blu-ray, File Converter, Basic Capture, Pro Studio (OBS), and `disc-node`:
    - `SRVGGNetCompact` (`srvgg`) + Temporal Neural VSR (`max_span=6`, `49.37 fps`, `47.93 dB` on real `DUNE` frames) + zero-loss active letterbox auto-crop + duplicate-frame skip.
    - `RecurrentMultiFrame` (`recurrent_npu` — `npu-sr` / BasicVSR-lite class; occlusion-gated multi-frame feature folding; auto-selected on Hexagon NPU).
    - `DeformableMamba` (`deformable_mamba` — BasicVSR++ / MambaVSR class; 9-tap deformable alignment + 4-way linear-time selective state-space scan).
    - `StreamingDiffusion` (`streaming_diffusion` — FlashVSR / InfVSR / STAR class; bounded rolling causal KV-cache sparse attention + one-step Tiny Conditional Decoder + STAR Dynamic Frequency Fidelity Lock for 480p → 4K).
  - **Colorimetry, H.264 & Pipeline Speed (`src/media_pipeline/{color,h264}.rs`, `src/media_pipeline.rs`)**: BT.601→BT.709 HD/4K conversion + SPS VUI signaling, parallel post-SR AMD FidelityFX CAS, fixed H.264 chroma P-frame skip (+16.25 dB U / +14.62 dB V), ITU-T H.264 §8.7 deblocking (`-1,-1`), overlapped 3-stage ordered neural pipeline, fused `TemporalAccumulator` + persistent worker pool (`51.1 fps` Stage-3 CPU), non-blocking `accelerator::cached_devices()` (fixed `AppHangXProcB1` Settings hang), Windows Job Object child worker cleanup (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), and 4-tier Standard (`Auto`, `Fast ~20m`, `Smart AI ~35m`, `Max AI`) + 19 Professional Mode `studio.json` VSR/encode controls (`--vsr-status`).

### C. Universal File & Audio Converter (Audials-Exceeding)
- **[DONE — PR #16, #17]** Pure-Rust Universal Converter (`src/file_convert.rs`, `src/media_pipeline/mkv.rs`, `src/library_ui.rs`, `src/command.rs`):
  - Full video container conversion & AI upscaling across `.mp4`, `.mkv`, `.mov`, `.m4v`, `.m2ts`, `.ts` with bidirectional chapter preservation (`moov/udta/chpl` ↔ Matroska `Chapters` ↔ Blu-ray MPLS) and `.srt` subtitle extraction.
  - Pure-Rust RFC 9639 compressed lossless **FLAC** encoder/decoder (16/24-bit Hi-Res, Fixed-LPC 0..=4, Mid-Side stereo, Rice/Rice2, STREAMINFO MD5, CRC-8/16, `VORBIS_COMMENT`), 16/24-bit WAV (`LIST/INFO`, 32f input), AAC-LC `.m4a` (up to 320 kbps), bit-exact `.ac3` extraction, chapter-split album export (`--split-chapters`), ITU-R BS.1770 / EBU R128 mastering (`-1.0 dBTP` true-peak limiter), 5-stage `audio_restoration::RestorationRack`, batch folder conversion, and native GUI + `--convert` CLI.

### D. Dual-Mode Capture, Direct Stream Ingest & Broadcast Studio (OBS + Audials-Exceeding)
- **[DONE — PR #21, #22, #23, #25, #26, #27, #29, #30, #31, #32, #33]** Unified Live Capture, Direct Stream Ingest, Hardware Multi-Codec Encoding & Broadcast Streaming:
  - **Cross-Platform Live Display & Audio Capture (`crates/disc-os-ffi/src/{capture_win,wayland_pipewire,capture_devices,audio_linux,vcam_win}.rs`, `src/capture/studio/recorder.rs`, `src/capture.rs`)**:
    - Windows Video & Virtual Camera: **Zero-Copy D3D11 WGC → `ID3D11VideoProcessor` (BGRA→NV12/P010) → Hardware MFT / `Mp4SinkWriter`** (`WgcZeroCopyPipeline`, `D3d11BgraToVideoProcessor`, `IMFDXGIDeviceManager` — **live-verified at 151.1 fps @ 1080p** zero-copy GPU VRAM encode on Qualcomm VPU!) with DXGI/CPU fallback; **Windows Virtual Camera Output** (`vcam_win.rs`: 64-byte `VcamSharedHeader`, double-buffered Win32 shared-memory IPC `Local\DiscLibraryVirtualCamera_v1` + `WindowsVirtualCameraReader`, plus live Windows 11 `mfsensorgroup.dll` `MFIsVirtualCameraTypeSupported` / `MFCreateVirtualCamera` lifecycle).
    - Windows Audio: **WASAPI** Desktop Loopback (Track 1) + Live Microphone (Track 2).
    - Linux Video & Virtual Camera: **Native Wayland PipeWire ScreenCast** (`wayland_pipewire.rs`: pure-Rust D-Bus 1.0 binary wire client + SASL `EXTERNAL` + `NEGOTIATE_UNIX_FD` + `SCM_RIGHTS` driving `org.freedesktop.portal.ScreenCast`, SPA Pod negotiation, dynamic `libpipewire-0.3.so.0` stream capture) seamlessly unified behind `LinuxDisplaySession` alongside X11 (`X11CaptureSession`) + `v4l2loopback` virtual camera.
    - Linux Audio: runtime-loaded **PipeWire / PulseAudio (`libpulse-simple.so.0`)** (`@DEFAULT_MONITOR@` / `@DEFAULT_SOURCE@`) + **ALSA (`libasound.so.2`)** fallback with bounded latency ring buffer wired into both Studio and Direct Linux capture.
    - Real-time 5-stage streaming-safe `RestorationRack` (`audio.restoration_preset`), ITU-R BS.1770-4 / EBU R128 K-weighted momentary LUFS (`measure_k_weighted_lufs`), noise gate, EQ, compressor, true-peak limiter, per-track PPM meters, Solo/Mute, and VOD archive audio track routing.
  - **Live Hardware-Accelerated Multi-Codec Stream Encoding (`crates/disc-os-ffi/src/{media_mf,media_linux,h264_annexb}.rs`, `src/capture/studio/recorder.rs`)**:
    - Unified bitstream packing (`LiveVideoCodec`, `H264AnnexBPacker` → `avcC`, `HevcAnnexBPacker` → `hvcC`, `Av1ObuPacker` → `av1C`, `LiveBitstreamPacker`, plus packed Annex-B H.264/HEVC SPS/PPS/VPS header builders for VA-API).
    - Windows: **`MfLiveVideoEncoder`** (`open_codec` & `open_codec_d3d11` HW-first H.264 / HEVC 8&10-bit / AV1 MFT, zero-latency Frame-0 drain, `ICodecAPI` live bitrate & IDR control; live-verified **151.1 fps @ 1080p** zero-copy D3D11 H.264, **145–226 fps** CPU-NV12 H.264, and **101–154 fps @ 1080p** HW AV1 with valid `av1C` on Qualcomm VPU).
    - Linux: **`NvencLiveVideoEncoder`** (dynamic `libcuda.so.1` + `libnvidia-encode.so.1` NVENC v12.0 H.264 / HEVC 8&10-bit / AV1 `P4 + ULTRA_LOW_LATENCY`, live bitrate reconfig) + **`VaapiLiveVideoEncoder`** (dynamic `libva.so.2` + `libva-drm.so.2` Intel/AMD H.264 NV12 + HEVC NV12/P010 with exact 8-byte `VaConfigAttrib` ABI, prioritized behind NVENC before Pure-Rust CABAC).
    - Seamless zero-drop fallback to pure-Rust parallel CABAC `RealH264Encoder` on any HW failure or `EncoderPreference::Software`.
  - **Broadcast Protocols & Multi-Destination Simulcast (`crates/disc-os-ffi/src/tls_http.rs`, `src/media_pipeline/opus_celt.rs`, `src/capture/studio/{stream,whip,recorder}.rs`)**:
    - **OS-Native TLS 1.2/1.3 `TlsStream`** (Windows Schannel + Linux OpenSSL, SNI + System Root CA verification) & HTTP response headers (`Location`, `ETag`).
    - **Adobe RTMP 1.0 / RTMPS / FLV v10.1 / Enhanced RTMP v2 (`hvc1` / `av01`)** with AMF0 strict-array `fourCcList`, FourCC `videocodecid`, E-RTMP v2 packet types (`0x90`/`0x93`/`0xA3`/`0x91`/`0xA1`), pure-Rust ISO/IEC 14496-3 **AAC-LC (`AacPcmStream`)**, and `ReconnectController` auto-recovery (live HW AV1 → E-RTMP v2 loopback E2E verified).
    - **SRT** live sender & scene listener.
    - **Pure-Rust WHIP (RFC 9725 WebRTC-HTTP Ingestion) + 48 kHz Stereo Opus (RFC 6716 CELT)** (`src/capture/studio/whip.rs`, `src/media_pipeline/opus_celt.rs`): RFC 9725 `POST`/`DELETE`, pure-Rust Jacobian NIST P-256 ECDHE/ECDSA + X.509v3, NIST SP 800-38D AES-128-GCM, RFC 6347 + RFC 5764 DTLS 1.2 (`use_srtp`), RFC 3711 SRTP (`AES_128_CM_HMAC_SHA1_80`, Appendix B.3 verified), RFC 5389/8445 STUN/ICE, RFC 6184 H.264 RTP (STAP-A + FU-A), and full-band 48 kHz stereo **Opus (`RFC 6716` CELT)** audio RTP with automatic G.711 μ-law (`PCMU`) fallback.
    - Simultaneous multi-destination simulcast (`stream.extra_endpoints`) with per-target `ResilientSink` isolation and stream-key/bearer-token redaction.
  - **Pure-Rust Direct Stream Capture Engine (`src/stream_ingest.rs`, `src/main.rs` `--stream-ingest`)**:
    - Pure-Rust HTTP/1.1 + redirect + chunked + OS-native HTTPS client (`disc_os_ffi::tls_http::send`).
    - **HLS (RFC 8216)**: Master variant selection, VOD/live playlist poller, `#EXT-X-MAP` fMP4, pure-Rust FIPS-197 **AES-128-CBC** decryptor, `#EXT-X-DISCONTINUITY` episode auto-split, and DRM refusal (`SAMPLE-AES` / FairPlay / Widevine).
    - **MPEG-DASH (ISO/IEC 23009-1)**: `<MPD>` parser (`<SegmentTemplate>` `$Number$`/`$Number%0Nd$`/`$Time$`/`$RepresentationID$`, `<SegmentTimeline>` with `r`, `<SegmentList>`, `<BaseURL>`, `<ContentProtection>` DRM refusal).
    - **RTSP/RTP (RFC 2326 / RFC 6184 / RFC 2250)**: `OPTIONS`/`DESCRIBE`/`SETUP`/`PLAY`/`TEARDOWN` with SDP `sprop-parameter-sets` Base64 decode, interleaved TCP RTP, H.264 single-NAL/STAP-A/FU-A → Annex-B, and MPEG-TS RTP.
    - **Direct MPEG-TS (HTTP/UDP) + DRM Black-Frame Guard + Shared Movies/TV Organizer**: 188-byte `0x47` sync, `TSC != 0` scrambled-stream rejection, `DrmBlackFrameGuard`, and automatic filing into `Movies/<Title>/` or `TV/<Show>/Season XX/` via `media_organizer`.
  - **Broadcast Video, Smart Automation & Pro Studio UI (`src/capture/studio.rs`, `src/capture.rs`, `src/ui_pro_workspace.rs`)**:
    - Unified `LiveVsrUpscaler` across Basic, Studio, and Direct Capture.
    - Live 16-bit `video_filters::FilterChain` grades (`video.filter_preset`) & cached 16-bit analytic `motion_graphics` lower-thirds (`video.overlay_lower_third`).
    - Audials-exceeding debounced commercial ad auto-skip (`capture.auto_skip_ads` / `AdGateSink`) and automatic chapter markers (`capture.auto_chapter_markers` -> `.chapters.json`).
    - Pro Studio UI controls in Broadcast Pipeline, Audio Mixer, and Edit & Color docks.

---

## 4. Superseded Designs — DO NOT RE-INTRODUCE

| Old / Stale Concept (Found in Legacy Notes) | Current SOTA Replacement (Keep & Build Upon) |
|---|---|
| Spawning `DISC_FFMPEG` / `DISC_VLC` / `torch_adapter.py` | 100% pure-Rust in-process decoders/encoders/muxers/VSR/optical/capture |
| Bundling fixed QNN v73 DLLs (`QnnHtpV73Stub.dll`, etc.) | Dynamic OS WinML QNN EP package discovery (`npu_package.rs`) supporting v73/v79/v81+ |
| Per-layer QNN NPU dispatch or CPU-only bias/PReLU | Single fused 34-layer FP16 QNN HTP graph (`npu_graph.rs`) + Unified Multi-Arch VSR (`vsr_engine.rs`) |
| Single-frame SRVGG-only AI upscale | Unified pluggable VSR (`SRVGGNetCompact`, `RecurrentMultiFrame`, `DeformableMamba`, `StreamingDiffusion`) + Temporal Neural VSR |
| Hardcoded Qwen-only AI planner | Provider-agnostic `ai_providers.rs` + optional non-blocking peer advisors |
| Stamping `"INCOMPLETE DVD RECOVERY"` or saving repaired movies only as `Incomplete-*.mp4` | Clean `<Original Title>.mp4` delivered directly to `cfg.dest` with clean `©nam` metadata (`chapter_rescue.rs`, `mp4.rs`) |
| Audio-only RTMP streaming or CPU-only live stream encoding | Full H.264/HEVC/AV1 + AAC-LC/Opus RTMP/RTMPS/E-RTMP v2/SRT/WHIP + simulcast powered by Zero-Copy D3D11 HW MF MFT / Linux NVENC / Linux VA-API with pure-Rust CABAC fallback |
| X11-only Linux capture or CPU-readback Windows capture | Native Linux Wayland PipeWire ScreenCast + X11 (`LinuxDisplaySession`) and Windows Zero-Copy D3D11 WGC → `ID3D11VideoProcessor` → HW MFT/SinkWriter (`151.1 fps @ 1080p`) + Windows Virtual Camera |
| Hard refusal of encrypted Blu-rays or PGS subtitles | Pure-Rust AACS/BD+ decryption (`aacs.rs`), lossless MKV+PGS (`mkv.rs`), PGS→VobSub (`pgs_subtitles.rs`) |
| Blocking `accelerator::devices()` inside GUI `WM_PAINT` | Non-blocking `accelerator::cached_devices()` (`accelerator.rs`) |

---

## 5. Remaining Next-Wave SOTA Roadmap (Pick Up Here — Post-PR #33!)

All five Wave-2 streaming/capture/codec milestones (Opus CELT WHIP, HW HEVC/AV1 + E-RTMP v2, Linux Wayland PipeWire ScreenCast + VA-API, Windows Zero-Copy D3D11 WGC + Virtual Camera, and Direct Stream Capture Engine HLS/DASH/RTSP/MPEG-TS) are now **[DONE]** in PRs #29–#33. Future agents should pick up cleanly from these next prioritized items (all strictly pure-Rust, additive, cross-platform):

1. **WHIP HEVC (RFC 7798) & AV1 RTP Packetization + RTCP NACK / PLI / TWCC Congestion Control (`src/capture/studio/whip.rs`)**:
   - Extend WHIP WebRTC streaming beyond H.264 + 48 kHz Opus to negotiate and packetize live hardware HEVC & AV1 feeds alongside real-time RTCP receiver feedback driving dynamic encoder bitrate adaptation.
2. **Vulkan Video (`VK_KHR_video_encode_h264` / `h265`) & VA-API Live AV1 Encode (`crates/disc-os-ffi/src/media_linux.rs`)**:
   - Add cross-vendor Vulkan Video live encoding and VA-API AV1 (`VAProfileAV1Profile0`) for Intel Arc and AMD RDNA3+ Linux hardware alongside existing NVENC v12.0 and VA-API H.264/HEVC encoders.
3. **Direct Stream Capture GUI & Studio Network Source Integration (`src/stream_ingest.rs`, `src/library_ui.rs`, `src/capture/studio/sources.rs`)**:
   - Wire the pure-Rust HLS/DASH/RTSP/MPEG-TS engine directly into the desktop Capture/Library GUI (URL intake dialog, live progress & episode auto-split queue cards, DRM alert banner) and as a live Studio Network Scene Source.
4. **Windows Virtual Camera Signed In-Process `IMFMediaSource` Provider Registration (`crates/disc-os-ffi/src/vcam_win.rs`)**:
   - Complement the live `mfsensorgroup.dll` `MFCreateVirtualCamera` lifecycle + shared-memory frame ring with an installable in-process COM `IMFMediaSource` server so Zoom, Teams, Discord, and browsers discover Disc Library's virtual camera natively with zero third-party drivers.
5. **Blu-ray AACS `KEYDB.cfg` Management UI & Multi-Track Studio Replay Buffer (`src/aacs.rs`, `src/replay_buffer.rs`)**:
   - Add an in-app `KEYDB.cfg` import/status panel for Blu-ray AACS/BD+ decryption and preserve multi-track (Desktop + Mic + VOD) audio streams inside instant Replay Buffer clips.
6. **Hardware Live-Matrix Verification, Linux GTK3/Cairo Pro Studio Parity & QNAP NAS Packaging**:
   - Run full-movie & 4K60 live soak benchmarks on physical **dual RTX 3090 (`bodhi`)**, **RTX 4090/5090**, **NVIDIA DGX Spark GB10**, **Surface Pro 3**, and **QNAP NAS** Linux builds, and complete the unified Linux GTK3/Cairo Pro Studio GUI parity pass.
