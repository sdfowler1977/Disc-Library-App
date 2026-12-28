# Disc Library

Pure-Rust desktop and command-line media conversion, optical disc archival, audio extraction, internet radio/podcast recording, and live streaming capture software for Windows and Linux (`x86_64` and `aarch64`).

> **Architecture and development reference:** See **[BUILD_PLAN.md](BUILD_PLAN.md)** before making architectural changes.

## Capabilities

- **Optical Disc Archival & Recovery**: Native SCSI optical drive reading, DVD-Video and Blu-ray disc extraction with key database management, lossless MP4/MKV preservation with selectable subtitle tracks and preferred-language multi-track audio ordering, adaptive deinterlacing with mixed-cadence timing preservation, optical-flow missing-frame gap repair, and disc mastering/burning.
- **File & Audio Conversion**: In-process conversion across `.mp4`, `.m4v`, `.mov`, `.mkv`, `.m2ts`, `.ts`, `.mpg`, `.mpeg`, `.vob`, `.m2v`, `.avi`, `.wmv`, `.flac`, `.wav`, `.m4a`, `.ac3`, `.mp3`, `.ogg`, and `.srt`. Supports constant frame rate (CFR) cadence enforcement, 1-pass and 2-pass VBR with target and maximum bitrate ceilings, CBR, CQP, CRF, edit-ready All-Intra mezzanine output, lossless container-level A/V resynchronization with waveform cross-correlation auto-sync, EBU R128 loudness mastering, multi-stage audio restoration, and chapter-split album export.
- **Super-Resolution & Tape Restoration**: In-process multicore CPU and hardware-accelerated video enhancement and legacy analog tape restoration (interlaced field handling, chroma alignment, temporal denoising, dropout and hum cleanup) across disc, file conversion, and live capture paths.
- **Internet Radio & Podcast Recording (`--radio-podcast`)**: Searchable station directory with `.m3u`/`.m3u8`/`.pls` playlist import, live HTTP/HTTPS stream recording with interleaved metadata track splitting and tagging, radio wishlists, recurring scheduled recordings, and RSS 2.0 / Atom 1.0 podcast subscriptions with automatic episode downloading and verification.
- **Live Capture & Broadcast Studio**: Standard Mode (automated defaults with full tuning access) and Professional Mode (multi-pane studio workspace), both exposing **[application audio](docs/application_audio.md)** (per-process and per-window capture to separate files or labeled Studio tracks with independent program, stream, VOD, and isolated routing), sources, scenes, transitions, video/audio filters, multi-track audio mixing, hotkeys, replay buffers, output projectors, scene collections/profiles, crash-safe hybrid MP4 recording, virtual camera output, hardware H.264/HEVC/AV1 encoding with multicore CPU fallback, and native RTMP/RTMPS, SRT, WHIP/WHEP, HLS, MPEG-DASH, RTSP, and MPEG-TS stream protocols.
- **Native Desktop Interface & Headless Automation**: Native Windows GUI and native Linux X11/Wayland wire-protocol GUI (zero external UI toolkits), paired with full CLI parity and local JSON-RPC/MCP/ACP/A2A operation surfaces, measured Autopilot planning with explicit review/acceptance and reversible review-folder undo.
- **[Batch conversion and NLE ingest](docs/conversion-profiles.md)** — Choose a goal, save an encoding and audio routing preset, or export a frame-based XML timeline and JSON marker manifest for an existing recording.


## Continue Watching

Open **Library catalog → Continue Watching** or choose **Continue Watching**
in Operations. **New / switch viewer** creates a profile the first time you
enter its name. **Viewers** switches between existing profiles. **Library**
shows catalog files, including unwatched titles. You can also open a video
directly with **Play / resume**. For a disc, enter the path and title number.

Playback remembers the last displayed position. **Replay** starts over.
Completed items stay in **History**. Marking an item unwatched clears the
resume point and retains its last viewing time. History lives in the local
application data folder and leaves media files unchanged. Existing disc
sessions belong to the **Default** viewer.

```sh
disc-library --watch-state select '{"profile":"Living room"}'
disc-library --watch-state update '{"source":"movies/Trip.mp4","position_ms":12500}'
disc-library --watch-state continue
disc-library --watch-state resume '{"source":"movies/Trip.mp4"}'
disc-library --settings-set watch_state.threshold_percent=92.5
```

Settings also offers `watch_state.auto_resume` for ordinary file playback and
`watch_state.checkpoint_ms` for the save interval. The defaults are automatic
resume on, 90 percent watched and a five-second interval. Zero milliseconds
saves each displayed frame. Explicit Resume works with automatic resume off.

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

See **[Build.md](Build.md)** for Windows and Linux build, cross-compilation, and test commands.
