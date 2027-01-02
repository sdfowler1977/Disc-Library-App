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
- **[Lip-sync correction](docs/lip-sync-correction.md)** measures speech against mouth motion and corrects a fixed delay or gradual drift while preserving pitch.
- **[Save locations](docs/save-locations.md)** — Route audio-only and video conversion outputs to separate folders at runtime with destination previews and collision-safe naming.
- **[Audio vibrato](docs/audio-vibrato.md)** — Modulate pitch in a recording or a selected movie soundtrack with adjustable depth, timing, stereo phase and wet/dry mix.


## Live capture loudness

See [speaker controls, measurement references and recording timing](docs/live-loudness.md).

In the Studio audio mixer, select **LUFS** on an input row. Enable the
filter, choose the target in LUFS, the ceiling in dBTP and the gain response
in milliseconds, then select **Back** to see the input and output levels.
**Bypass** leaves the audio unchanged and keeps both meters running. A dash
means the first 400 ms window is incomplete or the window is digital silence.

For precise values, edit `audio.source_filters_json` in Settings or use the CLI.
Read the current map before replacing it so you keep other source settings.

```sh
disc-library --settings-get audio.source_filters_json
disc-library --settings-set 'audio.source_filters_json={"mic":{"loudness_enabled":true,"loudness_target_lufs":-23,"loudness_ceiling_dbtp":-1,"loudness_response_ms":400,"loudness_bypass":false}}'
```

The keys can be `mic`, `desktop`, an application label, a scene source ID or
`track:N`. Named sources take precedence over track numbers. The filter is
off by default. A response of zero applies the new gain immediately after
measurement. The ceiling must be at or below 0 dBTP and applies to the
source before mixing. Summing multiple sources or encoding can change the
peak of the finished programme.

The filter uses the standard channel order for layouts through eight channels.
For an advanced layout, add one `loudness_channel_positions` entry per channel
in interleaved PCM order. Each entry has `azimuth_degrees`, `elevation_degrees`
and an optional `low_frequency_effect` flag. The positions drive the Annex 3
weighting; an advanced source without a complete map fails only that capture
operation instead of receiving equal weights. Object-based audio must already
be rendered to PCM before this filter runs. Add `loudness_render_context` with
`loudspeaker_configuration` and `rendering_algorithm` to report that upstream
render context with the live readings.

```json
{
  "mic": {
    "loudness_enabled": true,
    "loudness_channel_positions": [
      {"azimuth_degrees": -90, "elevation_degrees": 0},
      {"azimuth_degrees": 90, "elevation_degrees": 0}
    ],
    "loudness_render_context": {
      "loudspeaker_configuration": "custom 2-channel layout",
      "rendering_algorithm": "render path"
    }
  }
}
```

## Job notifications

Choose **Notifications** on the import queue to see recent disc and conversion
results. **Settings** lets you choose successful jobs, failed jobs, or both.
Turning off an event excludes it from new history entries and desktop alerts.
Both events are recorded locally by default. Desktop banners and sound are off.
The app sends no notification data to a remote service.

Quiet hours use the computer's local clock, including overnight ranges.
The start minute is quiet and the end minute resumes alerts. Matching times
mute the full day. Quiet jobs stay in history. Desktop sound requires banners
and is subject to the operating system's sound and focus settings.

```sh
disc-library --job-notifications configure '{"desktop":true,"sound":true,"quiet_enabled":true,"quiet_start":"22:00","quiet_end":"07:00"}'
disc-library --settings-set job_notifications.success=false
disc-library --job-notifications history '{"offset":0,"limit":20}'
disc-library --job-notifications clear '{"confirm_clear":true}'
```

The `job_notifications` RPC/MCP operation accepts the same fields with
`"action"` set to `"configure"`, `"history"` or `"clear"`. Configuration
changes only the supplied fields. On Linux, `bus_timeout_ms` sets the local
desktop bus timeout in milliseconds. Its default is 5000.

On Windows, open **Notifications → Settings → Shortcut** to adjust Start menu
shortcut repair. The shell supplies the full target where available. For a
path-only shortcut, `shortcut_path_units` sets the initial UTF-16 buffer size.
Zero selects automatic sizing, and the buffer grows as needed. The initial
write can be followed by `shortcut_retries` more attempts (default 2) spaced
`shortcut_retry_delay_ms` milliseconds apart (default 25). Zero retries means
one write. A delay of zero retries immediately.

```sh
disc-library --job-notifications configure '{"shortcut_path_units":0,"shortcut_retries":6,"shortcut_retry_delay_ms":100}'
```

History is newest first. A limit of zero returns all remaining entries.
Each entry records the job name, local time, outcome and delivery status.
`submitted` means the desktop service accepted the request. `unavailable`
means desktop submission failed. Neither changes the saved job result.
**Clear** requires confirmation and leaves queue status, eject settings and
media files intact.

## Continue Watching

Open **Library catalog → Continue Watching** or choose **Continue Watching**
in Operations. **Library** shows catalog files, including unwatched titles. You
can also open a video directly with **Play / resume**. For a disc, enter the
path and title number.

Playback remembers the last displayed position anonymously on this device
without storing viewer names or user profiles. **Replay** starts over.
Completed items stay in **History**. Marking an item unwatched clears its
resume point, and **Clear saved** removes one item or clears all saved resume
entries. Resume state lives in the local application data folder and leaves
media files unchanged.

```sh
disc-library --watch-state update '{"source":"movies/Trip.mp4","position_ms":12500}'
disc-library --watch-state continue
disc-library --watch-state resume '{"source":"movies/Trip.mp4"}'
disc-library --watch-state clear '{"source":"movies/Trip.mp4"}'
disc-library --watch-state clear '{}'
disc-library --settings-set watch_state.threshold_percent=92.5
```

Settings also offers `watch_state.auto_resume` for ordinary file playback and
`watch_state.checkpoint_ms` for the save interval. The defaults are automatic
resume on, 90 percent watched and a five-second interval. Zero milliseconds
saves each displayed frame. Explicit Resume works with automatic resume off.

## Capture performance

During recording, the Capture page shows CPU and memory load, render and
encode times, output write lag, dropped frames and audio underruns. Write lag
is the time spent writing beyond one frame interval. A dash means a reading
is unavailable. Warnings leave the recording running.

Use **Operations → Capture performance → Thresholds** to change warning and
critical levels. The monitor evaluates peak measurements and counts dropped
frames and underruns over each window. The `capture_performance` RPC tool
accepts the same JSON objects as the command line.

```sh
disc-library --capture-performance '{"action":"thresholds","cpu_warn_percent":80,"cpu_critical_percent":95,"window_frames":30}'
disc-library --capture-performance '{"action":"status"}'
disc-library --capture-performance '{"action":"summary"}'
disc-library --settings-set capture_performance.record_summary=true
```

Settings also controls monitoring, the system load sampling interval
(`sample_every_frames`), the interval between local snapshots
(`persist_every_frames`) and the retained history (`ring_capacity`, zero
keeps all samples). Each key uses the `capture_performance.` prefix. Status
and Summary read the live monitor or its latest local snapshot. Enable
`record_summary` to save measurements and warnings beside the recording as
`name.capture-performance.json`. This extra file is off by default. A
failure to write it leaves the recording intact.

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

## Bloom lighting

In **Operations → Bloom lighting**, select a photo or movie and a new output
file. **View bloom** shows the processed photo or the first video frame.
Use **Run operation** to save it. Cancellation discards the staged file, and
existing destinations are never replaced.

```sh
disc-library --bloom-effect '{"source":"evening.mp4","output":"lights.mov","threshold":0.7,"softness":0.2,"radius":12,"intensity":1,"tint":"#ffd4a8","blend":0.8,"workers":0}'
```

The served `bloom_effect` tool accepts the same fields. Save preferred values
with `--settings-set 'bloom_effect={"radius":18,"blend":0.6}'`. Paths belong
to each request. Explicit controls override saved defaults.

- **Threshold** measures the brightest RGB channel in linear light. A value
  of 1 corresponds to diffuse white, including 203 nits for PQ and 75% signal
  for HLG. **Softness** sets the half-width of the transition around that
  level. Zero selects a hard threshold.
- **Radius** sets the broadest halo in pixels. Two narrower halos at half
  and quarter radius keep detail near the light source.
- **Intensity** scales the light added to the original. **Tint** multiplies
  the red, green and blue contributions, with `#ffffff` preserving their hue.
  **Blend** ranges from 0 for the original to 1 for the full effect.
- **CPU workers** uses all available logical CPUs at 0. A positive count
  selects the worker budget for the effect.

For JPEG, BMP, PNG and binary PPM inputs, choose PNG to retain alpha and
HDR signalling. PPM is available for opaque SDR pictures. Both retain up
to 16 bits per channel. Use HDR or RGBE for floating-point Radiance input.
Video outputs are MOV, MP4 and MKV. MOV and MP4 inputs exported to MOV or
MP4 keep the original audio packets, presentation timing and timed captions.
Use MOV for 16-bit RGBA playback or to retain audio edit lists.

## Silence splitting

In **Operations → Silence splitting**, select a recording and choose **Analyze**
to review the proposed source intervals without creating files. **Split** saves
numbered tracks in a folder. **Trim** removes just the quiet head and tail,
keeping internal pauses. **Chapters** writes an ordered Matroska chapter XML
or a JSON chapter list for the original recording.

```text
disc-library --silence-splitting analyze '{"source":"talk.wav","threshold_db":-48,"min_silence_ms":500}'
disc-library --silence-splitting split '{"source":"show.mp4","output":"parts","audio_track":1,"keep_silence_ms":100,"min_segment_ms":1000,"workers":0}'
disc-library --silence-splitting trim '{"source":"side.wav","output":"edit.wav"}'
disc-library --silence-splitting chapters '{"source":"show.mp4","output":"show.xml"}'
```

The served `silence_splitting` operation takes the same fields plus `action`.
Set defaults with `--settings-set silence_splitting.min_silence_ms=750` or
in Settings. The examples show the initial values. Zero workers selects all
available CPU cores. Positive counts request that exact number of workers.

A gap qualifies when every channel of the selected audio track stays at or
below the threshold in dBFS for the minimum silence duration. The first audio
track is 1. Padding is kept on each side, dividing a short gap at its midpoint.
If a cut would create a segment shorter than the selected minimum, the two
sides remain together with their original pause. Frame positions in the result
are exact audio sample frames, with the end excluded. Milliseconds are rounded
down for display. An entirely quiet recording produces no tracks. When the
selected audio starts late or finishes early, unrecorded picture time stays
with the adjacent segment.

PCM WAVE retains the original format and sample bytes. Finalized MP4, MOV,
M4V, M4A and M4B recordings use sample copying and edit lists, so a decoder can start at
the preceding keyframe while playback starts at the cut. A player must honor
edit lists for accurate seeking and playback. For MP3, FLAC, Ogg, AIFF and
single-track Matroska audio, use a .wav destination for decoded float audio.
The source stays in place. Replacing files requires `"overwrite":true` or
**Replace files** on that export. Cancel discards the staged set.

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

## Concurrent online metadata fetching

In **Operations → Actor & director tag search**, choose **Online search** or
enable `online` on **Search** to query multiple configured metadata sources in
parallel. Pass `metadata_sources` as a JSON array or a comma-, semicolon-,
pipe-, or newline-separated list of source names or explicit URLs. Set
`source_workers` to `0` for automatic multicore worker selection, or pass any
positive count to run that many worker threads across the requested sources.

```sh
disc-library --actor-director-tag-search '{"action":"online_search","director":"Denis Villeneuve","metadata_sources":["catalog_a","catalog_b"],"source_workers":4}'
disc-library --settings-set library.credits.source_workers=4
```

The served `actor_director_tag_search` RPC/MCP operation accepts the same
`metadata_sources` and `source_workers` fields and supports cancellation while
streaming responses. Worker count resolution follows explicit `source_workers`,
then explicit `workers`, then `library.credits.source_workers`, then automatic
multicore sizing. Results are assembled in deterministic source and record
order, per-source failures are isolated in `source_errors` with
`online_status` set to `"partial"` when any source succeeds, and in-flight
metadata memory is accounted against the shared resident memory budget. Local
library files remain untouched unless credits are explicitly applied.

## Processing extensions

Open **Operations → Processing extensions** to install, enable, order, configure, and run custom **frame sources**, **video filters**, and **audio filters**. Each extension runs in its own isolated worker process over a length-prefixed pipe protocol so a crash, hang, or invalid return value inside an extension terminates only that worker and leaves the rest of the run intact.

Three built-in examples (`pattern_source`, `scanline_filter`, `gain_filter`) are compiled into the product against the same C ABI used by user libraries. A fresh store starts empty; install a built-in example by providing a one-line manifest such as `{"id":"pattern_source","payload":"builtin"}`. If `process` generates pictures with no frame source selected, it falls back to `pattern_source`.

To install a user-supplied shared library, place the library file beside its manifest and run `install`:

```json
{
  "id": "my_filter",
  "name": "My filter",
  "kind": "video_filter",
  "payload": "library",
  "library": "my_filter.so",
  "abi": 1,
  "parameters": [
    {"name": "amount", "kind": "float", "default": 0.5, "minimum": 0.0, "maximum": 1.0,
     "unit": "ratio", "description": "How far the effect is applied"}
  ]
}
```

Use a platform library suffix: `.so` or `.dylib` on Linux, `.dylib` or `.so` on macOS, and `.dll` on Windows. `install` copies both the manifest and an extension-specific copy of the library (`<id>.<library>`) into `<data>/processing_extensions/`, so extensions with the same source library basename stay isolated and removing one extension never deletes a library still referenced by another. The worker loads the installed copy directly from that store directory so the extension keeps working after the original build folder is moved or removed.

A library exports the C entry-point function:

```c
const struct DiscExtensionAbi *disc_extension_entry(void);
```

which returns a pointer to a `struct DiscExtensionAbi` table (`abi_version = 1`, `table_size = sizeof(struct DiscExtensionAbi)`, `kind` = `0` frame source / `1` video filter / `2` audio filter, `reserved[5]` zeroed, and optional `open`, `process_video`, `process_audio`, `produce_frame`, and `close` callbacks). For compatibility, libraries that export `disc_extension_entry` directly as a `struct DiscExtensionAbi` data symbol are also supported.

```sh
disc-library --processing-extensions list
disc-library --processing-extensions install '{"manifest":"my_filter.json"}'
disc-library --processing-extensions enable '{"id":"my_filter"}'
disc-library --processing-extensions order '{"ids":["pattern_source","my_filter"]}'
disc-library --processing-extensions save '{"id":"my_filter","parameters":{"amount":0.75}}'
disc-library --processing-extensions process '{"ids":["pattern_source","my_filter"],"output":"filtered.discri","width":640,"height":360,"frames":16}'
```

The served `processing_extensions` tool accepts the same JSON object directly or under `input` (default `action` is `list`). Saved per-extension runtime settings (including frame-source parameters) apply by default on both CLI and GUI; explicit request fields or user-configured standing preferences (`--settings-set processing_extensions.workers=4`) override them. `workers` defaults to `0` (all available cores). The per-call worker budget `timeout_ms` defaults to `30000` (30 seconds), and worker shutdown is also bounded (capped at 2 seconds or `timeout_ms`, whichever is shorter) so a hang inside `close` cannot block the host.

In a `process` result, `extensions` reports one entry per **video filter** and **audio filter** that ran; a frame source supplies the starting picture sequence (reported under `picture`, with any fallback noted in `warnings`) rather than adding an `extensions` entry. Filter states are:

- **`applied`** — the filter processed the frames or audio block.
- **`bypassed`** — the filter completed without a fault but left frames or samples unchanged.
- **`faulted`** — the worker failed to load, crashed, timed out, or returned an error or mismatched size (including an unimplemented entry point); `message` reports the reason, the input passes through unchanged, and the run still exits `0` when output is produced.

Disabled extensions omitted from `ids` are listed under `skipped` and do not run. Explicitly naming a disabled extension in `ids` overrides its disabled flag and runs it. Pictures are written as raw RGBA8 sequences with a `DISCRGBA` header; sound is written as a 24-bit PCM WAVE file preserving the source's sample rate and channel count.

## Delivery presets

Choose **Operations → Delivery presets** or run `--delivery-presets` on the
command line (and `delivery_presets` over JSON-RPC/MCP) to browse, customize,
and validate delivery target presets without altering existing playback
delivery profiles (`delivery_profiles`).

Built-in presets cover archival mastering (`archival-master`), broadcast
mastering (`broadcast-mastering`), web streaming (`web-streaming`), VOD upload
(`vod-upload-1080p`), live broadcast (`live-broadcast-1080p60`), mobile
playback (`mobile-playback`), optical disc targets (`optical-dvd`,
`optical-bluray`), and editing intermediate (`editing-intermediate`).

Supported actions are `list`, `catalog`, `plan`, `add`, `replace`, `remove`,
`import`, and `export`. `plan` estimates total, video, and audio byte sizes and
reports target compatibility checks (including DVD and HD/UHD Blu-ray picture,
bitrate, and GOP limits) without clamping override values. Write actions
(`add`, `replace`, `remove`, `import`) persist the updated catalog in
`delivery_presets.catalog`, while `delivery_presets.overrides` and
`delivery_presets` store optional default override tokens and request defaults.

```sh
disc-library --delivery-presets '{"action":"list"}'
disc-library --delivery-presets '{"action":"plan","preset":"vod-upload-1080p","duration_seconds":60}'
disc-library --delivery-presets '{"action":"export","output":"presets.json"}'
```

## Quick Build & Verification

See **[Build.md](Build.md)** for Windows and Linux build, cross-compilation, and test commands.
