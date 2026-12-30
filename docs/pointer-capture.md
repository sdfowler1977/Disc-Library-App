# Cursor follow capture

Open **Operations → Cursor follow capture**. Use **Displays** to inspect the desktop layout, **Record** for a live recording, or **Replay** to reframe an existing desktop movie with a timed pointer track. Record and Replay use the same motion and overlay controls. The results show the saved file, dimensions, elapsed time, frame and audio counts, display changes, clicks and CPU workers used.

## Recording a desktop

Choose a new MP4 or MOV path and set the region dimensions in physical pixels. Press **Record screen**. **Stop and save** ends a live recording early. **Cancel** discards work in progress. The CLI supports these examples.

```sh
disc-library --cursor-follow-capture displays '{}'
disc-library --cursor-follow-capture record '{"output":"lesson.mp4","width":960,"height":540,"smoothing_ms":140,"duration_ms":30000,"fps":30,"desktop_audio":true}'
```

Live capture requires access to an X11 root drawable and global pointer on Linux or a readable interactive desktop on Windows. A compositor that exposes neither the root nor global pointer cannot supply this recording. Replay works without desktop access. A live recording follows the displays available when it starts. If a display is smaller than the chosen region, the recording centers its available pixels on black padding. No adjacent display fills that space.

- `width` and `height` default to 640 × 360. The pointer normally sits at the center. At an edge the region stops moving and the pointer remains visible. Entering another display immediately resets the center on that display.
- `smoothing_ms` is the exponential time constant, 120 ms by default. A fixed target closes about 63% of the gap in one time constant. Use 0 for immediate motion. Large jumps move the viewport far enough to keep the pointer inside even with slow smoothing.
- `duration_ms` defaults to 10000. `fps` sets the target rate, initially 30. Each video sample lasts until the next grab or the recording end. Missed grabs extend the displayed frame so playback keeps wall time. `poll_ms` controls independent pointer polling, initially every 5 ms. Presses shorter than a poll interval can go undetected.
- `desktop_audio` starts off. Enable it to capture the system output or choose a monitor by `audio_device` ID. `audio_bitrate_kbps` defaults to 256. An unavailable requested source fails the recording.

## Pointer appearance

Set `cursor` and `cursor_size` for the two-tone arrow, `halo` for a persistent highlight and `click_highlights` for expanding rings. All three switches are independent. The arrow and rings start enabled. The halo starts off.

Use six-digit RGB values such as `#FFCC00` for `halo_color`, `click_color` (left), `middle_color` and `right_color`. Sizes and radii are in pixels. Set `halo_radius`, `click_radius` and `click_thickness` independently. Both `halo_opacity` and `click_opacity` range from 0 to 1. Each ring stays at its press location and fades over `click_ms` (420 by default). Holding a button produces one ring.

## Replay

```sh
disc-library --cursor-follow-capture replay '{"source":"desktop.mp4","pointer_track":"positions.json","output":"detail.mp4","width":640,"height":480,"cursor":false,"halo":true,"workers":4}'
```

Here is a pointer track for a 3840 × 1080 movie spanning two side-by-side displays. The first display has a negative origin. Omitting `displays` describes a single display at (0, 0) spanning the movie. Otherwise the outer bounds must match the source dimensions. Samples must lie on a display.

```json
{
  "displays": [
    {"x": -1920, "y": 0, "width": 1920, "height": 1080},
    {"x": 0, "y": 0, "width": 1920, "height": 1080}
  ],
  "samples": [
    {"time_ms": 0, "x": -600, "y": 400},
    {"time_ms": 800, "x": -560, "y": 415, "buttons": 1},
    {"time_ms": 850, "x": -560, "y": 415},
    {"time_ms": 1200, "x": 300, "y": 200}
  ]
}
```

Start at zero and order samples by elapsed milliseconds from the first picture. Fractional times are valid. A sample sets the position and button state until the next sample. Add 1 for left, 2 for middle and 4 for right to form the `buttons` mask. Omitting it means all buttons are up. Presses between video frames still contribute a ring. Disable the arrow when the source already contains a pointer.

Replay uses the source presentation intervals and copies supported AAC, AC-3, ALAC and PCM audio with track timing and playback settings. It retains the source title, chapters, color information and available HDR and ICC data. Use a supported MP4 or MOV video track. An incompatible audio track fails the request. Replay ignores the live capture clock and audio device settings.

## Output and settings

- `codec` accepts `auto`, `h264`, `hevc` and `png`. Auto selects H.264 for compatible 8-bit pictures and HEVC for odd sizes or higher precision. Alpha and 16-bit input require MOV with PNG. `bitrate_kbps` of 0 selects lossless encoding, required for PNG. Positive values select variable bitrate for H.264 or HEVC.
- `workers` of 0 selects available CPU cores, including in YOLO mode. Positive counts override automatic selection. The result distinguishes the requested worker budget from the active workers used for the image.
- Existing files require `overwrite: true` for that request. Inputs cannot be replaced. Publication uses a private file in the destination directory and an atomic move after the movie is finalized and checked. Interrupting the CLI, cancelling the served request or using **Cancel** before publication leaves an existing destination untouched.
- Save reusable defaults in Settings under `cursor_follow_capture`, for example with `disc-library --settings-set 'cursor_follow_capture={"smoothing_ms":80,"click_color":"#FFA040","workers":0}'`. Explicit per-run values take precedence. File paths, action and overwrite consent are per request.
- The same JSON goes to the served `cursor_follow_capture` tool. Set `action` to `record`, `replay` or `displays`. A request with a source or pointer track defaults to replay. An output-only request defaults to recording. Use `notifications/cancelled` with the in-flight `requestId` to cancel.

## Framing and overlay model

The viewport centers on the sampled pointer coordinates and clamps to the active display bounds so the capture region stays within a single display without sampling adjacent screens. Motion smoothing applies a continuous-time first-order exponential filter (`1 - exp(-dt / smoothing_ms)`), so panning rate depends on elapsed time rather than frame rate while large jumps clamp the viewport to keep the pointer inside the frame. Pointer rendering composites optional halo and expanding click-ring overlays using anti-aliased radial coverage and straight-alpha blending before rasterizing the two-tone cursor arrow at the sampled hot spot.
