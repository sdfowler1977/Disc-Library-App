# Eye contact correction

Open **Operations → Eye contact correction**. Start with **Analyze** on a short
recording. Check the measured gaze, the number of eligible frames and the blink
count. If the recording includes deliberate glances away, lower the horizontal
or vertical cutoff. Use **Video** to save a corrected copy to a separate path.

**Record** applies the same filter to incoming camera frames for a specified
duration. Choose a device by name, path or index, or leave the field empty to
use the configured camera. Optional `width`, `height`, `frame_rate` (such as
`"30000/1001"`), `pixel_format` and `camera_input` override the saved capture
selection for this recording. This captures video only. For live production with
microphones or other audio sources, use **Studio**, enable the filter and
save defaults before opening the camera. Each newly opened studio camera
gets a separate tracker. Existing mixer routing and frame timestamps are
unchanged. To remove the filter, save with the toggle off and reopen the source.

## Command line and served requests

```sh
disc-library --eye-contact-correction analyze '{"source":"speaker.mov"}'
disc-library --eye-contact-correction correct '{"source":"speaker.mov","output":"result.mov","correction_strength":0.7,"workers":4}'
disc-library --eye-contact-correction camera '{"device":"0","duration_ms":10000,"output":"camera.mov"}'
disc-library --eye-contact-correction live '{"live_enabled":true,"blink_sensitivity":0.2}'
disc-library --settings-set 'eye_contact_correction={"gaze_yaw_low":15,"gaze_yaw_high":25,"workers":0}'
```

In a served session, call the `eye_contact_correction` tool with the same
fields. The action defaults to `correct`. Requests override saved settings.
Saving a settings document replaces that document. Keep paths and
action-specific arguments in individual requests.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "eye_contact_correction",
    "arguments": {
      "action": "correct",
      "source": "speaker.mp4",
      "output": "result.mp4",
      "gaze_pitch_low": 12,
      "gaze_pitch_high": 25
    }
  }
}
```

## Settings

| Field | Default | Meaning |
| --- | ---: | --- |
| `correction_strength` | 1 | Fraction of the estimated displacement toward the lens, from 0 to 1. Zero leaves the picture unchanged. |
| `gaze_yaw_low`, `gaze_yaw_high` | 20°, 35° | Horizontal gaze angles where correction starts fading and stops. |
| `gaze_pitch_low`, `gaze_pitch_high` | 20°, 30° | Corresponding vertical angles. |
| `blink_sensitivity` | 0.15 | Minimum open lid gap divided by eye width, from 0 to 1. Increasing it pauses correction earlier. |
| `temporal_smoothing` | 0.25 | Weight of the preceding measurement for small movements in the same direction, from 0 to 1. |
| `min_confidence` | 0.58 | Minimum landmark confidence, from 0 to 1. Raise it to reject weak matches. |
| `analysis_width` | 640 | Detection width in pixels. Zero analyzes the full frame. Output resolution stays the same. |
| `workers` | 0 | Positive values request an explicit CPU worker count. Zero uses the active CPU policy, including all available cores in YOLO mode. |
| `live_enabled` | false | Apply saved tuning to newly opened studio cameras. |

Each pair of angles must satisfy 0 ≤ low ≤ high ≤ 90 degrees. Equal limits
produce a sharp cutoff. Angles are estimates from the image, with positive
values toward the right and bottom of the frame. The report includes the most
recent measured landmarks in source pixel coordinates and the zero-based
frame index. Analysis reports potential shifts in `eligible_frames` and
always reports zero `corrected_frames`. A frame with a closed eye, insufficient
evidence or a gaze beyond either cutoff passes through unchanged.

## Media and detection

The detector looks for one near-frontal speaker. It measures paired dark
radial features, eye corners, eyelid crossings, and the nose and mouth.
It estimates gaze from the iris position inside each eye. The filter moves
the original iris texture and reflections using a subpixel inverse map
that tapers at the eyelids and corners. Strong reflections in glasses,
small or poorly lit eyes, strong head turns and patterned backgrounds can
cause missed or incorrect measurements. Inspect a short sample before a long
export. Gaze angles are approximate and do not require camera calibration.

Use a movie supported by the precision video reader. Exports use MOV or MP4.
The writer keeps the input dimensions, picture timing and available color
description. Depending on the input it writes lossless intra pictures, packed
high-depth YUV or 16-bit-per-channel color with alpha. Allow room for large
files. Supported movie audio packets are carried over, including independent
track timing. Other containers use decoded PCM. An unsupported track, decode
error or cancellation during export leaves the previous destination in place.
The writer checks the finalized temporary movie before publishing it.

## Research references

- The [OBS filters guide](https://obsproject.com/kb/Filters-Guide) and
  [eye contact filter description](https://github.com/TheRealAlexV/obs-eye-contact)
  describe source-level filtering and temporal stabilization.
- The [broadcast effect overview](https://www.nvidia.com/en-ph/geforce/news/jan-2023-nvidia-broadcast-update/)
  and [gaze redirection discussion](https://developer.nvidia.com/blog/improve-human-connection-in-video-conferences-with-nvidia-maxine-eye-contact)
  describe preserving eye appearance, blinks and intentional glances away.
  The [range controls](https://docs.nvidia.com/nim/maxine/eye-contact/advanced-usage)
  describe the transition between lower and upper gaze limits.
- [Eye centre localization by means of gradients](https://www.scitepress.org/Papers/2011/33261/33261.pdf)
  and [blink detection using facial landmarks](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf#page=22)
  give background on radial image evidence and normalized eyelid aperture.
