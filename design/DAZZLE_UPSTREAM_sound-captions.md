# Sound and captions widget handoff

The source declaration is [widget.disc-library.sound-captions.dzv3](widgets/widget.disc-library.sound-captions.dzv3).
It uses the existing `slot_catalog.widget` contract (schema 2). Its slots are
`content`, `decoration`, `status`, `actions`, and `future_extensions`.
The host and schema numbers describe the interchange contract. They do not
identify a product release.

The intended component destination is
`/home/shawn/Dazzle/components/widget.disc-library.sound-captions.dzv3`.
The preview uses the existing viewport. It needs no replacement page or
catalog. The application bindings live in `src/dazzle_sound_widgets.rs`,
`src/dazzle_viewport.rs`, `src/ui.rs`, and `src/dialogs.rs`. These Rust files
stay with the application.

## Integration status

The upstream directory was absent when checked with
`git -C /home/shawn/Dazzle status --short --branch`. No upstream file or
branch was changed. The application parses its own embedded declaration.
Upstream import and validation through the builder remain pending.

On the host with that checkout, check its branch and worktree first. Preserve
any concurrent edits. Inspect the existing component identity and the project
receipt before proposing the declaration through the builder. Review the
proposal for changes to unrelated components before applying it. Reopen the
component and compare its action bindings and geometry with the local
declaration. A local parser check alone does not verify the upstream import.

## Acceptance scenarios

- For a movie named `scene.mp4`, put `scene.wav` and `scene.srt` beside it.
  Open the movie in Preview. Use Earlier, Later and the length buttons to
  select the window, then choose WAV, MP3 or M4R and press Make ringtone.
  Use Change format and Export captions to save the current cues.
- Open preview with no sidecars. Check that absent sound and captions produce
  no invented waveform or text and that the transport controls remain usable.
- Open a movie with a same-stem WAV and caption sidecar. Compare the displayed
  peak with the measured signal. Check the text at the cue boundary and keep
  both the waveform and text inside the picture.
- Change the fade curve, reopen preview and apply a fade. Check the output
  samples and confirm the source remains intact. Exercise normalisation on a
  non-silent source with a known target.
- Move the ringtone start and change its length. Check the displayed window
  against the exported audio, including a source shorter than the initial
  window. Check that an existing destination is preserved.
- Change the caption format and export the loaded cues. Reopen the result,
  verify timing and text and check that replay clears stale cues.
- Verify the same preview with a larger display scale. The title, controls,
  waveform and caption text must remain visible without scrolling.

## Matching command-line checks

Run each command with a distinct output path. The window start and length
use milliseconds. PCM edits operate on decoded samples. Cuts of an existing
MP3 or AAC recording retain the original codec and use encoded frame boundaries.

```sh
disc-library --audio-edit scene.wav --measure --peaks scene.peaks.json
disc-library --audio-edit scene.wav --ringtone 5000 --ringtone-start 1000 --out excerpt.m4r
disc-library --audio-edit scene.mp3 --ringtone 5000 --ringtone-start 1000 --out excerpt.mp3
disc-library --audio-edit scene.m4a --ringtone 5000 --out tone.m4r
disc-library --captions scene.srt --out excerpt.vtt
disc-library --captions --extract-608 scene.vob --caption-channel 1 --out analog.srt
disc-library --captions --extract-708 scene.vob --service 1 --out digital.ttml
disc-library --captions --extract-text scene.mov --out text.srt
```

The corresponding tools exposed by `--serve` are `audio_measure`,
`audio_peaks`, `audio_edit`, `captions_convert` and `captions_extract`.
For extraction, set `media` to the movie path and `extract` to `eia608`,
`dtvcc` or `text`. Analog channels run from 1 through 4 and digital services
from 1 through 63. A value outside the selected range must produce an error.

Use `settings.describe`, `settings.get` and `settings.set` for the sound and
caption preferences. To check the shared store, run
`disc-library --settings-set audio.fade_curve=equal-power`, read
`audio.fade_curve` through `settings.get` and reopen Preview. Set
`captions.format` to `vtt` through `settings.set`, then run
`disc-library --settings-get captions.format`. Use an isolated data directory
for these checks so the operator's preferences stay unchanged.
