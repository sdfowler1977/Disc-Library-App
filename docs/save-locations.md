# Save locations

Direct audio-only conversion outputs and video conversion outputs to separate
folders without restarting the application. Leave either location empty to keep
the existing output location as the default for that kind of output.

## Operations panel

Open **Operations → Save locations** to review, configure, or preview routing:

- **Status** shows the currently configured audio and video folders and the
  active fallback behavior.
- **Configure** edits **Audio save location** (`audio_dir`) and **Video save
  location** (`video_dir`). Clearing a field removes that override and restores
  the existing output location for that kind.
- **Preview** checks where a planned output will be saved before starting a
  job, including the routing rule (`audio_save_location`,
  `video_save_location`, `explicit_output`, or `default_output_location`) and
  any collision-safe rename.

## Routing rules

- When neither location is configured, conversions write to the existing output
  location just as before.
- When `save_locations.audio_dir` is set, batch audio-only and subtitle targets
  written by the converter (`.wav`, `.flac`, `.m4a`, `.ac3`, and subtitle
  sidecar `.srt`) are saved into the audio folder.
- When `save_locations.video_dir` is set, batch video targets written by the
  converter (`.mp4`, `.mov`, and `.mkv`) are saved into the video folder.
  Requesting `m4v` (`--format m4v`) writes `.mp4`.
- **Converter output formats vs. classifier-recognized extensions:** The file
  converter (`--convert --format` and `preview` with `format`) writes only the
  target formats listed above (audio/subtitle: `.wav`, `.flac`, `.m4a`, `.ac3`,
  `.srt`; video: `.mp4`, `.mov`, `.mkv`; requesting `m4v` via `--format m4v`
  writes `.mp4`). When routing or previewing a
  path by filename extension without a `format` field, the output-kind
  classifier also recognizes additional extensions so path classification stays
  consistent:
  - Audio/subtitle extensions recognized by the classifier: `.wav`, `.wave`,
    `.flac`, `.m4a`, `.m4b`, `.m4p`, `.aac`, `.ac3`, `.eac3`, `.mp3`, `.mp2`,
    `.mpa`, `.ogg`, `.oga`, `.opus`, `.wma`, `.aiff`, `.aif`, `.aifc`, `.mka`,
    `.amr`, `.caf`, `.srt`, `.ssa`, `.ass`.
  - Video extensions recognized by the classifier: `.mp4`, `.m4v`, `.mov`,
    `.mkv`, `.mts`, `.m2ts`, `.ts`, `.vob`, `.evo`, `.m2v`, `.m2p`, `.mpg`,
    `.mpeg`, `.avi`, `.wmv`, `.flv`, `.f4v`, `.webm`, `.ogv`, `.3gp`, `.3g2`,
    `.mxf`, `.dv`, `.divx`, `.rm`, `.rmvb`.
  Recognizing an extension in the classifier does not mean the converter writes
  that format.
- Explicit per-job output paths always win. A single-file conversion that names
  its own destination file keeps that exact path (`explicit_output`).
- Existing files in a routed save location are never silently overwritten. If
  the destination name is already occupied, the converter chooses the next free
  side-by-side name (`" (2)"`, `" (3)"`, ...) and records `"renamed": true`.
- Conversion receipts in the converter UI, CLI batch JSON (`outputs` and
  `save_locations.routes`, each entry reporting `requested`, `destination`,
  `kind`, `rule`, `renamed`, and `explanation`), and single-file CLI output
  report the destinations that completed outputs actually received. Failed
  batch items appear in `errors` and `failed`, not in `outputs` or
  `save_locations.routes`.

## Command line, settings, and RPC

The `--save-locations` flag and the served `save_locations` RPC/MCP tool accept
the same JSON object. Each action accepts only its own fields; unknown fields
are rejected without changing stored settings.

```sh
disc-library --save-locations '{"action":"status"}'
disc-library --save-locations '{"action":"configure","audio_dir":"/library/audio","video_dir":"/library/video"}'
disc-library --save-locations '{"action":"configure","video_dir":""}'
disc-library --save-locations '{"action":"preview","name":"Track 01.flac","format":"flac","kind":"audio"}'
disc-library --save-locations '{"action":"preview","name":"Track 01.flac","output":"/custom/Track 01.flac"}'
disc-library --settings-set save_locations.audio_dir=/library/audio
disc-library --settings-get save_locations.audio_dir
```

| Setting key | Default | Meaning |
| --- | --- | --- |
| `save_locations.audio_dir` | `""` | Separate destination folder for audio-only conversion outputs. Empty uses the existing output location. |
| `save_locations.video_dir` | `""` | Separate destination folder for video conversion outputs. Empty uses the existing output location. |

Both keys use the output-folder validation rule: NUL bytes and parent-directory
traversal segments (`..` separated by `/` or `\`) are rejected.
