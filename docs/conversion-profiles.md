# Batch conversion and NLE ingest

Open **Universal File & Audio Converter → Batch profiles**. Pick a file or folder, choose a goal under **Standard Auto**, and check the suggested output path. **Convert now** runs the same profile for every supported video and audio file (`.mp4`, `.m4v`, `.mov`, `.mkv`, `.m2ts`, `.ts`, `.mts`, `.mpg`, `.mpeg`, `.vob`, `.m2v`, `.wav`, `.flac`, `.m4a`, `.ac3`) in the selected folder. Audio-only inputs convert through the profile engine into audio-only outputs in the profile container using the profile's audio codec, bit depth, sample rate, stem routing, timing offsets, and sidecar settings. File processing is nonrecursive, in sorted path order. When multiple inputs in a batch share the same stem across different extensions (such as `clip.mp4` and `clip.mkv`), deterministic collision-safe names (`clip-mp4.mov`, `clip-mkv.mov`) distinguish each output while still protecting any existing outputs on disk. Each failed file has a separate error. Existing movies and companions are protected.

| Goal | Profile ID | Delivery |
| --- | --- | --- |
| Edit in NLE | `edit` | ProRes 422 HQ MOV with 24-bit PCM, scene detection, XML and JSON |
| Keep an archive | `archive` | FFV1 MKV with 24-bit PCM |
| Share a video | `share` | H.264 two-pass VBR MP4 with AAC |
| Broadcast replay | `broadcast` | H.264 CBR MP4 with AAC |

For a handoff, import the **.xml** file in an NLE. Keep the movie at the path referenced by the XML or relink it after moving it. The standard XML interchange sequence uses `xmeml` version 5. The **.ingest.json** companion records the media, rational frame rate, sequence origin, marker labels and timecodes, audio channel mappings and conversion measurements. **Markers & XML → Export sidecars only** leaves the source media unchanged. Use a different output stem to keep several timelines for a single movie.

For actions after a successful batch, see [Completion actions](scheduled-completion-actions.md).

## Save a profile

In **Professional video**, choose a codec and container. Set the constant frame rate separately from the compression mode. Leave the rate blank to infer the source cadence. Under **Audio stems**, add the source track and channels in the order you want to hear them. Return to **Standard Auto**, give the profile a name, then choose **Validate** and **Save**. Use **Next saved** to cycle through saved profiles, or type a name and choose **Load**. The profile stores output and routing choices. Source paths, reference recordings and individual markers belong to the job.

The following commands use shell quoting that passes JSON as a single argument.

```sh
disc-library --conversion-profiles list
disc-library --conversion-profiles save '{"name":"daily","profile":"edit","overrides":{"codec":"dnxhr_hq","cfr":[30000,1001],"stems":[{"name":"Host","track":1,"channels":[1]},{"name":"Game","track":2,"channels":[1,2],"offset_ms":24}]}}'
disc-library --conversion-profiles load '{"profile":"daily"}'
disc-library --convert recordings edits --profile daily
disc-library --convert show.mp4 review.mp4 --profile share --overrides '{"rate_control":"vbr_1pass","target_kbps":8000,"max_kbps":12000}'
disc-library --conversion-profiles export '{"source":"show.mov","start_frame":107892,"markers":[{"kind":"chapter","label":"Opening","frame":0},{"kind":"cut","label":"Trim","frame":45,"end_frame":80}]}'
```

The direct RPC method and MCP tool are both named `conversion_profiles`. Use the same JSON object with an `action` of `list`, `load`, `save`, `validate`, `apply` or `export`. A single-file `apply` takes `source` and `output` paths with the matching output extension. A folder job returns `converted`, `failed`, `outputs` and `errors`. Inspect both counts before treating a batch as complete. The settings entry shown by `--settings-describe` accepts a default such as `{"profile":"daily"}`. Explicit job selections take precedence. Saving with an existing custom name updates the preset. Built-in names are reserved.

## Timing, formats and routing

- **CFR** accepts any positive rational numerator and denominator, such as `[25,1]`, `[30000,1001]`, `[240,1]`, `[25000,1001]` or `[25,2]`. MP4, MOV and MKV presentation boundaries are rounded on the output grid, so variable-duration pictures can be held or skipped without accumulating per-picture timing error. In standard XML sidecars, integer and `1000*k/1001` cadences serialize directly at 1 edit unit per frame, while other rational rates (such as `[25,2]`) serialize at an exact integer XML timebase with scaled integer edit units per frame (`edit_units_per_frame` in `.ingest.json`) so sequence duration, timecode and marker positions preserve exact timing. For source-only export, leave CFR and audio corrections unset.
- **Timecode** counts frames from the sequence origin `start_frame`. The default is drop-frame for `30000*k/1001` cadences (`30000/1001`, `60000/1001`, `120000/1001`, ...). Set `drop_frame` to false for non-drop display. Marker `frame` is zero-based and relative to the sequence. Optional `end_frame` is exclusive. Kinds are `chapter`, `cut` and `scene`. Cut markers flag edits without removing footage. Chapters are embedded, and sidecars carry all marker types. The converter also reads embedded chapters and matching Studio `.chapters.json` files.
- **H.264** supports MOV, MKV and MP4. Choose `vbr_1pass` or `vbr_2pass` with `max_kbps` at least `target_kbps`. Two-pass analysis requires interframe H.264 and streams through disk without imposing artificial RAM caps or throttling YOLO mode. For `cbr`, use equal target and maximum. For `cqp` or `crf`, set `quantizer` from 0 through 51. CQP holds it fixed, while CRF responds to detail and motion. `keyframe_interval` counts frames. Operational parameters such as `audio_codec`, `audio_bit_depth`, `audio_bitrate_kbps`, `audio_sample_rate`, `buffer_size_kbps`, `multipass`, and `scene_threshold` are runtime-configurable. Resource modes Standard, Performance and YOLO control execution resources independently of these choices.
- **Intraframe** profiles use `rate_control` set to `intra` for `prores_proxy`, `prores_lt`, `prores_422`, `prores_hq` and `dnxhr_hq` in MOV, or `ffv1` in MKV or MOV. ProRes-to-ProRes conversion keeps 10-bit 4:2:2 input. DNxHR HQ encodes and decodes 8-bit 4:2:2 (`AVdh`, CID 1272), supporting full readback into later profile conversions, metadata-only export, and automatic scene detection. FFV1 preserves the encoder's 8-bit 4:2:0 planes losslessly. Use the edit goal for NLE interchange and retain originals when archiving higher precision media.
- **Stems** use one-based source tracks and channels. An empty routes list keeps all tracks. An empty channel list keeps every channel on that track. Each routed stem becomes a separate audio track with no artificial channel-count ceiling (PCM in MOV/MKV/MP4 carries arbitrary channel counts, and AAC carries 1–6 or 8 channels). Positive `audio_offset_ms` and stem `offset_ms` delay audio, negative values trim it. Positive `drift_ppm` stretches the audio clock (`drift_ppm > -1000000`). Supply `reference` or `--reference` for waveform alignment to a matching soundtrack. A weak match fails the job. The measured shift and drift combine with manual corrections, and audio is padded or trimmed to the video duration.
