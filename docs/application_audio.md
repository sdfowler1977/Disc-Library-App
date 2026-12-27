# Application audio

## Choose the sound

In **Operations → Per-app audio**, list the active sessions and select a process, window, or executable. The panel selects application audio by default. Set a distinct label and output for each recording. Leave duration blank for manual stop. In a running UI or server, start another label to record concurrently. Status and stop accept a label. Omit it to select every recording in that process.

The command line and the served `per_app_audio` tool use the same request fields. The command line waits until the specified duration elapses or you interrupt it. Run the listing first and substitute the desired PID.

```sh
disc-library --per_app_audio '{"action":"list_sessions"}'
disc-library --per_app_audio '{"action":"start","audio_source":"per_application","pid":1234,"label":"Game","mode":"include_tree","output":"Game.wav","format":"wav","bit_depth":24,"duration_ms":15000,"mute_speakers":false}'
```

Choose exactly one selector.

- `pid` targets the process ID. Use `single_pid` for that process alone, or `include_tree` for it and its descendants.
- `executable` matches the executable name in the listing. Linux also accepts an absolute executable path.
- `window` uses the returned `title:class:executable` string. An exact title wins. Set `match_priority` to `class` or `executable` (default) to allow that fallback if the title changes. Use `title` to require the title. Some desktops restrict window enumeration. Process and executable selection remain available.

Executable and window subscriptions look for replacement sessions after a restart. Status reports the current PID and whether the recording is attached. Linux needs a running audio session and loads the audio interface when requested. Windows uses process loopback. Its system API filters trees, so `single_pid` requires a leaf process and stops on an observed child. Children that start and exit between process snapshots cannot be reliably detected. The Windows default is `include_tree`. The Linux default is `single_pid`.

**Exclusion captures other applications.** Use `exclude_from_system_mix` to record everything except the selected process tree. An explicit `exclude_tree` request has this meaning. Old saved preferences that used `exclude_tree` for a single process keep their original narrow behavior.

## Recording formats and files

- **Multichannel & sample rates:** By default (`channel_layout: "source"`, `sample_rate` omitted), the capture preserves the application's native sample rate, channel count (1–64 on PipeWire), and channel position map. Set `sample_rate` (Hz), `channel_layout` (`source`, `mono`, `stereo`, `surround_2_1`, `surround_3_0`, `surround_4_0`, `surround_5_0`, `surround_5_1`, `surround_7_1`), `channels` (1–64), or `channel_map` (e.g. `["FL","FR","FC","LFE","SL","SR"]`) to override per recording, or persist defaults via `capture.per_app_audio_sample_rate_hz`, `capture.per_app_audio_channel_layout`, and `capture.per_app_audio_channels`.
- WAV supports 16- or 24-bit integer PCM and 32-bit floating point across 1–64 channels (`WAVE_FORMAT_EXTENSIBLE` with channel mask for >2 channels). Large files switch to RF64.
- FLAC supports 16-, 24- and 32-bit integer PCM across 1–8 channels up to 655,350 Hz, embedding `WAVEFORMATEXTENSIBLE_CHANNEL_MASK` for multichannel layouts.
- AAC-LC uses ADTS framing across 1, 2, 3, 4, 5, 6, or 8 channels at ISO/IEC 14496-3 sample rates (7350–96000 Hz). `bitrate_kbps` scales to the ISO/IEC 14496-3 per-channel block limit (6144 bits/channel/block, 16–4608 kbps).
- Set `bit_depth` for WAV or FLAC. The default is 16. The file extension must match `format`. Duration is a positive whole number of milliseconds with no one-hour cutoff.

The parent directory must already exist. Use a plain filename or a path without dot components, symlinks or junctions. Existing files require explicit `overwrite: true`. An in-progress recording streams to a private sibling file and is published after finalization. Speaker mute is shared until the last muting track finishes. Set `mute_speakers` to false to leave speakers alone. Standard and Performance charge capture queues to the shared memory budget. YOLO removes the software queue limit. All modes write incrementally.

## Studio recording and streaming

Set **Application audio tracks** (`capture.app_audio_inputs`) before starting Studio. This example keeps music on its own recording track and out of the program, stream and VOD mixes.

```sh
disc-library --settings-set 'capture.app_audio_inputs=[{"label":"Game","pid":1234,"gain_db":-6},{"label":"Music","pid":5678,"program":false,"stream":false,"vod":false,"isolated":true}]'
```

Each entry accepts a unique label, one selector, optional mode and match priority, `gain_db`, `mute`, `solo` and the four routing switches. Routes default to enabled. Use the Studio faders during capture. Channel 1 is the program, channel 2 is reserved for the microphone, and applications start at 3 in list order. Configure the microphone and VOD track separately as needed. MP4 and Matroska retain selectable, labeled audio tracks. Network transports have their own track ID limits. To restore the ordinary Studio input layout, set `capture.app_audio_inputs` to `[]` before the next recording.
