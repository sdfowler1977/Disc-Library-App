# check-policy baseline

This document tracks every remaining `check-policy` violation on `master`.
None of these violations is accepted as permanent; each maps to a planned in-place engine swap in `BUILD-PLAN.md`.
Legacy formats (old codecs, legacy video formats, VHS) are kept in every swap.

## Mapped violations (26)

| File:Line | Rule | Planned swap unit (BUILD-PLAN.md) |
| --- | --- | --- |
| `src/linux_media.rs:54` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/linux_media.rs:55` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/linux_media.rs:56` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/linux_media.rs:57` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/linux_media.rs:58` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/linux_media.rs:59` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/node.rs:70` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/node.rs:71` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `src/node.rs:72` | `banned-executable-invocation` (`ffprobe`) | `DL-21` (Owned media probe) and `DL-106` (Owned demux and probe core for file import) |
| `crates/disc-os-ffi/src/dvd_menu_player.rs:50` | `banned-dynamic-library-load` (`libvlc`) | `DL-15` (DVD menu navigation without libvlc) and `DL-61` (swap (e), CSS decryption) |
| `crates/disc-os-ffi/src/dvd_menu_player.rs:64` | `banned-dynamic-library-load` (`libvlc`) | `DL-15` (DVD menu navigation without libvlc) and `DL-61` (swap (e), CSS decryption) |
| `crates/disc-os-ffi/src/dvd_menu_player.rs:92` | `banned-dynamic-library-load` (`libvlc`) | `DL-15` (DVD menu navigation without libvlc) and `DL-61` (swap (e), CSS decryption) |
| `src/playback.rs:1288` | `banned-external-player-spawn` (`--sout=`) | `DL-16` (MPEG PS/TS demux), `DL-17` (MPEG-2 video decode), `DL-18` (Audio decode), and `DL-61` (swap (e)) |
| `src/planner.rs:77` | `banned-external-llm-executable` | `DL-32` (Restoration planning without external program), `DL-90` (Configured AI router, swap (f)), and `DL-92` (MCP tools provider, swap (f)) |
| `src/planner.rs:83` | `banned-external-llm-executable` | `DL-32` (Restoration planning without external program), `DL-90` (Configured AI router, swap (f)), and `DL-92` (MCP tools provider, swap (f)) |
| `src/planner.rs:84` | `banned-external-llm-executable` | `DL-32` (Restoration planning without external program), `DL-90` (Configured AI router, swap (f)), and `DL-92` (MCP tools provider, swap (f)) |
| `src/planner.rs:101` | `banned-external-llm-spawn` | `DL-32` (Restoration planning without external program), `DL-90` (Configured AI router, swap (f)), and `DL-92` (MCP tools provider, swap (f)) |
| `src/restoration.rs:354` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:355` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:356` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:357` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:358` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:359` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:360` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:361` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
| `src/restoration.rs:362` | `banned-executable-invocation` (`ffmpeg`) | `DL-23` (H.264 encoding on CPU and hardware) and `DL-94` (Owned encoders and container muxers, swap (b)) |
