# Disc Library Studio — Stream Deck plugin spec

This folder carries the specification of an external Elgato Stream Deck plugin
that drives the capture studio of this product over the Studio RPC surface.
The plugin itself lives outside this repository and is owned separately; the
spec here is the contract between the plugin and the desktop's `--serve`
mode. `manifest.json` is the machine-readable half; this file is the
human-readable half.

## What the plugin drives

The desktop serves the studio when it runs with `--serve` after MCP is
enabled in Connections. The server binds loopback by default, answers
JSON-RPC 2.0 on `/mcp` and authenticates every request with the 64-character
bearer secret the Connections pane shows. The plugin never embeds the secret
in a command-line argument; it reads it once, exactly like the bundled
command-line client reads its `.peer` file.

Initialize with protocol version `2025-11-25`, keep the returned
`Mcp-Session-Id`, send `notifications/initialized`, then call tools with
`tools/call`. Read `structuredContent`, or the JSON inside `content[0].text`.
A failed call returns `isError` with the reason in the text.

## Actions and their RPC tools

| Stream Deck action | RPC tool | Notes |
| --- | --- | --- |
| Studio Status | `studio_status` | Running capture, live scene, mixer, profile, replay ring, event count. |
| Start Capture | `capture_start` | Optional `name` and `scene`. |
| Stop Capture | `capture_stop` | Reports what the capture produced. |
| Switch Scene | `scene_switch` | `scene` is a name or a 0-based index. |
| New Scene | `scene_new` | Optional even `width`/`height` between 16 and 8192; omit both to reuse the live canvas. At most 64 scenes. |
| Switch Source | `source_switch` | `kind` is one of screen, window, camera, microphone, media, sdi, color. Adds a full-canvas layer. |
| Mute Track | `audio_mute` | `track` 1-8; `mute` optional, omitted means mute. |
| Set Track Gain | `audio_gain` | `track` 1-8; `gain_db` between -60 and 24. |
| Select Encode Profile | `encode_profile` | `codec` h264, hevc or av1; `preference` auto, software or hardware. Persists. |
| Save Replay Clip | `replay_save` | See the replay trigger section below. |
| Export Studio | `studio_export` | Writes the configuration file and reports its SHA-256. |
| Run Playbook | `playbook_run` | Runs a bounded Markdown playbook from the capture-playbooks folder. |
| Studio Events | `studio_events` | Reads the structured event log for button state feedback. |

The original fourteen product tools (`movie_queue`, `start_conversion` and
the rest) stay untouched beside these thirteen; the plugin uses only the
studio set.

## Per-button replay triggers

Every replay button carries one configurable number: the replay window to
save, in seconds.

- Minimum 30 seconds, maximum 86400 seconds (24 hours). The desktop refuses
  anything outside that range with a clear message.
- The default profile value is 60 seconds.
- The ring normally retains a 30-second window. When a button asks for a
  longer clip, the studio grows the retention window first and moves the
  retained packets into the larger ring untouched, so the first long press
  costs nothing but the growth. A button can therefore ask for an hour of
  replay at any moment.
- The clip canvas may be resized per button with an even `width` and
  `height` between 16 and 8192; omit both to keep the studio canvas.
- The saved file is an `rcclip 1` record: a bounded JSON receipt header
  followed by the packets, each with its kind, timestamp and length. The
  receipt reports what was asked for and what arrived, including
  `requested_duration_seconds`, `canvas_width`, `canvas_height`,
  `retention_grown`, `packet_count` and `byte_count`. A press on an empty
  ring saves an empty clip and says so honestly; it does not fail.

The receipt is the button's feedback: the plugin shows the clip path, the
duration and the packet count, and the `replay_saved` event carries the same
numbers into the event stream.

## Event feedback

Buttons that mirror studio state subscribe to the `studio://events` resource
and open an authenticated `GET /mcp` with `Accept: text/event-stream` and the
same session. Each `notifications/resources/updated` for that URI means the
event list changed; the plugin then reads it with `studio_events` (optionally
`after` a sequence number) and repaints. Closing the session with `DELETE`,
or unsubscribing, ends the stream. The event log is bounded at 256 entries;
sequence numbers never repeat within a running server.

## Playbooks

A button may point at a playbook file instead of a single command. A playbook
is a bounded Markdown document: a title heading, a pipe table of variables,
and fenced `trigger` and `action` blocks. Triggers carry a name and a bounded
boolean expression over the variables; actions are studio commands executed
through the same router this plugin uses. The runner is deterministic and
bounded — source length, AST depth, evaluation steps and memory all have
caps — and one malformed playbook fails only itself. The desktop lists the
playbooks it finds in `studio_status` and `studio_export`.

## Security notes

- The endpoint is loopback-only unless remote access is turned on; plain HTTP
  then travels over loopback or the encrypted overlay link. Do not expose the
  port publicly.
- Browser `Origin` headers are rejected; the plugin connects as a native
  client with `Content-Length` and `Authorization: Bearer <secret>`.
- Every name the plugin passes (capture, scene, source, clip, playbook) is
  sanitized server-side to letters, digits, dashes and underscores within 96
  bytes, so a crafted button label cannot escape the data folder.

## Verification

`tests/stream_deck_rpc_harness.rs` in this repository drives the same RPC
surface against a spawned `--serve`: the handshake, the tool list, the
capture start and stop paths, scene and source switching, the mixer, the
encode profile, replay saves from 30 seconds up to an hour and beyond with
canvas resize, the export digest, a playbook run, the event stream and the
auth rejection. Run it with:

```sh
cargo test --test stream_deck_rpc_harness
```