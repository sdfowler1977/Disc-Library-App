# Disc Library MCP 0.2

## Services

The Windows desktop serves **23 tools**. It is an MCP client toward a paired worker and an MCP server toward your harness. The Linux processor serves **18 tools** directly. Both expose Streamable HTTP with bearer authentication. Endpoints are /mcp on port 18767 for Windows and 18768 for Linux. Incoming calls require the service's own secret. The two endpoints use independent secrets. The Windows app supports remote connections over Tailscale. Plain HTTP here travels over loopback or the encrypted Tailscale link. Do not expose either port publicly.

Initialize with JSON-RPC 2.0, a clientInfo object, capabilities and protocolVersion 2025-11-25. Versions 2025-03-26 and 2025-06-18 are supported. Send the returned Mcp-Session-Id on subsequent calls. Send notifications/initialized, then tools/list. Use tools/call with params containing name and arguments. Read structuredContent or the JSON in content[0].text. Tool failures return isError. Browser Origin headers are rejected. Native clients should include Content-Length, use POST for requests, and send Accept with application/json and text/event-stream.

Use resources/list and resources/read for **movie://queue**. To stream changes, issue resources/subscribe with that URI and open an authenticated GET on /mcp with the same session ID and Accept set to text/event-stream. When notifications/resources/updated arrives, read the queue again. Unsubscribe with resources/unsubscribe or close the session with DELETE. Periodic polling of get_job_status is also supported. The service does not send data to arbitrary callback URLs.

## Continue Watching and local resume state

The `watch_state` tool accepts the same object as `--watch-state`. Supply
`action`. Resume state is local and anonymous (no viewer names or user
profiles are stored). `library` lists catalog files, `continue` returns
unfinished items in most recently updated order and `history` includes
completed items.

The item actions `status`, `resume`, `watched`, `unwatched` and `update`
take a local `source` path. Add a one-based `title` for a DVD or Blu-ray.
`update` takes an integer `position_ms` within the measured duration and
optionally `threshold_percent` from 0 to 100. The threshold applies when
recording progress. `resume_ms` is zero for a completed item.

`clear` removes saved resume state for one item when `source` (and optional
one-based `title`) is supplied, or clears all saved resume entries when
`source` is omitted.

`resume` opens the saved position and decodes the corresponding picture.
For files the reply includes `start_ms` and the decoded frame's index,
timestamp and dimensions under `playback`. A headless player reports further
progress with `update`. For discs the reply contains the live remote report.
The desktop player continues presenting frames and saving progress itself.

## Autopilot

Use **Operations → Autopilot** or `--autopilot status` to inspect filed plans, pending proposals, export records, and measured compute topology. The CLI and served operation take the same JSON arguments. Choose `propose` to review a recipe before filing it. Use the returned `proposal_id` with `accept` to apply edits. Set `execute` to true to export immediately, or use the `execute` action later with the filed subject.

```json
{"action":"propose","source":"recording.m2v","peer_access":true}
{"action":"accept","proposal_id":"proposal-...","target":"keep","output_format":"mp4"}
{"action":"execute","subject":"recording","output":"review.mov","frame_rate":"24000/1001","crf":19.7}
{"action":"plan","source":"recording.m2v","peer_access":false}
```

For ACP `session/prompt` and A2A `message/send`, send the command as the text of a prompt or message part.

```json
{"operation":"autopilot","arguments":{"action":"plan","source":"recording.m2v","peer_access":false}}
```

The machine running the operation must be able to read the source. Relative paths resolve when the request arrives. Peer suggestions remain `pending_acceptance` until explicitly accepted. A new pending suggestion leaves an already filed recipe available. Use `plan` to file a local recipe directly. If a peer refines that recipe, `plan` returns the proposal for review.

Video exports support MP4, MOV and MKV. Soundtrack exports support WAV, FLAC, M4A and AC-3. The output extension selects the container and must agree with any explicit `output_format`. Leave the frame rate blank to inherit the recipe. For a specific cadence, enter a decimal or a fraction such as `30000/1001`. Existing outputs are never replaced.

The engine stages media beside the requested destination and checks the container and tracks before publication. The response includes the output path, size, SHA-256 and any measured quality metrics. If conversion fails, the previous filing and pending proposal remain available for retry. An edit made during execution creates a reversible filing. Use `{"action":"undo"}` to restore the preceding recipe. Undo preserves exported media and user files.

Set the default under **Settings → Disc, Tape & Compute** or with `--settings-set 'autopilot={"peer_access":false}'`. An explicit request takes precedence over `DISC_LIBRARY_AUTOPILOT_PEER_ACCESS` and the saved preference. If peer access is off or no peer can answer, the local deterministic advisor chooses the plan using the measured host compute topology.

## Tool sequence

| Tool | How to use it |
| --- | --- |
| get_capabilities | Check protocol versions, chunk size, transfer routes and the advertised tools. |
| list_drives, scan_disc | Use a drive_id returned by the Windows app. Inspect numbered features, duration and review status. |
| list_upscalers, probe_worker | Inspect configured engines. Use probe_worker on the desktop for live negotiation with the paired endpoint. |
| get_configuration, set_configuration | Read applied settings. On Windows change height, engine, device or hardware for new jobs. Height is 0, 1080 or 2160. |
| begin_upload | Supply size in bytes, sha256 in hexadecimal and extension without a dot. Save upload_id. Repeat with that same identity and upload_id to recover offset. |
| upload_video | Supply upload_id, offset and a standard base64 data string. Maximum decoded chunk is 4 MiB. Wait for the returned offset. |
| finish_upload, get_movie_info | Supply upload_id to verify the complete digest and then probe the media. |
| start_conversion | On Windows supply exactly one upload_id or drive_id, plus title and optionally feature, height, engine, hardware and device. On Linux supply upload_id, width and height. |
| request_upscale | On Windows supply upload_id, title, height, engine and device. On Linux supply upload_id, width, height, engine and device. Use even dimensions. |
| movie_queue, list_jobs, get_job_status | Read the desktop summary or use paginated listing and per-job status. Progress is a fraction within the current phase. |
| pause_job, resume_job, cancel_job | Supply job_id. Changes take effect at processing boundaries. Already-running codec calls may need time to return. |
| review_job | Windows can retry a stopped job or supply title, feature and an optional paired upload_id. |
| validate_output | Supply job_id after Saved. Verify the geometry, codecs, duration, size and SHA-256. |
| download_video | Supply job_id, offset and length in bytes. Decode data from base64 and continue from next until eof. Confirm the final digest. |
| discover_services | Browse the local _disc-library._tcp.local. namespace for three seconds. Treat results as untrusted until independently paired. |

The desktop supports standard, adaptive, realesrgan and exchange. Paired Real-ESRGAN supports cpu, cuda:0 or cuda:1. Device selection is explicit. Separate jobs may use separate GPU lanes. The exchange option supports external programs following the file contract. A queue ID is specific to the service that created it.

## Large transfers

For binary upload use PUT /video/upload/{upload_id} with Upload-Offset and Content-Length, then finish_upload through MCP. For binary download use GET /video/output/{job_id} with a bounded Range header such as `bytes=0-4194303`. Maximum request or response range is 4 MiB. Use the same bearer token. Each upload can contain up to 128 GiB. Resume with the same identity. Invalid offsets are rejected. Check the status and hash before using a file.

The paired client performs capability negotiation and uses the binary routes when available. It can also transfer chunks using tools. Future workers need to implement these media tools and result fields. A generic language model alone does not process frames.

## Bundled command-line client

A private .peer file contains an IPv4 address with port on line one and the 64-character bearer token on line two. Never put a token in a command-line argument. The existing Surface pairing is for Bodhi. To access the desktop with this client, use a separate .peer file with 127.0.0.1:18767 and the key copied from Connections.

```powershell
$peer = Join-Path $env:LOCALAPPDATA 'DiscLibrary\worker.peer'
.\disc-client.exe $peer list
.\disc-client.exe $peer call list_upscalers '{}'
.\disc-client.exe $peer render '.\Connection test (2026).mp4' '.\New result.mp4' 384 216 realesrgan cpu
.\disc-client.exe --discover
```

The render command targets a processing node. It writes the result and uses a .transfer sidecar for resumption. The desktop can run without its window using --serve after enabling MCP in Connections. This mode serves the applied queue settings and MCP calls. Use the GUI for insertion and recording-folder automation. Do not launch two listeners on the same port.

Protocol references include [MCP transports](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and [MCP resources](https://modelcontextprotocol.io/specification/2025-11-25/server/resources).


## Web page sources

Use `web_page` through the served tool or pass the same JSON to `--web-page`.
The Operations panel exposes Status, Negotiate, Inspect and Render. For example,
this request negotiates the content features needed by a local overlay.

```json
{"action":"negotiate","required_capabilities":["object_embed","webgl_cpu_clear_readback","webgpu_cpu_pass_clear","in_document_ordered_data_channels","single_service_worker_per_render","indexeddb_json_object_stores","woff","woff2"]}
```

The contract lists the operations available to page scripts. A request that
requires `webgl`, `webgpu`, `webrtc`, `service_workers` or `indexeddb` fails
negotiation, even when mixed with supported capabilities or saved in a scene
descriptor. Check `contract.capability_details` for the worker lifetime,
events, database key and value types, and object store methods before choosing
the specific capabilities the page needs.

* Object data and embed sources use the page's resource policy. They accept
  images, media frames and nested documents. An unreadable object displays its
  fallback children. External executable plugins cannot run.
* `webgl_cpu_clear_readback` covers color clears and RGBA byte readback.
  `webgl_cpu_solid_triangles` draws triangle lists and strips from float
  positions passed through to clip space. The fragment shader assigns one
  constant color. It can combine numeric scalars and four-component vectors
  using parentheses and the arithmetic operators `+`, `-`, `*` and `/`.
  Unsupported expressions fail compilation and prevent linking.
* `webgpu_cpu_pass_clear` covers canvas configuration and queued render pass
  clears. `webgpu_cpu_literal_solid_triangles` draws triangle lists with
  vertex-indexed literal positions and a constant fragment color. General
  shaders, compute passes and hardware execution are unavailable.
* `in_document_ordered_data_channels` delivers ordered messages between
  two script peers in the same document during a render. The page can use
  `RTCPeerConnection` for this local exchange. The `sdp` field carries an opaque
  document-local reference. No remote signaling, network transport or media
  connection is available.
* `single_service_worker_per_render` supports one active worker per document.
  A successful registration replaces the previous worker. The worker handles
  install, activate and scoped fetch events during the render. Its responses
  can supply text or JSON to page fetches. No worker stays running afterward.
* `indexeddb_json_object_stores` stores JSON records by string or finite
  numeric key. Database names are scoped by network origin or canonical
  local directory. Writes persist under the application data directory.
  Transactions support read-only and read-write access, object store creation
  during upgrades, and abort. Object stores support `get`, `put`, `add`,
  `delete`, `clear`, `count`, `getAll` and `getAllKeys`. Indexes, cursors,
  compound keys and non-JSON records are unavailable.
* Font faces accept raw TrueType, WOFF and WOFF2 with TrueType outlines.
  Collections use the first TrueType face.
* The JavaScript setting controls page scripts, including script-driven
  graphics, peers, workers and storage. Embedded images and font loading also
  work with scripting disabled. The fetch timeout includes DNS resolution.

Inspect `warnings`, `script_errors` and `console_logs` for per-page diagnostics.
WebGL and WebGPU attachments share the page's active memory budget through
compositing. If an attachment cannot fit, the context request raises a script
error and later scripts can still run.
A missing top-level input returns an operation error. A failed subresource
does not disable the renderer.
