# Premiere ingest

Use the `premiere_ingest` MCP tool or the Premiere ingest panel in Operations.
A request with no arguments returns the catalog. A file path in `input` alone
runs `analyze`. Use `plan` to preview the output frame count before rendering.

## Render linked outputs

Pass these fields as the MCP tool arguments.

```json
{
  "action": "render",
  "input": "D:/rushes/shot01.mp4",
  "output": "D:/edit/shot01.mov",
  "preset": "prores_422_master",
  "frame_rate": "23.976",
  "proxy_output": "D:/edit/shot01_proxy.mov",
  "proxy_scale": "half",
  "output_dir": "D:/edit/stems",
  "stem_layout": "channel"
}
```

On the command line, use `disc-library --premiere-ingest render` followed by
the JSON object as one argument. The command already supplies the action.

- Omit `proxy_output` to skip the ProRes Proxy companion. The default scale
  is one quarter of each picture dimension.
- Omit `output_dir` to skip WAV stems. The default layout keeps the channels
  of each audio track together.
- `frame_rate` accepts any positive finite decimal or rational `num/den` rate
  (for example `12.5` or `24000/1001`) as well as the named preset rates
  (`23.976`, `24`, `25`, `29.97`, `30`, `48`, `50`, `59.94`, `60`, `120`).
- `mkv_metadata_limit_bytes` configures the per-element Matroska metadata read
  limit in bytes (default `67108864` / 64 MiB; `0` lifts the limit; YOLO
  resource mode lifts it automatically) across CLI, MCP, settings
  (`premiere_ingest.mkv_metadata_limit_bytes`), and GUI.
- Use different paths for the source, master and proxy. The returned
  `proxy.relink.master` identifies the full-resolution file.
- For a standalone job, `proxy` uses `output` and `split` uses `output_dir`.

One render decodes the source once. Each output uses the same presentation
order, frame mapping and audio alignment. Two-pass H.264 temporarily stores
the selected YUV 4:2:0 pictures beside the master. Allow about 1.5 bytes per
pixel per selected source picture for this cache, plus space for the outputs.

MOV audio preserves 16-bit and 24-bit integer PCM precision. The muxer
writes little-endian `sowt` or big-endian `in24` with an explicit `enda` flag.
WAV stems use little-endian 24-bit PCM and automatically promote to EBU Tech
3306 RF64 (`RF64`/`ds64`) when a stem exceeds the 32-bit RIFF size limit.

Inputs include QuickTime/MP4, Matroska, and in-house legacy intake containers
(RIFF AVI, IEC 61834 DV25, H.264/AAC FLV, MPEG-2/1 Program Stream / DVD VOB &
IFO, MPEG-TS / M2TS, bare MPEG-1/2 elementary video, and `DISCTAPE1` captures).

## MCP compatibility

Send flat fields for new calls. A string in `input` always denotes a path.
Clients that serialize an entire request can pass it as the sole `request`
field, as an object or JSON text. The legacy single-key form
`{"input":{"action":"status"}}` also works. Only one wrapper level is
accepted. Move any JSON text formerly sent in `input` to `request`.
