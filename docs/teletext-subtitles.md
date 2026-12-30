# Teletext subtitles

Open **Operations → Teletext subtitles** and choose a transport recording. **Subtitle pages** lists the page numbers, languages, PIDs, hearing-impaired services and cue counts found in the recording. Choose **Subtitle file** to export one service or **Embedded track** to add that service as DVB timed text in a new transport stream. Enter a separate output path. A successful export replaces an existing regular file at that path. Cancelling or failing leaves it unchanged.

The command and the served tool `teletext_subtitles` read the same request fields. For example, these commands list the pages, export an English service and add a German track.

```sh
disc-library --teletext-subtitles inspect '{"source":"recording.ts"}'
disc-library --teletext-subtitles extract '{"source":"recording.ts","page":888,"language":"eng","format":"vtt","output":"english.vtt"}'
disc-library --teletext-subtitles embed '{"source":"recording.ts","language":"deu","output":"subtitled.ts"}'
```

| Field | Behavior |
| --- | --- |
| `action` | `inspect`, `extract` or `embed`. If omitted, a supplied output selects extraction. |
| `source`, `output` | Local paths. Inspection only needs the source. Both writing actions require an output. |
| `page`, `pid` | Decimal page 100–899 and elementary stream PID 32–8190. Zero selects automatically. Automatic selection prefers a named, signalled service and then ordinary subtitles before hearing-impaired subtitles. |
| `language` | `auto` or an ISO 639-2 code. A supplied code selects the matching service or labels an untagged service. |
| `charset` | `auto` uses page and magazine designations, national option bits and language. An ISO 639-2 code such as `fra`, `rus` or `ell` overrides the character set without changing the language label. |
| `boxes` | `auto` uses boxed text when present, `boxed` requires boxes, and `all` includes unboxed visible rows. |
| `format` | UTF-8 `srt` (default), `vtt` or `ttml` for subtitle files. |
| `timeline` | `media` uses the first audio/video timestamp in the selected program, with program clock fallback. `pts` keeps the unwrapped presentation clock for sidecars. Embedding always follows the source clock. |
| `final_hold_ms` | Duration after the final refresh if no removal was received. Defaults to 3000 ms. Explicit clears and replacements take precedence. |
| `output_pid` | New DVB timed-text PID for embedding. Zero finds a free PID. |
| `workers`, `resource_mode` | Zero uses available CPU parallelism. An explicit worker count sets the budget without a core-count clamp. Resource mode is `auto` (inherit), `standard`, `performance` or `yolo`. |

Save preferences under the `teletext_subtitles` setting, for example `disc-library --settings-set 'teletext_subtitles={"format":"ttml","workers":4}'`. Request fields override saved settings. Paths and actions are always supplied per operation.

The reader accepts 188-byte TS, 192-byte M2TS and 204/208-byte packets with parity trailers. It reassembles program tables and private PES packets. Page state is independent per PID and magazine. Equal page refreshes extend a cue. Erasure, inhibited display and replacements close it. Cues retain 90 kHz ticks until serialization, including across the 33-bit clock rollover. If a PES omits its timestamp, the reader uses the most recent program clock reference. A stream without usable timing cannot produce timed subtitles. A backwards timestamp excludes the affected page from automatic selection.

Character decoding handles Latin national options, Cyrillic, Greek, Hebrew, Arabic, a secondary alphabet and character replacements from enhancement packets. Each cue preserves a typed line-and-span presentation model covering row/column coordinates, Level 1 spacing colors, backgrounds, flash and double height/width/size attributes, Level 2.5 X/26 non-spacing foreground/background/full-screen/full-row colors, underline, invert, conceal and boxing attributes, X/28/0, X/28/4, M/29/0 and M/29/4 12-bit CLUT palettes, colour-table remapping and black-background substitution, and Level 3.5 X/26 font styles (proportional spacing, bold, italics and multi-row extension). Mosaic graphics are omitted. TTML sidecars and embedded DVB TTML segments emit W3C IMSC 1.0.1 Text Profile `<styling>` and positioned `<layout>` regions on a `40 24` cell grid (capped at four simultaneously active regions per ETSI EN 303 560) with per-span `tts:color`, `tts:backgroundColor`, `tts:fontFamily`, `tts:fontSize`, `tts:fontWeight`, `tts:fontStyle`, `tts:textDecoration` and `tts:direction`. WebVTT and SubRip exports also preserve non-default color, bold, italic and underline styling. On Linux the panel shows first-cue timing and previews the text when the built-in font covers the characters. The command report and exported files retain the Unicode text and structured span presentation data.

Embedding writes 188-byte TS, preserving the original audio, video, timing and other stream payloads. It requires a usable program map with space for another stream. The selected program map gains a timed-text descriptor and a new PID carrying uncompressed TTML documents. The original teletext remains available. Playback of the new track requires DVB TTML support.

Use **Cancel** during a running conversion to discard the staged file. The converter writes beside the destination and publishes the completed file in one rename. It refuses source aliases, including hard links, and occupied output PIDs.

## Research references

- [ITU-T H.222.0](https://www.itu.int/rec/T-REC-H.222.0/en) defines the transport and PES syntax, continuity, program clock and PTS.
- [ETSI EN 300 468, teletext descriptor and table 102](https://www.etsi.org/deliver/etsi_en/300400_300499/300468/01.19.01_60/en_300468v011901p.pdf) supplies language, page and subtitle-type signalling.
- [ETSI EN 300 472, clause 4](https://www.etsi.org/deliver/etsi_en/300400_300499/300472/01.04.01_60/en_300472v010401p.pdf) specifies the DVB data identifier, framing, transmission order and 44-byte units.
- [ETSI EN 300 706, clauses 7–9, 12 and 15](https://www.etsi.org/deliver/etsi_en/300700_300799/300706/01.02.01_60/en_300706v010201p.pdf) defines page boundaries, error correction, control codes, enhancements and national character repertoires.
- [ETSI EN 303 560, clause 5.2](https://www.etsi.org/deliver/etsi_en/303500_303599/303560/01.01.01_60/en_303560v010101p.pdf) specifies timed-text signalling, segment timing, checksums and maximum activation.
- [SubRip file structure](https://loc.gov/preservation/digital/formats/fdd/fdd000569.shtml), [WebVTT cue syntax](https://www.w3.org/TR/webvtt1/) and [IMSC text profile](https://www.w3.org/TR/ttml-imsc1/) guide text serialization.
