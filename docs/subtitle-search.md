# Subtitle search

Open **Library → Subtitles**, select a catalog item, or open **Subtitle search** in Operations and choose a video file. Enter a local catalog path or a compatible service URL, choose a language, and select **Find subtitles**. Online lookup starts off. Enable it only for a service you trust. A local catalog works offline.

Use **Options** to set file matching, the response size limit, timeouts, workers and resource mode. Compare release names and file matches, then select a row. **Download** shows the selected ID. Choose **Sidecar** for the original subtitle file or **Embed** for a new movie with an additional selectable timed-text track. Leave the output blank to save beside the source. Select **Save subtitles** and use **Preview subtitles** to check timing and toggle visibility.

If no results match, check the title and language, enter `0` for any year, or change **Exact file only** to **Prefer exact file**. A new search never downloads a track automatically.

## Command line and RPC

The following commands use the sample catalog below. Run them from the directory containing `video.mp4`, `subtitles.json` and `wide.srt`.

```sh
disc-library --subtitle-search search '{"source":"video.mp4","service":"subtitles.json","title":"Night & Day","year":2024,"language":"fr"}'
disc-library --subtitle-search download '{"source":"video.mp4","service":"subtitles.json","title":"Night & Day","year":2024,"language":"fr","match_id":"wide","delivery":"sidecar"}'
disc-library --subtitle-search download '{"source":"video.mp4","service":"subtitles.json","title":"Night & Day","year":2024,"language":"fr","match_id":"wide","delivery":"embed","output":"translated.mp4"}'
```

With a paired server, use `disc-library --studio CONNECTION_FILE subtitle_search JSON` or call the served `subtitle_search` tool. Include `action` in the argument object. Paths refer to the host that runs the operation.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "subtitle_search",
    "arguments": {
      "action": "search",
      "source": "video.mp4",
      "service": "https://subtitles.example/search",
      "online": true,
      "title": "Night & Day",
      "year": 2024,
      "language": "fr",
      "identity": "prefer"
    }
  }
}
```

Search returns `status` of `matches` or `no_matches`, a readable `message`, the resolved query and a `matches` array. Each match includes its ID, title, year, language, release, format and `exact_file` flag. To download, repeat the same query with `action` set to `download` and pass the selected `id` as `match_id`. The operation checks that ID against fresh matches before fetching the subtitle. A successful save returns `status` of `saved`, `output` and the cue count. Missing files, unavailable services, stale selections and invalid subtitle data produce operation errors.

## Parameters

| Field | Behavior |
|---|---|
| `source` | Required path to an existing video with a readable duration. |
| `title`, `year` | Blank fields use movie tags, then the file name, including a trailing four-digit ISO 8601 year `(YYYY)` in parentheses. A year of zero removes the year filter. Title comparison ignores case and separates words at punctuation. |
| `language` | Defaults to `en`. A primary code allows regional variations. A specific tag such as `pt-BR` requires that variation. Tags are validated against the RFC 5646 (BCP 47) section 2.1 grammar: standard `langtag` forms (`2*3ALPHA ["-" extlang]` with 1–3 three-letter extended language subtags, `4ALPHA`, or `5*8ALPHA` primary language, followed by optional `script` (`4ALPHA`), `region` (`2ALPHA` or `3DIGIT`), non-duplicate `variant` (`5*8alphanum` or `DIGIT 3alphanum`), non-duplicate `extension` (`singleton 1*("-" 2*8alphanum)`), and `privateuse`), standalone private-use tags (`x-` followed by one or more `1*8alphanum` subtags), and registered RFC 5646 grandfathered tags. Subtags are hyphen-separated per RFC 5646; underscores (`_`) are accepted on input and normalized to hyphens as an input convenience. |
| `service`, `online` | A local JSON file or an HTTP(S) search endpoint. Network requests require `online: true`. No service is preselected. |
| `identity` | `prefer` ranks exact files first and excludes conflicting fingerprints. `require` also excludes records without a fingerprint. `off` skips fingerprinting and omits both file fields from network requests. Title, language and any specified year still apply. |
| `workers`, `resource_mode` | Zero uses all available CPU cores. Positive values set the worker count. Modes are `auto` (application settings), `standard`, `performance` and `yolo`. |
| `timeout_ms`, `max_bytes` | The socket timeout defaults to 15000 ms (minimum 1 ms). Zero bytes follows the active memory policy (1/12 of the system memory ceiling in bounded modes, uncapped in YOLO mode). A positive size sets a limit per response, including the catalog, and is applied exactly as requested rather than reduced to the memory policy. |
| `match_id`, `delivery` | Downloads require a match ID. Delivery defaults to `sidecar`. Use `embed` for a new movie. |
| `output`, `overwrite` | The default name uses the movie stem, matched language and extension, such as `video.fr.srt` or `video.fr.mp4`. Specify a separate file with the corresponding extension. Replacing an existing file requires explicit permission on that download. |

Use the `subtitle_search.` prefix in Settings for `service`, `online`, `language`, `identity`, `workers`, `resource_mode`, `timeout_ms`, `max_bytes` and `delivery`. For example, `disc-library --settings-set subtitle_search.online=false` disables online lookup by default. Explicit request values take priority.

## Catalog and service format

A local catalog and a successful HTTP search response use the same UTF-8 JSON format (maximum JSON nesting depth 3: root object, `matches` array, and flat match record object with scalar fields). The top level may also be the array itself.

```json
{
  "matches": [
    {
      "id": "wide",
      "title": "Night & Day",
      "year": 2024,
      "language": "fr",
      "release": "Wide",
      "format": "srt",
      "url": "wide.srt"
    }
  ]
}
```

Each ID must be unique and stable. The `release`, `year` and `moviehash` fields are optional. A filtered year must be present and equal. For local catalogs, `url` is a relative file inside the catalog directory. To try the example, save the following as `wide.srt` beside the catalog.

```text
1
00:00:00,125 --> 00:00:00,685
Voilà!
```

Online search sends a GET with percent-encoded `title` and `language`, plus `year` when known (`0..=4,294,967,295`, `u32::MAX`). With file identity enabled, it includes `moviebytesize` and `moviehash`. The fingerprint is the size plus the little-endian 64-bit words of the first and last 65,536 bytes (64 KiB), summed modulo 2⁶⁴ and written as 16 hexadecimal digits. Clips smaller than 131,072 bytes (128 KiB) use `sha256:` followed by the whole-file digest. The service receives no video content or local path. Only the chosen subtitle is fetched, using GET on a relative URL or a URL at the same origin. Return HTTP 200 with an uncompressed UTF-8 body. Redirects and embedded URL credentials are unsupported.

Sidecars retain the supplied SRT, VTT, ASS, SSA or TTML bytes after validation. For non-fragmented MP4, M4V and MOV files, embedding adds a plain `tx3g` timed-text track with a 1000 Hz millisecond clock (up to `u32::MAX`, 4,294,967,295 ms per ISO/IEC 14496-12:2026 Clauses 8.2.2 `mvhd`, 8.3.2 `tkhd` v0, 8.4.2 `mdhd` v0 duration, and 8.6.1.2 `stts` 32-bit `sample_delta`; standard 32-bit box sizes up to `u32::MAX` per Clause 4.2), 16-bit UTF-8 sample text length (up to `u16::MAX`, 65,535 bytes plus a 2-byte big-endian length prefix per RFC 4396 / 3GPP TS 26.245), and clears gaps between cues. Original tracks and metadata remain in place in the new movie, including existing subtitles. In the preview viewport, subtitle overlays lay out within the actual viewport's 90% title-safe rectangle (5% inset margin per edge per ITU-R BT.1845-1 / EBU R 95 / SMPTE ST 2046-1), wrap words to measured pixel width using the rasterizer's font metrics without truncating text, start at `5vh` font height (5% of viewport height per W3C WebVTT §6.1, matching 18 px at 360p and `tx3g` `fontSize = 18`) with `1/15` safe-title line height (CTA-708 / 47 CFR §79.102(e)), step down to the `32/42` Small pen size when needed (never below the 9 px 1:1 bitmap cell / 50% minimum scale of 47 CFR §79.103(c)(1)), and paginate longer active cues across readable pages with Prev/Next controls so no cue text is dropped or allowed to overflow. Use a sidecar to keep format-specific styling or for other containers. A temporary file is written and synced before publication. Cancellation and failed writes leave the destination untouched.

## Standards references

- The [ISO 639-2 language code list](https://www.loc.gov/standards/iso639-2/php/code_list.php) identifies the primary language of the track.
- The [ISO/IEC 14496-12:2026 base media file format (8th edition)](https://www.iso.org/standard/85596.html) defines the 32-bit standard `Box.size` (Clause 4.2), `mvhd`/`tkhd` v0 durations (Clauses 8.2.2, 8.3.2), `mdhd` v0 duration (Clause 8.4.2), and `stts` `sample_delta` ranges (Clause 8.6.1.2, `u32::MAX`).
- [RFC 5646](https://www.rfc-editor.org/rfc/rfc5646) (BCP 47) section 2.1 defines the `Language-Tag` (`langtag` / `privateuse` / `grandfathered`) grammar, section 2.2.5 prohibits duplicate variant subtags, and sections 2.2.6 and 2.2.9 prohibit duplicate extension singletons.
- [RFC 4396](https://www.rfc-editor.org/rfc/rfc4396) and [3GPP TS 26.245](https://portal.3gpp.org/desktopmodules/Specifications/SpecificationDetails.aspx?specificationId=1427) describe timed-text (`tx3g`) samples (16-bit length prefix, up to 65,535 UTF-8 bytes per sample) and clearing displayed text.
- [W3C WebVTT](https://www.w3.org/TR/webvtt1/) section 6.1 defines the default `5vh` subtitle font height relative to viewport height.
- [ITU-R BT.1845-1](https://www.itu.int/rec/R-REC-BT.1845) defines the 90% safe-title area (5% margin per edge) for 16:9 television pictures.
- [CTA-708 / FCC 47 CFR §79.102–79.103](https://www.ecfr.gov/current/title-47/chapter-I/subchapter-C/part-79) defines the 15-row safe-title caption height, `32/42` Small pen size scaling, and 50% minimum caption font scale.
