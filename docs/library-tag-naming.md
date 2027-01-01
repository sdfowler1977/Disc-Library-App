# Library tag naming rules

Open Operations, choose Library tag naming rules, select Rules and run the operation. Back and Next page through the rule IDs, names, scopes, descriptions and templates. In Preview or Configure, enter rule IDs separated by commas or spaces. The first rule matching a file wins. Preview and Apply use the same ordered preflight. Apply changes files only after the entire preflight succeeds. Review the result again if another process changes the library between requests.

For example, send this JSON through the library_tag_naming tool or pass it to the --library-tag-naming command.

```json
{
  "action": "preview",
  "root": "Media",
  "rules": ["series_show_episode_ids", "movie_title_year_ids", "music_artist_album_track_title"],
  "collision": "fail",
  "folders": "rule"
}
```

## Fields

* Music uses embedded title, artist, album, track and year in preference to individual filename fields. The album artist can supply a missing artist. The additional fields are `{album_artist}`, `{disc}` and `{genre}`. The tag readers handle ID3, FLAC and Ogg comments, MP4 items, Matroska audio tags and WAVE INFO or ID3 chunks. A track titled Dawn with track number 3 renders as `03 Dawn` with `{track:02} {title}`. A separator inside embedded text becomes an underscore in a path. The original tag text remains in the plan.
* Series rules use `{episode_label}` for a complete episode expression including ranges, repeated episodes, additional seasons and parts. For example, `S01E05-E08S02E01-E04` preserves both ranges. `{season}` and `{episode}` name the first marker and `{episode_end}` the last additional episode. `{part}` carries the part number or letter. A dated episode uses `{date}` in year-month-day form and its default folder uses the year in place of a season. Period-separated year-first and day-first dates are accepted. Use `{showtitle}` for the series name, including a name inherited from a show directory above a season directory.
* `{provider}` and `{provider_id}` identify the first provider pair at the nearest level, starting with the filename. `{provider_ids}` keeps that level's full groups, including leading zeroes and brackets. `{movie_provider_ids}`, `{show_provider_ids}`, `{season_provider_ids}`, `{episode_provider_ids}` and `{file_provider_ids}` allow explicit placement. The keys `{imdbid}`, `{tmdbid}` and `{tvdbid}` select individual identifiers. The two rules ending in `_ids` include identifiers automatically. For example, `Voyage [tvdbid-007]/Season 04 [tmdbid-005]/S04E01 [imdbid-tt001].mkv` has distinct show, season and episode identifiers. No network lookup is involved.
* Other available fields are `{kind}`, `{title}`, `{year}`, `{artist}`, `{album}`, `{track}`, `{resolution}`, `{resolution_p}`, `{hdr}`, `{codec}` and `{channels}`. Custom templates control exactly which values are included. A missing field can leave an empty name, which preflight refuses.

## Scheduling and collisions

The scanner sorts siblings and visits directories in path order. It reads and renders each file on a reusable worker. With the [standard synchronous channel](https://doc.rust-lang.org/std/sync/mpsc/fn.sync_channel.html), a buffer of 0 pairs each send with its receiver. This keeps one file in flight per worker without a backlog of tagged files. The operation retains pending sibling paths, destination claims and the requested response. The response still grows with the file count. Metadata readers consult the shared resource policy and seek past sound data. Preview and Apply do not read the preset store.

Under the rename policy the first occupied name gets suffix ` (1)`, then the counter advances by 1 until a free name is found. This follows the original collision contract in the naming E2E suite. Skip leaves a source alone. Fail refuses the request before any move. Each successful move uses an exclusive filesystem rename. A target created after preflight causes a reported move failure and remains untouched.

## Format and numeric references

| Input | Reference values |
| --- | --- |
| Settings and request schema | The settings registry and Config default use workers 0 for automatic CPU selection. Positive counts are user choices. The shared net::matches_schema_type default is 1 byte for a nonempty path, preset or rule ID. The separator and both templates explicitly allow 0 bytes to accept empty overrides. |
| Series and music display | The [episode naming examples](https://kodi.wiki/view/Naming_video_files/Episodes) use S01E02 and give ep01-ep04 season 1. The [show directory examples](https://jellyfin.org/docs/general/server/media/shows/) use Season 01 and specify letter parts a through d. The [track naming example](https://community.metabrainz.org/t/newbie-needs-a-simple-file-naming-script/607497) pads track numbers to 2 places. All three widths are minimum display widths of 2. Longer numbers remain intact. |
| Air dates | [RFC 3339 sections 5.6 and 5.7 and Appendix C](https://www.rfc-editor.org/rfc/rfc3339) give 4 year digits and 2 digits each for month and day. Months 01 through 12 start at day 1. April, June, September and November end at 30. February ends at 28 or 29, and other months at 31. Leap years are divisible by 4 except centuries divisible by 100 but not 400. |
| Picture geometry | Bare 1280x720, 1920x1080, 3840x2160 and 7680x4320 are picture dimensions under BT.1543, BT.709 and BT.2020. An explicit S and E marker avoids this ambiguity. |
| WAVE | The [RIFF layout](https://learn.microsoft.com/en-us/windows/win32/xaudio2/resource-interchange-file-format--riff-) uses 4-byte identifiers and little-endian 4-byte lengths. The file header is 12 bytes with WAVE at offset 8. Each chunk header is 8 bytes. Odd bodies have 1 byte of padding for 2-byte alignment. |

The background on [file tags](https://kodi.wiki/view/Music_tagging) and [movie and series provider groups](https://jellyfin.org/docs/general/server/media/movies/) describes the input conventions.
