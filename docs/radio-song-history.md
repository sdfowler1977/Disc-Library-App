# Radio song history

In Operations, choose **Radio song history**. The history remembers every
song that played on a station: the station, the title, the artist and the
start and end times. Songs arrive on their own when a radio recording or a
live capture announces new metadata, and you can also record a song by hand.
Browse the history with **List**, find entries with **Search** or **Filter**,
and write the result to a file with **Export**.

When a recording or buffer file still exists, **Save audio** copies it
into the history. Select **Replace** if the entry already links to a recording.

## Command and RPC

Pass the same fields to the `radio_song_history` tool or the command. The
action defaults to `status`. The command accepts an action before the JSON
object or an `action` key inside it.

```sh
disc-library --radio-song-history status
disc-library --radio-song-history record '{"station_id":"jazz-fm","title":"So What","artist":"Miles Davis","started_epoch_secs":1735689600,"ended_epoch_secs":1735689780}'
disc-library --radio-song-history list '{"limit":20}'
disc-library --radio-song-history search '{"query":"jazz"}'
disc-library --radio-song-history export '{"output":"history.json"}'
disc-library --radio-song-history save_audio '{"entry_id":1,"audio_path":"recordings/jazz-fm/0001.flac"}'
disc-library --radio-song-history prune '{"retention_seconds":604800}'
disc-library --radio-song-history filter '{"query":"jazz","workers":4}'
```

| Saved control | Default | Meaning |
| --- | ---: | --- |
| `radio_song_history.retention_seconds` | 0 | Keep entries whose playback ended within this many seconds. Zero keeps every entry. |
| `radio_song_history.keep_audio` | false | Copy the audio of songs added to the history instead of only linking it. |
| `radio_song_history.workers` | 0 | Workers for the history scans, audio copies and pruning. Zero uses the automatic multicore count. |

Retention is the only aging rule. For list, search and filter, omitting
`limit` or passing `0` returns all matching entries from `offset` (default
`0`). A positive limit returns up to that many entries. Per-run fields
override the saved controls.

**Recorder compatibility.** The legacy `--radio-recorder history` command
and the `radio_recorder` tool's `history` action now return **all entries
by default**. The previous default of 100 and ceiling of 2,000 no longer
apply. Use `{"limit":25}` for the newest 25 entries or `{"limit":0}` for
all. The response gives the returned `count` and the full `total`.

| Action | Purpose | Fields |
| --- | --- | --- |
| `status` | Entry counts, retained audio size, store path, effective retention. | `retention_seconds`, `keep_audio` |
| `record` | Add one song. | `title` (required), `station_id`, `station_name`, `url`, `artist`, `album`, `genre`, `started_epoch_secs`, `ended_epoch_secs`, `duration_seconds`, `audio_path`, `source`, `wishlist_matched`, `retention_seconds`, `keep_audio` |
| `list` | Newest first. | `offset`, `limit` |
| `search` | Match title, artist, album, station name, genre or stream URL. | `query`, `offset`, `limit` |
| `filter` | Narrow by station, genre, time window, audio state or text. | `station_id`, `station_name`, `genre`, `query`, `from_epoch_secs`, `to_epoch_secs`, `wishlist_matched`, `has_audio`, `audio_saved`, `offset`, `limit` |
| `export` | Write all matching entries as JSON. | `output`, `overwrite` plus the filter fields except `offset` and `limit` |
| `save_audio` | Attach a retained recording or buffer to an entry. | `entry_id`, `audio_path`, `move`, `replace` |
| `prune` | Drop entries outside the retention window. | `retention_seconds`, `now_epoch_secs` |
| `remove` | Drop one entry. | `entry_id`, `remove_audio` |
| `clear` | Drop every entry. | `remove_audio` |

Every action also accepts `workers`. Search, filter and export use the same
`query` substring match across title, artist, album, station name, genre
and stream URL, ignoring ASCII case. Use `station_id` for an exact station
ID filter.

An unknown action or field is refused before anything is written. A record
without a title, an export without an output path or a search without a
query is refused with a message naming what is missing.

`prune`, `remove` and `clear` normally release owned audio for retired
entries. Pass `remove_audio: false` to `remove` or `clear` to leave the
files in place.

## Workers

The history spreads its independent work over the CPU cores by default. A
scan, an export, a prune and a batch of kept audio copies run on a bounded
pool of workers, and the results are assembled in the original order, so the
answer never depends on the worker count.

`workers` overrides the count for one request, and
`radio_song_history.workers` sets it for the whole installation. An explicit
count wins over the saved one. A count of zero is treated as no explicit
count, so the saved count applies and, when none is saved, the automatic
count applies; the history is never left running on no workers at all. The
automatic count follows the host's usable cores and the active resource mode,
the same way the rest of the library scales its parallel work. The pool
uses at most the number of items. A single item or a single worker needs
only one execution thread.

## Storage and audio ownership

The history is one JSON document, `radio_song_history.json`, inside the
radio state directory (`radio-podcast` under the data directory). Both
`radio_song_history` and `radio_recorder history` read and write this same
store, so recordings from every radio route and `remove`, `prune`, and
`clear` operations stay consistent across both surfaces. If an older
`radio_history.json` exists and `radio_song_history.json` has not been
created yet, the existing entries are loaded from `radio_history.json` and
persisted into `radio_song_history.json` on the next write.

The history copies audio into the sibling `song-audio` directory. The
entry number is padded to at least six digits and never shortened. The
artist and title use the recorder's `slug_id` filename format (up to 48
characters or a 12-digit hexadecimal fallback). The full metadata stays
in the store. Collision suffixes advance to the counter's `u64::MAX`.

A copy the history owns is removed together with its entry by prune, remove
or clear. A path the history does not own — the absolute path of a recording
— is a reference only. Removing the entry leaves the recording in place.
The `has_audio` filter matches either an owned copy or a linked recording
path. The entry's `audio_saved` field is true only
when the history owns a saved copy (whether kept at record/append time via
`keep_audio` or attached later via `save_audio`). `save_audio` copies the
source into the history by default. Explicitly choosing `move` consumes
the supplied source afterwards. Choosing `replace` swaps audio an entry
already has and removes only a previous owned copy.

### When an owned copy cannot be deleted

- `remove` deletes the owned copy first. If the copy cannot be deleted, the
  action fails with the reason, the entry stays in the history and the file
  stays on disk. If the file was already missing, removal succeeds with
  `removed_audio: false`. Unlinking an empty file returns `removed_audio: true`.
  Both cases report zero `removed_audio_bytes`.
- `record` (automatic pruning), `prune` and `clear` report `entries` as the
  total left in the store. **`retained` counts only entries kept because
  deleting their owned audio failed.** Each such entry appears in
  `audio_removal_failures` with its ID and the reason. With retention
  disabled and one song present, pruning returns `entries: 1`, `pruned: 0`
  and `retained: 0`. The `pruned` or `removed` count covers entries retired,
  and `removed_audio_bytes` sums the sizes of files actually unlinked.
- `save_audio` with `replace` deletes the previous owned copy before the
  entry points at the new one. If that deletion fails, the fresh copy is
  dropped again, the entry keeps the audio it had and the source is left
  untouched.

## Automatic entries

Songs that arrive on their own — from a recording, a scheduled recording, a
live capture or a station recording — carry the station they came from, so
the history can be filtered by the same id the user knows the station by.
The station id travels with the request that starts the recording: the
`radio_recorder` `record`, `record_multi` and `schedule_add` actions accept
`station_id`, the `radio_recorder record_station` route takes it from the
station it resolves, and the live capture takes it from the catalog entry or
the request. A station that is only known by its stream URL has no id and
stores an empty one.

With `keep_audio` off, automatic entries include the recording's absolute
path in `audio_path` alongside the metadata and timing. They match
`has_audio: true` and report `audio_saved: false`. To keep an owned copy
later, call `save_audio` with that path and `replace: true`. A manual
`record` with `keep_audio` off stores only metadata and timing.

With `keep_audio` on, automatic entries normally point to an owned copy.
If copying fails, the song still lands in the history without audio and
can use `save_audio` later. Parallel recording workers serialize appends.
The recording or capture reports a failed history write.

## Numeric ranges and timing

The history uses unsigned integers for IDs, Unix seconds, durations,
offsets, limits and worker counts. The schema minimum is `u64::MIN` (0).
Calculated times, durations and retention cutoffs saturate at the unsigned
endpoints, 0 and `u64::MAX` (18,446,744,073,709,551,615). Epoch zero is
1970-01-01 00:00:00 UTC. Pruning compares each end time with the reference
time minus the retention window and keeps entries exactly on the boundary.

Recorded songs carry the wall-clock window of their playback. The radio
recorder stamps each split track when its metadata changes; live capture
derives per-segment windows from the announced bitrate using the exact
SI/IEC unit conversion (`1 kbps = 1000 bits/s ÷ 8 bits/byte = 125 bytes/s`),
falling back to proportional shares of the capture window, clamped inside
the measured capture window `[window_start, window_end]`. `record` accepts
`started_epoch_secs` and `ended_epoch_secs`, or a start plus
`duration_seconds`; a missing end defaults to the start, and a duration-only
request ends now. `status` reports the oldest and newest start times.
ICY metadata uses a one-byte length in units of 16 bytes, independent of
the stream's audio interval.
