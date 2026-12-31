# Portable device transfer

Choose **Operations → Portable device transfer** to copy or convert selected
library items, playlists or collections to a connected portable, removable or
network destination. The operation reads the library catalog when it is
available so a title or an episode number can stand in for a path, and it
leaves the source media untouched. Every published file is verified before the
run reports success.

**Scan** lists the destinations this machine has connected: portable and
removable mounts, network shares, and folders under the usual mount points.
**Plan** resolves the selection and previews every file the transfer would
publish, together with the capacity decision and the collision decision for
each name. **Transfer** runs the plan. **Status** shows the last transfer
report and its resumption state. **Profile save**, **Profile list** and
**Profile delete** manage saved transfer profiles that later transfers reuse.

The selection names exactly one of `items` (library paths, catalog titles or
file names, relative to the library root or absolute inside it), `playlist`
or `collection`. A request without a selection fails before anything is
published.

## Commands

The CLI takes a JSON object, with the action either in that object or as a
separate argument. The served tool is `portable_device_transfer` and accepts
the same object. The operation has no media output path; it publishes to the
`destination` folder.

```sh
disc-library --portable-device-transfer scan
disc-library --portable-device-transfer plan '{"destination":"/media/user/USB","items":["Film.mp4"],"format":"source"}'
disc-library --portable-device-transfer transfer '{"destination":"/media/user/USB","playlist":"Weekend","collision":"rename"}'
disc-library --portable-device-transfer transfer '{"action":"transfer","collection":"Favourites","destination":"/run/media/user/SD","profile":"Phone"}'
disc-library --portable-device-transfer status
disc-library --portable-device-transfer profile_save '{"name":"Phone","destination":"/media/user/Phone","format":"mp4","height":720}'
disc-library --portable-device-transfer profile_list
disc-library --portable-device-transfer profile_delete '{"name":"Phone"}'
```

The transfer response includes the destination, the number of workers used,
the number of resumed files, whether the run was cancelled, one report per
file and the totals. Each file report carries the source path, the published
destination, the action (`copy` or `convert`), the status, the size and the
SHA-256 digest of the published file, or the error when the file failed.
Warnings name insufficient capacity, disconnected destinations, missing
selection entries and skipped collisions. A file error never loses the source
media and never publishes a partial file.

## Transfer settings

The shared settings key is `portable_device_transfer`. Save a JSON object of
transfer preferences there or override them in **Transfer settings** or the
request. A named `profile` fills only the fields the request leaves unset.
Selections, actions and the destination of one run apply to one request only.

| Field | Default | Meaning |
| --- | --- | --- |
| `destination` | — | Portable, removable or network folder to publish into |
| `format` | `source` | `source` keeps the original container; `mp4`, `mov`, `mkv`, `wav`, `flac`, `m4a` or `ac3` converts with the built-in encoder or remuxer |
| `height` | 0 | Target picture height for a conversion; 0 keeps the source height |
| `folder_template` | `{title}` | Folder name rule under the destination |
| `file_template` | `{title}` | File name rule; unknown tokens are refused |
| `include_subtitles` | true | Copy subtitle sidecars with a medium |
| `include_artwork` | true | Copy artwork sidecars with a medium |
| `collision` | `rename` | `rename` publishes beside the existing file, `skip` leaves it, `overwrite` replaces it, `fail` reports the conflict |
| `verify` | true | Verify every published file by SHA-256 |
| `workers` | 0 | Multicore CPU scheduling. A positive value requests that many workers for the available files |
| `reserve_bytes` | 0 | Free space kept in reserve beyond the required bytes |

Name templates may reference `{title}`, `{show}`, `{season}`, `{episode}`,
`{year}`, `{artist}` and `{index}`. Values come from the library catalog when
the entry is known and from the file name otherwise. Publication uses a
temporary part file and an atomic rename that never replaces an existing user
file unless `overwrite` was requested. A cancelled or failed run keeps its
state, and a later run resumes the files that already verified at the same
destination. The transfer profiles live in `transfer-profiles.json` and the
resumption state in `transfer-state.json` under the configured data folder.

## Method notes

The transfers above are produced by the built-in readers, encoders and
remuxers and the deterministic capacity, naming and verification code. The
operation keeps the source files unchanged, publishes through part files with
atomic moves, and stores resumption state separately from the destination
media. Running a transfer does not change the system volume.
