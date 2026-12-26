# Radio and podcasts

Open **Stream URL → Radio & Podcasts**. **Find stations** and **Find podcasts** fetch public directory files. **File** selects a local document. **Import** reads that document or the address in the source field. **Last import** shows the affected entries. Select a row to see its address and available actions. Select it again to clear the selection.

**Search** matches words in titles, tags, locations, formats and publication dates. Imported data stays searchable offline. Importing OPML subscribes to the listed feeds without fetching them. **Fetch episodes** updates one show. **Refresh feeds** updates subscriptions and reports individual feed failures through the command interface. Adding a favorite or subscription starts no recurring network activity.

## Commands and RPC

Use `--radio-catalog ACTION [JSON]` or pass one JSON object containing `action` to `--radio-catalog`. The paired RPC tool `radio_catalog` accepts the same object as its arguments. Use `--studio CONNECTION_FILE radio_catalog JSON` to send it to a running server. File names are local to the process executing the request.

| Request | Effect |
| --- | --- |
| `{"action":"discover","source":"stations","query":"jazz","limit":20}` | Fetch the station directory, cache valid entries and return matches. Use `podcasts` for the podcast directory. |
| `{"action":"import","source":"subscriptions.opml"}` | Import a local document. HTTP and HTTPS sources also work. Use `discover` to browse OPML without subscribing. |
| `{"action":"list","kind":"feed","offset":0,"limit":20}` | Browse a page. Filters include `recent`, `station`, `feed`, `episode`, `subscription` and `favorite`. Omit `kind` for all entries. |
| `{"action":"search","query":"news","kind":"episode","id":12}` | Search episodes of feed 12. Substitute IDs returned by your own catalog in these examples. |
| `{"action":"favorite","id":14,"enabled":true}` | Mark an entry as a favorite. Use `false` to clear it. |
| `{"action":"subscribe","id":12}` | Subscribe to a feed. Use `enabled:false` to unsubscribe. |
| `{"action":"refresh","id":12}` | Refresh a single feed. Omit `id` to refresh all subscriptions. |
| `{"action":"resolve","source":"stations.pls"}` | Follow local playlists and return a selected address. For local inputs, remote references are returned unopened unless `online` is true. |
| `{"action":"record","id":14,"duration":600}` | Record now and wait for the result. A direct source can replace the ID. |
| `{"action":"schedule","id":12,"duration":600,"repeat_seconds":86400}` | Schedule a daily check of a show's first playable enclosure in publisher order. An existing download or active claim yields `unchanged`. |
| `{"action":"jobs"}` | Inspect recording IDs, states, destination paths, bytes, segment counts, ICY titles with byte offsets and failures. |
| `{"action":"cancel","id":31}` | Cancel the selected occurrence and its future repeats. Use `retry` on a failed, cancelled or missed job for a one-time retry. |
| `{"action":"run_due"}` | Process due jobs once and wait. Inspect `failed` and each job's state. |

## Scheduling and storage

Keep the desktop or `--serve` running for automatic recording. Both poll once a second and use the same per-recording file locks. The application does not install a system service or wake a sleeping computer. On restart, an open recording window can restart capture for the remaining time. An expired window is marked missed. The next repeat stays aligned to the original start.

The UI accepts a start delay in seconds. Commands accept an absolute `start` in Unix seconds, defaulting to now. A positive `duration` bounds the recording window. Live HLS uses complete segments. A zero repeat interval means once. For recurring jobs the interval must be at least the duration. Select an episode to download that particular enclosure, or select the feed to check its current first episode on every run.

Settings include `radio.scheduler_enabled`, `radio.duration_seconds` and `radio.recording_folder`. The scheduler switch controls automatic dispatch. Explicit `record` and `run_due` commands still work. The default recording folder is `radio/Recordings` under the application data directory. A request's `folder` overrides it. The catalog is in `radio/catalog.json`. Keep it private if feed addresses contain access tokens.

Recordings retain the supplied encoding. Publication uses a hard link within the selected folder to avoid replacing existing files. Choose a filesystem supporting hard links. Interrupted or failed transfers can leave partial files with a `.part` suffix. These are never listed as completed recordings. Resource modes change parallelism and transfer buffers without changing source selection or encoding.
