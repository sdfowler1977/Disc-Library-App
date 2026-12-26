# Disc Library 0.4.41 for Linux x86-64

## Automatic selection and original picture quality

### TV seasons and later purchases

Insert the next disc after ejection. No end command is required. Every disc is checked independently. A matching show, season and numbered disc can continue from verified history. A new season begins with episode 1. For discs with out-of-order storage, the app compares the episode cells and chapter clocks with Play All before assigning numbers. Duplicate routes must agree with the main audio selection.

If the disc label is unclear, open the program review and select Use season. Continue fills in the next number from the existing season folder. Next season fills in the next season and episode 1. Check the order and numbers before choosing Start selected. You can edit the fields to handle a different season. A gap in the files needs manual numbering.

Library > TV seasons lists seasons in the current TV folder. End season or End series pauses automatic approval for those matching TV programs on this computer. Reopen to undo. This does not stop a running import, delete files, or affect ordinary movies. No end status is inferred from the last disc you inserted.


### Automatic episode recovery

The reader may briefly open Play All before the selected title. The app checks the actual request, episode start, chapter span, any shared exit sectors and end-of-file event. It measures MPEG field timing against chapter starts. A truncated last slice after a verified black ending can be excluded from a working video copy. It keeps the original read until publication. The app checks short ending differences against the source fade, validates Dolby audio and decodes the final movie before saving. Inconsistent evidence still requires review.


### TV discs with a shared exit

Insert discs in order, starting with Disc 1 of each season. When the disc label identifies a season, the app checks the individual episodes against Play All. If an episode ends with a short jump to a shared exit, the app checks the sector boundaries, every chapter clock and the full running time before omitting that exit. A matching set is numbered in Play All order. Each episode gets its own MP4. A confirmed previous disc supplies the next episode number. New seasons start at episode 1. Ambiguous layouts, missing prior discs and duplicate filenames may require Review.


Keep the app open. Choose your movie folder and turn on Auto-start and Eject. Select Queen and 1080p, then Apply. A drive letter mapped directly to the Movies share is already the movie folder.

With Queen enabled, Disc Library checks for episodes and short programs first. For a movie it looks for a verified previous selection or a clear feature with consistent chapters, sectors, audio and cell order. It can then read the title without waiting for the menu. It prefers widescreen for a matching pair. A disc that needs navigation still gets automatic playback selection in the background. Open DVD menu for manual control. If the disc remains ambiguous, Review can show the programs directly.

Standalone programs of 15 to 40 minutes can qualify when their name and layout are clear. A matched pair of short films can save as two movies. Unidentified pairs need review. Short previews remain deselected. The app processes the selected titles in order and checks the original drive for ejection after verifying the full set. An existing recovery preview may wait for review after a restart.

For files and readable Blu-ray sources the app checks the decoded picture before enhancement. It keeps 4K, higher-than-target, HDR, wide-color and supported high-bit-depth video at source quality. With Queen selected, progressive Full HD sources are also preserved. Queen plans restoration for mounted DVDs. A lower-resolution file or Blu-ray can use the local encoder.

A preserved MP4 is copied intact. For other supported containers, the app copies the main video, audio and subtitle tracks into MP4 without re-encoding and checks their metadata. It decodes the result and verifies the destination copy. The saved job says AI skipped. A disc needs a compatible optical drive. Protected Blu-ray discs and multi-clip playlists need a playable, joined input. If the tracks cannot be preserved in MP4 the job stops with an explanation. Source preservation does not guarantee that a particular USB player can decode the original tracks.


## Install or update

Extract the archive into a new directory and run the installer from a terminal as the user who runs Disc Library.

    tar -xzf disc-library-0.4.41-linux-x64.tar.gz
    cd disc-library-0.4.41
    sh "Install Linux.sh"

The installer checks the release hashes, keeps previous binaries under ~/Disc-Library/backup-*, and leaves worker.env, pairings, movies and job state in place. It restarts an already running systemd user worker after checking that its queue is idle. It leaves inactive workers off. For a manually started worker, wait for active jobs to finish and exit the worker first. Use the Applications menu or run ~/Disc-Library/engine/disc-library. The desktop, service, client and shared-folder tool are separate native Rust executables.

## Library organizer and DVD sets

Open **Library** beside Disc log. The top line shows your current Movies path. The TV folder defaults to **TV Shows** beside it. Choose **TV folder** to change it. These settings belong to this Movies location and save immediately. On Linux, select the corresponding mounted directories. Keep both separate from the recording intake and exchange folders.

### Movies

A single movie stays directly in Movies. **Group new sequels** is on by default. When a newly saved movie completes a numbered set, Disc Library can move that film and its matching files together, keeping each filename. For example, Cinderella 2 stays flat until Cinderella or Cinderella III arrives. Related titles become Movies / Cinderella / Cinderella 2.mp4 and so on. Disable this switch to keep new movies flat. A shared name and a number are clues, so review unusual names. Duplicate numbers, ambiguous releases and detected subtitle or artwork companions can prevent automatic grouping.

**Refresh** scans existing files in the top level of Movies. It previews changes without moving files. **Ask Queen** sends the remaining movie names to the configured RLLM Queen connection for suggestions. It sends no movie content or library paths. Queen suggestions start unchecked. Select Move or Skip beside a group, review the proposed destinations and choose **Move selected**. A selection covers the group or season. The organizer keeps a local history. Click **Undo last move** and confirm to reverse the most recent operation, including automatic moves. It refuses to replace a different file. Existing-file moves need a filesystem that supports renaming between those two paths. If your TV folder is on another volume, new episodes can still be delivered there directly.

### DVD sets in Queen mode

Automatic mode looks for a series and season in the volume label and a consistent group of independent programs on the DVD. It omits overlapping Play All entries when individual episodes cover them. A reliably labeled first disc starts at episode 1. A numbered next disc can continue a verified previous disc from the same season. Disc order can differ from broadcast order. For a known special layout, switch **DVD titles** to **Always review** before insertion. Switch back to **Automatic** for ordinary movies. DVD menu still lets you choose one movie manually.

For an uncertain set, open its **Review** row. Choose **TV series** or **Movies**. Check the titles, runtime and order. Use Yes or Skip and the arrows to choose the sequence. For TV enter the series name, season and first episode. For movies provide individual names. Queen can suggest names from the label and runtime. Check them before starting.

Blank Chapters uses the entire title. For one continuous title containing several episodes, enter the actual inclusive chapter ranges, such as 1-3,4-6,7-9. Use a single number for a single chapter. Separate film names with | if splitting one title into multiple movies. Branching or multi-angle titles may require separate programs. Chapter boundaries must exist on the DVD. Disc Library cannot infer exact cuts inside a chapter. Short extras are normally excluded. Check ambiguous titles before accepting them.

Select **Start selected** once. Each program is read, encoded, verified, copied and compared in order. The app tries a direct chapter map first when supported. Playback remains available for other readable programs. The parent job becomes Saved and auto-eject runs once after all selected files pass. If a job stops, retry it with the same folders and media. Completed outputs with matching receipts are skipped. The parent preview and Show folder start with the first output.

### Plex

Create separate Movies and TV Shows libraries in Plex. Select each root once. Example TV layout follows Plex naming.

    TV Shows / South Park (1997) / Season 01 / South Park (1997) - S01E01.mp4
    TV Shows / South Park (1997) / Season 02 / South Park (1997) - S02E01.mp4

Supply a show year when you know it, especially for remakes. The app organizes files on disk. Plex controls its own matching, episode order and on-screen collections. For movie collections in Plex, use the Plex Movie agent's automatic collection setting. A franchise folder by itself does not create a Plex collection.

### MCP and diagnostics

Use disc_programs with the parent job_id for a DVD set. The result contains numbered titles, candidate names, chapter counts and verified output IDs. For an unapproved Review job call review_job with job_id and programs as a JSON string, for example this object serialized to a string.

    {"tv":true,"show":"Example (1997)","season":1,"first":1,"items":[{"title":2},{"title":3,"ranges":"1-3,4-6"}]}

Only listed programs are selected, in the supplied order. For a movie set use tv false with a name per item. Use the returned output_id as job_id in validate_output or download_video. The parent ID refers to the first file. Library locations and bulk moves stay under local desktop control.

Read-only commands include --library-scan MOVIES_DIRECTORY and --disc-plan DVD_ROOT LABEL. A null disc plan means the regular single-feature route applies. Add --queen to the library scan to request additional grouping suggestions.

## Movie files

Each standalone movie is saved directly as **Title.mp4** in the selected movie directory. The app verifies a temporary copy before publishing the MP4 and keeps existing titles intact. Older movies in their own folders still work.

## Eject after saving

Queen checks the original disc after a successful save, including recovery from a previous local read. It skips a changed or absent disc. A busy drive or a tray that fails to open leaves the movie saved and adds a note to the disc report. The --queen-dvd command follows the saved preference by default and accepts --no-eject for one run. All disc jobs use the applied eject preference after verification.

## Disc log

Choose **Disc log** to refresh the local report in Videos/Disc Library logs and open its folder. Open Disc reliability.html and select a title to see its events. Discs.csv lists one row per disc. Events.jsonl records attempts, drive events and recovery steps. Summary.json contains the counts. The report refreshes when a disc job finishes. The disc_reliability MCP tool returns counts without paths or titles. Run the desktop binary with --disc-log to regenerate the report. Older records are identified separately because they do not establish first-pass success. Keep logs private. They can contain titles, volume identifiers, drive names and settings.

While the app is running, the report shows the current phase. Leave it open near the top for automatic refresh every 15 seconds. Opening a row, scrolling down or searching pauses the refresh. If the window closes unexpectedly, check the time of the last update. The first-pass figure covers completed automatic imports with full records. The report counts each distinct disc once and keeps failures even after a successful retry. A disc the operating system never mounts cannot be counted.

A job running in another copy of this version on the same computer shows **Background** in the queue. Its worker owns a lock on that job. Opening the desktop, selecting the job, or checking the log leaves it running. **Stop job** requests a stop at the next check. Closing a separate viewer window leaves the background worker running. If a worker exits unexpectedly, the queue offers Retry and a new report identifies interrupted attempts. Earlier versions can only display the final save from a newer worker.

## DVD recovery

With **Auto-start on insert** enabled, Queen first checks the DVD title map. It tests a single clear movie or a matching widescreen edition in the background. It checks for other long programs, including titles it cannot fully index. It needs a matching running time, advancing playback near the opening, a picture, chapter marks and a main Dolby track. The test records no footage. Copying starts again from chapter one. The disc log records confirmed title-map selections.

If this check is inconclusive, Queen tries the menu and waits for a picture before pressing a button. A short extra can trigger a return to the main menu. If selection remains uncertain, use **DVD menu** and choose **Start copy** on the correct feature. Automatic selection uses local DVD metadata and player feedback. It works without a model connection.

A previous successful job can supply a title and audio choice when its local verification record matches the inserted disc identity, title, chapter and sector layout, audio tracks and playback commands. The player rechecks that choice against the actual opening. The app ignores failed jobs and conflicting receipts. A missing library file or changed destination can trigger another conversion. An existing saved movie still prevents a duplicate automatic copy.

For discs that jump between brief sections of black video before sound starts, verification checks the actual sequence of DVD cells, the MPEG picture clock and the opening pictures. It can offset both audio tracks together while preserving the original Dolby stream. It still rejects missing chapters and timing differences that lack supporting evidence.

**Saved** means the verified movie was delivered. **Needs selection** means the disc is still needed. **Attention** with an incomplete review means the read ended with missing material. You can remove the disc after that job stops. Automatic ejection waits for a verified library save.

For a movie that loops back into a menu, the reader checks that the last chapter played, that any jumps follow the disc commands and that the MPEG stream changes at the return. On mixed video and film it checks timestamps against the source frames. If it cannot verify the ending it keeps the job for review. On a retry the app first looks for a complete matching local read.

Automatic Play runs in the background. **Selecting** means the app is finding the movie. **Reading** means the feature has been selected. If Play cannot be confirmed, **Needs selection** lets you open **DVD menu**. A preview opens only on request. Multi-angle DVDs use the first angle and the reader checks each cell against that path. Once a valid feature starts, the preview pauses after ten seconds. **Stop preview** pauses sooner and keeps the selection. **Start copy** reads from chapter one. **Cancel** exits without copying. The app uses DVD playback for titles with cell commands and retries a failed direct read through DVD playback. Retry can reuse a previously confirmed title after a read failure. Use DVD menu to select a different title.

Automatic Play waits for a menu picture, including on still menus with a zero clock. When manual preview recognizes a feature, the queue identifies its title number. Choose **Start copy** to copy from chapter one.

In Queen mode the app reads the whole title first. It checks the ending, chapters and picture timing before starting Queen and the encoder. If encoding fails, a matching complete local recording can be reused. The app checks for a return to the menu after the last chapter and verifies changes between film and video frame rates against the recorded picture timing. Disc Library checks the complete timeline before saving. It retries a failed read once on the same disc and can correct a frame rate estimate from the completed read. Retry can use a complete local read with matching title and settings. DVD menu starts a fresh selection. Keep the same settings for recovery. Use DVD menu if the queue shows Needs selection. When the reader reports missing data, inspect the disc and drive before retrying.

## Set up the desktop

1. Use an x86-64 Linux desktop with glibc 2.36 or newer, X11 or XWayland, GTK 3, Pango, Cairo, and the standard xdg-open and eject commands. Media processing needs /usr/bin/ffmpeg and /usr/bin/ffprobe with H.264 and AAC. DVD playback needs VLC 3, libvlc.so.5 and its DVD, X11, file logger and stream output modules. No packages are installed by the app. Use the normal desktop user for VLC.
2. Mount the network share in Linux. Select the mounted **Movies** directory as the movie destination in Live Config. Leave intake blank unless you have a separate incoming-recordings folder. The Windows drive letter is local to Windows.
3. Choose Standard, Adaptive or Queen. Set resolution, bitrate, cleanup, auto-start and eject, then click Apply. The app finds mounted DVD and Blu-ray structures and shows unmounted optical drives. Use the desktop's automatic mounting option. For unusual mount points, DISC_MOUNTS accepts colon-separated absolute paths. Check with ~/Disc-Library/engine/disc-library --drives.
4. If the opening animation ignores Play, the app retries once while the same menu continues. For a difficult DVD select **Menu next DVD** before inserting it. During automatic navigation or when reviewing an unsuccessful DVD, use **DVD menu**. In the silent preview choose Play with the arrows and Enter, or choose **Next title**. Check duration, language and aspect, then click **Start copy**. The app starts copying at chapter one. M returns to the menu, N advances, U confirms and Esc cancels.
5. A disc with multiple matching editions normally uses widescreen. Manual selection preserves the chosen edition. Queen requires a supported DVD program with a verifiable playback path and a Dolby Digital track. Blu-ray scanning and direct import check source quality automatically. A playable file is required for unsupported or unreadable titles.
6. During processing, settings stay locked. If verification or saving failed after a complete encode, keep the same quality settings and choose Retry. Unreadable sectors, missing frames and audio corruption still stop publication. The app checks the network copy before releasing it. To recover from a disconnected mount, reconnect it before retrying.

## Queen and RLLM

Queen selects restoration settings. The local renderer applies those choices to every frame. The desktop can use a Linux RLLM installation or a paired Disc Library desktop. The Linux defaults are ~/.local/bin/rllm and ~/.local/share/rllm. Other supported executable names include ~/.local/bin/RLLM and ~/RLLM/RLLM-Desktop-linux-x86_64. Override the executable with DISC_RLLM and the state directory with DISC_RLLM_HOME. Configure the Queen connection in RLLM to use Qwen. The app uses the account's own state and key.

For Windows-hosted Queen, enable MCP and private Tailscale access on the Windows desktop. Save that endpoint and its Disc Library bearer token in a private file named queen.peer under ~/.local/share/DiscLibrary on Linux, or under $XDG_DATA_HOME/DiscLibrary when set. The first line contains the private IPv4 address and port 18767 separated by a colon. The second line contains the token. Set file permissions to 600 and keep it private. This grants access to the paired desktop's MCP tools. Do not include the file in a release or send it in chat. Remove the file to switch back to local RLLM. Only seven sets of numeric image statistics, resolution, cleanup and aspect are sent to the paired planner. The movie stays on the machine running the job.

## Worker and MCP

The optional processing service on port 18768 is independent of the desktop on 18767. It accepts standard, adaptive and RealESRGAN file jobs. It supports normal, high and maximum bitrate and off, balanced and grain cleanup. The shared-folder exchange uses its own workflow. GPU neural inference requires the existing PyTorch environment described in Node.md. The desktop checks for a working local H.264 encoder with software fallback. CPU is the default for the service. No NVIDIA hardware test is included in this release.

For a new service host, see Node.md. The service reads ~/Disc-Library/worker.env and keeps its key in ~/Disc-Library/state/node.key. Existing user service settings are preserved. Keep keys private. The original disc-worker tool supports --scan and --stage for mounted media and --worker for the exchange.

## Build from the offline source

    cargo build --locked --offline --release --bins
    rustc --edition=2021 src/worker.rs -O -o disc-worker

For tests, use a fresh DISC_LIBRARY_DATA, a short 1080p H.264/AAC clip in DISC_LIBRARY_SAMPLE, and a desktop session. Run the following commands.

    cargo test --locked --offline --release --bin disc-node
    cargo test --locked --offline --release --bin disc-library -- --include-ignored --skip physical_menu --skip dvd_settings_matrix --test-threads=1


## Recovering a damaged DVD

In the desktop app, Queen keeps the original failed read while it retries the selected movie. When both reads fail, the app can recover readable, unencrypted, single-chain DVD video using the selected title's sector map. The direct DVD path also uses recovery if a file read fails. Standard and Adaptive use the original selection. Recovery never rewrites a disc.

**Recovering** reads around faults, retries smaller blocks in both directions and finally retries individual sectors. Progress is saved locally. Keep the DVD and choose **Retry** to revisit gaps. Use the same disc, feature and job. If a different edition is inserted, use a separate job. Recovery stops after a bounded number of attempts and keeps the readable ranges.

**Details → Recovery** opens the job's folder under Videos / Disc Library recovery. An Incomplete MP4 is a review copy. Its decoder may conceal damage or skip footage and sound may drift. A recording too damaged to decode can have only a report. Sectors.json lists logical offsets in the selected feature in units of 2,048 bytes, starting at zero. Each pair gives a starting sector and a count. The normal library and automatic ejection require a successful job. Angle blocks, authored jumps and protected content cannot be repaired as a flat sector map. For those pressings Queen can try to make a review copy from the readable playback recording. Keep available space for the earlier reads, the recovery map and the encode.

**Match DVD folder** accepts a second copy of the same DVD edition. Choose the root folder or VIDEO_TS. Every readable sector, layout and index must match. The app rereads replacement data twice before using it, keeps a record of the replacement, then applies the usual conversion checks. This does not independently establish what was in a permanently lost sector. A different edit or a compressed online clip is unsuitable as a byte source.

**Copy search link** copies an official clip search for the first gap. The authenticated MCP tool dvd_recovery_info accepts a job_id and provides up to 128 gap descriptions with estimated positions. Scene time is approximate, especially with variable bitrates. Search results are leads for review. They are never automatically downloaded or spliced.

For optional automatic search, place search.peer in the Disc Library data directory (Windows %LOCALAPPDATA%\DiscLibrary or Linux ~/.local/share/DiscLibrary, respecting XDG_DATA_HOME). Use a private MCP endpoint with the same local or Tailscale IP, port and 64-character hexadecimal bearer token format as the paired worker. Put the address with port on the first line and the token on the second. Keep the file private. The server must accept JSON responses on /mcp and advertise web_search, search_web, brave_web_search or search with a string query. This opt-in sends at most three unique official-clip queries with the title and estimated chapter per recovery attempt. The search provider may receive the query. Movie data and paths stay local. See Search results.json for unverified links. Remove search.peer to disable automatic queries.
## Short end programs

Some DVDs jump to a brief program with a new chapter number after the credits. Version 0.4.40 checks the selected program map, last sector and end of playback before accepting that reset. Retry can reuse a matching recording left by the earlier chapter error. The app checks chapter timing against the pictures. It allows a silent audio overhang up to a quarter second for this ending only after checking the ending for silence and black frames. All pictures and original Dolby packets are retained.

## Hardware and picture analysis in 0.4.40

Leave **Prefer hardware encoding** enabled. The desktop does a short H.264 encode at the requested size before starting a local render with the bundled settings. It can try NVIDIA NVENC with adaptive quantization and lookahead, regular NVENC, Intel Quick Sync, AMD AMF, Windows Media Foundation or Linux VA-API when available. A driver, compatible encoder build and a free session are required. Windows on ARM normally tries Media Foundation first. A failed probe moves to the next option, then to software. Turn the switch off to skip these hardware probes. The Queen conversion message shows the chosen encoder. The saved verification record includes the encoder used.

Qwen receives numeric picture statistics from up to ten sections spaced by byte position through the local DVD recording. The normal analysis samples 32 frames in each section. Short sources and sources with fewer than four usable sections use the introductory sample. With cleanup enabled, the app compares four deblocking strengths across usable sections, using the lower median to limit over-smoothing. One stable plan is applied throughout. An existing saved plan is reused on Retry. A completed movie is never automatically replaced.

The hardware switch controls local video compression. Qwen selects settings for the local filters. **Real-ESRGAN** runs a neural model through the optional paired worker. Choose GPU 0 or GPU 1 there only if that worker has a compatible CUDA setup. The external exchange workflow has its own settings.


## Interrupted movie playback

Keep the same DVD in the drive until the job stops. When the disc needs its menu and a read fails mid-feature, Queen checks the DVD title, chapter, program sequence and MPEG timestamps. If those checks pass, it tries to continue past the break. It can read more than one later section and stop at a confirmed return to the DVD menu. It also tries short overlapping reads to shrink each gap. A correction for NTSC menu timing requires matching measured runtimes. This recovery is automatic for eligible jobs.

An **Attention** result with a recovered movie is a partial success. In Videos / Disc Library recovery, open the job folder. The file named in latest.txt is the recommended review copy. Recovery.txt lists the estimated cuts in playback order. Keep the job cache if you intend to retry. An incomplete movie stays out of the library and the drive stays closed. The app skips a previously recovered disc present on the first drive scan after reopening. Removing it and putting it back in enables normal automatic processing again.

The review is a widescreen or standard-definition H.264 MP4 at the DVD's picture height with stereo AAC. Errors can leave brief glitches or sound changes. This path uses decoder error concealment and original footage from the disc. It skips missing intervals and does not upscale them or invent replacement material. If navigation or timestamps cannot be verified, only the original readable part may be available.

To retry the chapter search without starting a new job, use the desktop executable with --resume-chapters followed by the numeric job identifier including its hyphen. The same DVD, an interrupted navigation read, and a stopped or Attention job are required. Previously validated sections can be reused. A verified copy with the same estimated segments can be returned without re-encoding. A new result is given a new name.


## Mixed DVD frame rates

Queen checks timing on direct DVD reads as well as menu-driven reads. The app compares the picture and field counts across the movie to detect switches between film and video. On a direct read with a large timing difference it checks the selected title, sector span, opening request and recorded end of playback. If the disc shares a brief end marker with the following title, the app can omit that empty chapter after checking the sector boundaries and the measured end of the pictures. The app still verifies the decoded frame count, soundtracks and chapter positions before saving.

The local job folder contains picture-clock.json when timing correction is needed. It records the measured duration, the constant-rate estimate, the number of timing points and any omitted end marker. A stopped job with an intact local read and unchanged quality settings can reuse that recording on Retry. Use the original DVD if the app asks for it.


## DVD soundtrack checks

A DVD can carry Dolby and DTS soundtracks together. The initial scan may report an audio block error on a track that the movie will never use. Disc Library now isolates the selected Dolby Digital track when it encounters that warning. It checks the track against the original recording by SHA-256, examines the frame structure and decodes it with CRC checks through the final audio frame. This runs automatically. The app still checks the entire picture, both output soundtracks, chapter boundaries and transfer.

If an older job stopped on this warning, Retry can reuse the completed recording and finished encode when its selection, plan, timing and counters pass verification. Leave the original quality settings in place for that retry. The Checking message shows when the app is inspecting the soundtrack. Real picture or soundtrack damage still prevents a verified save.


## Multiple listings for one movie

Disc Library compares each chapter sequence with the DVD's independent cell address table when the title list includes conflicting versions of a movie. It checks for repeated footage, incomplete data and alternate paths. A single unambiguous match must also pass an opening playback test with a moving clock, the first chapter and a main Dolby track. Unresolved choices still go through the menu. The app keeps the original chapter, frame, soundtrack and network checks.


## A title change after the final chapter

A movie can end with a command that switches to another title set in place of a sub-second marker. The reader now checks all movie cells, chapters and sector boundaries against the disc map and requires a clean end of playback without starting the next stream. It only resumes a saved read when these checks pass. Timing, picture and sound verification still run on the complete recording.


## Automatic operation and retries

With automatic start and eject enabled, leave Disc Library open with your settings applied. Insert a new movie and close the tray. If opening playback stalls, Disc Library can start a new player once, allow the disc to start the movie itself and recheck the opening chapter, duration and audio. The DVD menu remains available during automatic selection. Cancel and manual selection take priority. A movie with no reliable title or a disc with several unresolved choices may still need input.

For a temporary movie folder or transfer problem, Disc Library can retry up to three times. Each transfer compares every byte before publishing. Existing movies remain untouched. After publication the app checks for the original disc and attempts ejection up to three times if the drive is busy. Check the tray if the drive still does not respond. Failed reads and incomplete recovery previews are never treated as verified movies. No automatic eject is requested for them.


## Bonus discs

When automatic start is on, a DVD with an explicit extras label and a matching supplement layout can appear as Bonus disc. The app skips the import and opens the tray if automatic eject is on. Insert the movie disc to continue. This status stays in the history and does not count as a saved movie or a failed movie read. A disc number alone does not trigger this behavior.

This check uses the volume name and title index. Unusual labels and disc layouts can still require a manual choice. For extras, choose DVD menu on the main screen before reinserting the disc in Queen mode. Manual selection bypasses the automatic bonus check.



### English soundtrack repairs

Automatic imports prefer the main English Dolby track when available. The reader filters by the DVD language or track before writing its working file. This uses DVD track information and does not perform speech recognition. Manually selected DVD menu audio may differ.

When automatic import is enabled, inserting a disc with a queued audio repair starts that repair before the duplicate check. Keep the original network location connected. Each affected title is read again. The app rebuilds stereo and Dolby audio without re-encoding the video. It checks the old and new Dolby hashes, audio duration, video packet hash and copied file. The earlier version stays beside the MP4 with a numbered .backup extension. A mismatch stops the repair. The local repair requests are specific to this computer and its saved receipts.

## 0.4.41

- Removed the fake engine spawns that launched disc-library.exe or a nonexistent native-encoder with ffmpeg/VLC flags. The working DISC_FFMPEG and DISC_VLC engine paths are used again.
- Restored retail DVD reading, PGC/chapter/angle/audio selection and interactive menu support. On ARM64, when the x86_64 libvlc runtime cannot load, automatic selection falls back to the disc IFO title and English track.
- Fixed multi-angle NTSC chapter timing so a completed Book of Life read is accepted and its chapters are kept.
- Wired in-process Rust super-resolution from general.safetensors, replacing the Python torch adapter at runtime.
- Wired mp4_mux language tagging, MP4 probing and AC-3 validation into production output.
- Streaming capture uses DXGI Desktop Duplication, WASAPI loopback resampled to 48 kHz, and QPC wall-clock timestamps, with a Title field and Movies/TV Shows library routing.
- Moved torch_adapter.py and disc_log.html into bloat/.
- Renamed dvd_native.rs to dvd_reader.rs.
- Changed the residual "No live configuration" message to "No settings".
