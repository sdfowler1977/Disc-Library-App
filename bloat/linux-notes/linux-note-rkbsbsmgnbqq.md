# Disc Library 0.4.11 for Linux x86-64

## Install or update

Extract the archive into a new directory and run the installer from a terminal as the user who runs Disc Library.

    tar -xzf disc-library-0.4.11-linux-x64.tar.gz
    cd disc-library-0.4.11
    sh "Install Linux.sh"

The installer checks the release hashes, keeps previous binaries under ~/Disc-Library/backup-*, and leaves worker.env, pairings, movies and job state in place. It restarts an already running systemd user worker after checking that its queue is idle. It leaves inactive workers off. For a manually started worker, wait for active jobs to finish and exit the worker first. Use the Applications menu or run ~/Disc-Library/engine/disc-library. The desktop, service, client and shared-folder tool are separate native Rust executables.

## Movie files

Each movie is saved directly as **Title.mp4** in the selected movie directory. The app verifies a temporary copy before publishing the MP4 and keeps existing titles intact. Older movies in their own folders still work.

## DVD recovery

The DVD menu plays a preview only. Once a valid feature starts, the preview pauses after ten seconds. **Stop preview** pauses sooner and keeps the selection. **Start copy** reads from chapter one. **Cancel** exits without copying. The app uses DVD playback for titles with cell commands and retries a failed direct read through DVD playback. Retry can reuse a previously confirmed title after a read failure. Use DVD menu to select a different title.

Automatic Play waits for a menu picture, including on still menus with a zero clock. When manual preview recognizes a feature, the queue identifies its title number. Choose **Start copy** to copy from chapter one.

In Queen mode, reading and encoding overlap. Disc Library checks the complete timeline before saving. It retries a failed read once on the same disc and can correct a frame rate estimate from the completed read. Retry can use a complete local read with matching title and settings. DVD menu starts a fresh selection. Keep the same settings for recovery. The desktop opens the DVD controls if automatic Play cannot select a feature. When the reader reports missing data, inspect the disc and drive before retrying.

## Set up the desktop

1. Use an x86-64 Linux desktop with glibc 2.36 or newer, X11 or XWayland, GTK 3, Pango, Cairo, and the standard xdg-open and eject commands. Media processing needs /usr/bin/ffmpeg and /usr/bin/ffprobe with H.264 and AAC. DVD playback needs VLC 3, libvlc.so.5 and its DVD, X11, file logger and stream output modules. No packages are installed by the app. Use the normal desktop user for VLC.
2. Mount the network share in Linux. Select the mounted **Movies** directory as the movie destination in Live Config. Leave intake blank unless you have a separate incoming-recordings folder. The Windows drive letter is local to Windows.
3. Choose Standard, Adaptive or Queen. Set resolution, bitrate, cleanup, auto-start and eject, then click Apply. The app finds mounted DVD and Blu-ray structures and shows unmounted optical drives. Use the desktop's automatic mounting option. For unusual mount points, DISC_MOUNTS accepts colon-separated absolute paths. Check with ~/Disc-Library/engine/disc-library --drives.
4. If the opening animation ignores Play, the app retries once while the same menu continues. For a difficult DVD select **Menu next DVD** before inserting it. During automatic navigation or when reviewing an unsuccessful DVD, use **DVD menu**. In the silent preview choose Play with the arrows and Enter, or choose **Next title**. Check duration, language and aspect, then click **Start copy**. The app starts copying at chapter one. M returns to the menu, N advances, U confirms and Esc cancels.
5. A disc with multiple matching editions normally uses widescreen. Manual selection preserves the chosen edition. Queen requires a supported single-angle DVD program and a Dolby Digital track. Blu-ray scanning and direct import use Standard or Adaptive. A playable file is required for unsupported or unreadable titles.
6. During processing, settings stay locked. If verification or saving failed after a complete encode, keep the same quality settings and choose Retry. Unreadable sectors, missing frames and audio corruption still stop publication. The app checks the network copy before releasing it. To recover from a disconnected mount, reconnect it before retrying.

## Queen and RLLM

Queen selects restoration settings. The local renderer applies those choices to every frame. The desktop can use a Linux RLLM installation or a paired Disc Library desktop. The Linux defaults are ~/.local/bin/rllm and ~/.local/share/rllm. Other supported executable names include ~/.local/bin/RLLM and ~/RLLM/RLLM-Desktop-linux-x86_64. Override the executable with DISC_RLLM and the state directory with DISC_RLLM_HOME. Configure the Queen connection in RLLM to use Qwen. The app uses the account's own state and key.

For Windows-hosted Queen, enable MCP and private Tailscale access on the Windows desktop. Save that endpoint and its Disc Library bearer token in a private file named queen.peer under ~/.local/share/DiscLibrary on Linux, or under $XDG_DATA_HOME/DiscLibrary when set. The first line contains the private IPv4 address and port 18767 separated by a colon. The second line contains the token. Set file permissions to 600 and keep it private. This grants access to the paired desktop's MCP tools. Do not include the file in a release or send it in chat. Remove the file to switch back to local RLLM. Only seven sets of numeric image statistics, resolution, cleanup and aspect are sent to the paired planner. The movie stays on the machine running the job.

## Worker and MCP

The optional processing service on port 18768 is independent of the desktop on 18767. It accepts standard, adaptive and RealESRGAN file jobs. It supports normal, high and maximum bitrate and off, balanced and grain cleanup. The shared-folder exchange uses its own workflow. GPU neural inference requires the existing PyTorch environment described in Node.md. The desktop can use NVIDIA H.264 encoding with software retry. CPU is the default for the service. No NVIDIA hardware test is included in this release.

For a new service host, see Node.md. The service reads ~/Disc-Library/worker.env and keeps its key in ~/Disc-Library/state/node.key. Existing user service settings are preserved. Keep keys private. The original disc-worker tool supports --scan and --stage for mounted media and --worker for the exchange.

## Build from the offline source

    cargo build --locked --offline --release --bins
    rustc --edition=2021 src/worker.rs -O -o disc-worker

For tests, use a fresh DISC_LIBRARY_DATA, a short 1080p H.264/AAC clip in DISC_LIBRARY_SAMPLE, and a desktop session. Run the following commands.

    cargo test --locked --offline --release --bin disc-node
    cargo test --locked --offline --release --bin disc-library -- --include-ignored --skip physical_menu --skip dvd_settings_matrix --test-threads=1
