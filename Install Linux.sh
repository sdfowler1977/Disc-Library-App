#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
case "$(uname -sm)" in
    "Linux x86_64"|"Linux aarch64") ;;
    *) echo "Use Linux x86_64 or aarch64 (e.g. NVIDIA DGX Spark)."; exit 1 ;;
esac
sha256sum -c checksums.txt
root="$HOME/Disc-Library"
config="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$root/engine" "$root/state" "$config" "$apps"
active=0
if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet disc-library-node; then
    active=1
    client="engine/disc-client"
    if [ ! -x "$client" ]; then client="$root/engine/disc-client"; fi
    if [ ! -x "$client" ]; then echo "Stop the idle worker first.";exit 1;fi
    key=$(cat "$root/state/node.key" 2>/dev/null) || { echo "Could not verify idle state";exit 1; }
    peer="$root/state/install-check.peer.$$"
    (umask 077; printf '127.0.0.1:18768\n%s\n' "$key" > "$peer")
    offset=0
    while :; do
        if ! page=$("$client" "$peer" call list_jobs "{\"offset\":$offset,\"limit\":100}" 2>/dev/null); then rm -f "$peer"; echo "Could not verify idle state";exit 1; fi
        total=$(printf '%s\n' "$page" | sed -n 's/.*"total":\([0-9][0-9]*\).*/\1/p')
        if [ -z "$total" ]; then rm -f "$peer"; echo "Could not verify idle state";exit 1; fi
        phases=$(printf '%s\n' "$page" | grep -o '"phase":"[^"]*"' || true)
        count=$(printf '%s\n' "$page" | grep -o '"phase":' | wc -l)
        if printf '%s\n' "$phases" | grep -v '^$' | grep -qv '"phase":"\(Saved\|Stopped\|Attention\)"'; then rm -f "$peer"; echo "Worker busy. Finish the current jobs before updating.";exit 1; fi
        offset=$((offset + count))
        if [ "$offset" -ge "$total" ]; then break; fi
        if [ "$count" -eq 0 ]; then rm -f "$peer"; echo "Could not read worker queue";exit 1; fi
    done
    rm -f "$peer"
fi
backup="$root/backup-$(date +%Y%m%d-%H%M%S)-$$"
mkdir -p "$backup/engine"
for f in engine/*;do
    if [ -f "$root/$f" ];then cp -p "$root/$f" "$backup/$f"; fi
    cp "$f" "$root/$f.new-$$"
    case "$f" in engine/disc-*) chmod 700 "$root/$f.new-$$";; esac
done
if [ "$active" = 1 ];then systemctl --user stop disc-library-node;fi
restore(){
    for f in "$backup"/engine/*;do if [ -f "$f" ];then cp -p "$f" "$root/engine/";fi;done
    if [ "$active" = 1 ];then systemctl --user start disc-library-node || true;fi
}
trap 'restore' EXIT
for f in engine/*;do mv -f "$root/$f.new-$$" "$root/$f";done
if [ ! -e "$config/disc-library-node.service" ];then cp disc-library-node.service "$config/";fi
if [ "$active" = 1 ];then
    systemctl --user daemon-reload
    systemctl --user start disc-library-node
    sleep 2
    systemctl --user is-active --quiet disc-library-node
fi
trap - EXIT
cat > "$apps/disc-library.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Disc Library
Comment=Pure-Rust optical disc intake, AI VSR upscaling, and live capture studio
Exec="$root/engine/disc-library"
Icon=media-optical
StartupWMClass=DiscLibrary
Terminal=false
Categories=AudioVideo;Video;
EOF
if [ -f "Linux 0.4.41.md" ]; then cp "Linux 0.4.41.md" "$root/"; fi
echo "Disc Library 0.4.41 installed. Open Disc Library in Applications or run $root/engine/disc-library."
echo "Run $root/engine/disc-library --hw-verify to inspect GPU/NVENC/Vulkan/VA-API & VSR capabilities."
echo "Previous engine files saved in $backup."
