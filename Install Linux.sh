#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")"
test "$(uname -sm)" = "Linux x86_64" || { echo "Use Linux x86-64."; exit 1; }
sha256sum -c checksums.txt
root="$HOME/Disc-Library"
config="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
apps="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$root/engine" "$root/state" "$config" "$apps"
active=0
if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet disc-library-node; then
    active=1
    if ! command -v python3 >/dev/null 2>&1; then echo "Stop the idle worker first.";exit 1;fi
    python3 - "$root" <<'PY'
import sys,json,pathlib,urllib.request
root=pathlib.Path(sys.argv[1])
key=(root/'state/node.key').read_text().strip()
def call(name,offset):
 b=json.dumps(dict(jsonrpc='2.0',id=1,method='tools/call',params=dict(name=name,arguments=dict(offset=offset,limit=100)))).encode()
 r=urllib.request.Request('http://127.0.0.1:18768/mcp',b,{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
 with urllib.request.urlopen(r,timeout=10)as f:data=json.load(f)['result']
 if data.get('isError'):raise SystemExit('Could not verify idle state')
 return data.get('structuredContent') or json.loads(data['content'][0]['text'])
jobs=[]
while True:
 page=call('list_jobs',len(jobs))
 jobs.extend(page['jobs'])
 if len(jobs)>=page['total']:break
 if not page['jobs']:raise SystemExit('Could not read worker queue')
if any(j['phase'] not in ('Saved','Stopped','Attention') for j in jobs):raise SystemExit('Worker busy. Finish the current jobs before updating.')
PY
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
Comment=Choose DVD features and save verified movies
Exec="$root/engine/disc-library"
Icon=media-optical
Terminal=false
Categories=AudioVideo;Video;
EOF
cp "Linux 0.4.32.md" "$root/"
echo "Disc Library 0.4.32 installed. Open Disc Library in Applications or run $root/engine/disc-library."
echo "Previous engine files saved in $backup."
