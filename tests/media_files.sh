#!/usr/bin/env bash
# Development-only integration check. All fixtures and results stay in bloat/.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
for tool in ffmpeg ffprobe convert curl jq shuf; do command -v "$tool" >/dev/null || { echo "Missing test tool: $tool" >&2; exit 1; }; done
for tool in dvdauthor spumux; do [[ -x "$root/bloat/tools/usr/bin/$tool" ]] || command -v "$tool" >/dev/null || { echo "Missing test tool: $tool" >&2; exit 1; }; done
[[ -x "$root/bloat/target/debug/disc-library" ]] || { echo 'Build bloat/target/debug/disc-library first' >&2; exit 1; }
run="$root/bloat/media-files-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$run"
export PATH="$root/bloat/tools/usr/bin:$PATH"
export LD_LIBRARY_PATH="$root/bloat/tools/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VIDEO_FORMAT=PAL CUDA_VISIBLE_DEVICES="" DISC_LIBRARY_DATA="$run/data"
mkdir -p "$DISC_LIBRARY_DATA"
log="$run/results.log"
exec > >(tee "$log") 2>&1
say() { printf '\n%s\n' "$*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
cmd() { CUDA_VISIBLE_DEVICES="" nice -n 19 "$@"; }
probe() { cmd ffprobe -v error -show_streams -of json "$1"; }
check_tone() {
  # Project decoded PCM onto both source frequencies. A stream tag alone
  # cannot distinguish swapped, duplicated, or silent decoded soundtracks.
  local file=$1 stream=$2 expected=$3
  cmd ffmpeg -v error -xerror -i "$file" -map "0:a:$stream" -ac 1 -ar 48000 -f s16le - |
    od -An -w2 -v -td2 | awk -v expected="$expected" '
      {
        for (hz = 440; hz <= 880; hz += 440) {
          phase = NR * 2 * atan2(0, -1) * hz / 48000
          s[hz] += ($1 / 32768) * sin(phase)
          c[hz] += ($1 / 32768) * cos(phase)
        }
      }
      END {
        other = 1320 - expected
        wanted = sqrt(s[expected]^2 + c[expected]^2)
        rejected = sqrt(s[other]^2 + c[other]^2)
        exit !(NR && wanted > NR * 0.01 && wanted > 10 * rejected)
      }' || fail "$file audio stream $stream lacks the expected $expected Hz tone"
}
check_media() {
  local file=$1 expected=$2 json frames hashes aud langs defaults
  json=$(probe "$file")
  frames=$(cmd ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of default=nw=1:nk=1 "$file")
  [[ "$frames" == "$expected" ]] || fail "$file has $frames frames, expected $expected"
  hashes=$(cmd ffmpeg -v error -i "$file" -map 0:v:0 -f framemd5 - | awk '!/^#/ {print $6}' | sort -u | wc -l)
  (( hashes > 1 )) || fail "$file has static decoded picture"
  aud=$(jq '[.streams[] | select(.codec_type=="audio")] | length' <<<"$json")
  [[ "$aud" == 2 ]] || fail "$file has $aud audio tracks"
  langs=$(jq -r '[.streams[] | select(.codec_type=="audio") | .tags.language] | join(",")' <<<"$json")
  [[ "$langs" == "eng,fra" ]] || fail "$file languages/order $langs"
  defaults=$(jq -r '[.streams[] | select(.codec_type=="audio") | .disposition.default] | join(",")' <<<"$json")
  [[ "$defaults" == "1,0" ]] || fail "$file default tracks $defaults"
  cmd ffmpeg -v error -xerror -i "$file" -map 0:v:0 -f null -
  check_tone "$file" 0 880
  check_tone "$file" 1 440
  say "PASS media $file: $frames frames, $hashes distinct frames, eng default then fra, both audio tracks decoded"
}
# Real MPEG-2 transport streams with two distinguishable AC-3 sine programs.
for ext in mts m2ts; do
  mode=0; [[ $ext == m2ts ]] && mode=1
  cmd ffmpeg -y -v error -f lavfi -i 'testsrc2=size=320x240:rate=25:duration=1' \
    -f lavfi -i 'sine=frequency=440:sample_rate=48000:duration=1' \
    -f lavfi -i 'sine=frequency=880:sample_rate=48000:duration=1' \
    -map 0:v -map 1:a -map 2:a -c:v mpeg2video -g 12 -q:v 3 -c:a ac3 -b:a 192k \
    -metadata:s:a:0 language=fra -metadata:s:a:1 language=eng \
    -disposition:a:0 0 -disposition:a:1 default -f mpegts -mpegts_m2ts_mode "$mode" "$run/source.$ext"
done
# Use independently encoded pictures and sound for both container paths.
cmd ffmpeg -v error -f lavfi -i 'testsrc2=size=320x240:rate=25:duration=1' \
  -f lavfi -i 'sine=frequency=440:sample_rate=48000:duration=1' \
  -f lavfi -i 'sine=frequency=880:sample_rate=48000:duration=1' \
  -map 0:v -map 1:a -map 2:a -c:v libx264 -profile:v baseline -c:a aac \
  -metadata:s:a:0 language=fra -metadata:s:a:1 language=eng "$run/baseline.mp4"
cmd ffmpeg -v error -i "$run/baseline.mp4" -map 0 -c copy "$run/baseline.mkv"
# The VMGM menu is built through real DVD authoring tools, including highlight/select SPU data.
cmd ffmpeg -y -v error -f lavfi -i 'color=c=navy:s=720x576:r=25:d=1,drawbox=x=74:y=92:w=300:h=88:color=white:t=4' -f lavfi -i anullsrc=r=48000:cl=stereo -t 1 -target pal-dvd -threads 2 "$run/menu.mpg"
cmd ffmpeg -y -v error -f lavfi -i 'testsrc2=size=720x576:rate=25:duration=1' -f lavfi -i 'sine=frequency=440:sample_rate=48000:duration=1' -f lavfi -i 'sine=frequency=880:sample_rate=48000:duration=1' -map 0:v -map 1:a -map 2:a -target pal-dvd -threads 2 "$run/title.mpg"
for color in green yellow red; do cmd convert -size 720x576 xc:transparent -fill "$color" -draw 'polygon 100,110 150,136 100,162' "PNG8:$run/$color.png"; done
cat > "$run/overlay.xml" <<'XML'
<subpictures><stream><spu start="00:00:00.00" image="green.png" highlight="yellow.png" select="red.png" force="yes"><button name="play" x0="80" y0="98" x1="360" y1="170"/></spu></stream></subpictures>
XML
cat > "$run/disc.xml" <<'XML'
<dvdauthor dest="disc"><vmgm><menus><video format="pal" aspect="4:3"/><pgc entry="title"><vob file="buttons.mpg" pause="inf"/><button name="play">jump title 1;</button></pgc></menus></vmgm><titleset><titles><video format="pal" aspect="4:3"/><audio format="ac3" lang="fr"/><audio format="ac3" lang="en"/><pgc><vob file="title.mpg"/></pgc></titles></titleset></dvdauthor>
XML
(cd "$run"; cmd spumux overlay.xml < menu.mpg > buttons.mpg; cmd dvdauthor -x disc.xml)
bin="$root/bloat/target/debug/disc-library"
for source in "$run/source.mts" "$run/source.m2ts" "$run/disc/VIDEO_TS/VTS_01_1.VOB" "$run/baseline.mp4" "$run/baseline.mkv"; do
  stem=$(basename "$source")
  cmd "$bin" --video-filters "$(jq -nc --arg s "$source" --arg o "$run/$stem-filter.mp4" '{source:$s,output:$o}')" > "$run/$stem-filter.json"
  check_media "$run/$stem-filter.mp4" 25
  cmd "$bin" --pipeline "$source" "$run/$stem-pipeline.mp4" archival-master --cpu > "$run/$stem-pipeline.json"
  check_media "$run/$stem-pipeline.mp4" 25
  if [[ $stem == baseline.* ]]; then
    for input in "$source" "$run/$stem-filter.mp4" "$run/$stem-pipeline.mp4"; do
      start=$(cmd ffprobe -v error -select_streams v:0 -show_entries stream=start_time -of csv=p=0 "$input")
      if [[ "$input" == "$source" ]]; then original=$start; fi
      [[ $start == "$original" ]] || fail "$input video starts at $start instead of $original"
      last=$(cmd ffprobe -v error -select_streams v:0 -show_entries packet=pts_time,duration_time -of csv=p=0 "$input" | tail -n 1)
      if [[ "$input" == "$source" ]]; then original_last=$last; fi
      [[ $last == "$original_last" ]] || fail "$input final picture timing $last differs from $original_last"
    done
    for stream in 0 1; do
      cmd ffmpeg -v error -xerror -i "$source" -map "0:a:$((1-stream))" -f s16le "$run/$stem-source-$stream.pcm"
      for route in filter pipeline; do
        cmd ffmpeg -v error -xerror -i "$run/$stem-$route.mp4" -map "0:a:$stream" -f s16le "$run/$stem-$route-$stream.pcm"
        cmp "$run/$stem-source-$stream.pcm" "$run/$stem-$route-$stream.pcm"
      done
    done
  fi
done
for state in selected plain activated; do
  cmd "$bin" --dvd-nav --menu "$run/disc" "$run/$state.png" "$state" 0 0 > "$run/$state.json"
done
pixel() { cmd convert "$1" -format "%[pixel:p{$2}]" info:; }
sel=$(pixel "$run/selected.png" 115,136)
plain=$(pixel "$run/plain.png" 115,136)
act=$(pixel "$run/activated.png" 115,136)
[[ "$sel" != "$plain" && "$act" != "$plain" && "$sel" != "$act" ]] || fail "button colors did not distinguish states: $sel / $plain / $act"
rgb() { cmd convert "$1" -format '%[fx:p{115,136}.r*255] %[fx:p{115,136}.g*255] %[fx:p{115,136}.b*255]' info:; }
cmd ffmpeg -v error -xerror -i "$run/disc/VIDEO_TS/VIDEO_TS.VOB" -an -sn -frames:v 1 -threads 1 "$run/video.png"
read -r vr vg vb <<< "$(rgb "$run/video.png")"
awk -v r="$vr" -v g="$vg" -v b="$vb" 'BEGIN{exit !(b>100 && r<10 && g<10)}' || fail 'source video already contains a button'
cmd "$bin" --dvd-nav --menu "$run/disc" "$run/later.png" selected 0 500 > "$run/later.json"
[[ $(pixel "$run/later.png" 115,136) == "$sel" ]] || fail 'timed selection disappeared'
if cmd "$bin" --dvd-nav --menu "$run/disc" "$run/invalid.png" activated 8 500 > "$run/invalid.log" 2>&1; then
  fail 'accepted a nonexistent button'
fi
[[ ! -e "$run/invalid.png" ]] || fail 'invalid selection wrote a picture'
read -r sr sg sb <<< "$(rgb "$run/selected.png")"
read -r pr pg pb <<< "$(rgb "$run/plain.png")"
read -r ar ag ab <<< "$(rgb "$run/activated.png")"
awk -v r="$sr" -v g="$sg" -v b="$sb" 'BEGIN{exit !(r>150 && g>150 && b<80)}' || fail 'selected arrow is not yellow'
awk -v r="$pr" -v g="$pg" -v b="$pb" 'BEGIN{exit !(g>80 && g>r*2 && g>b*2)}' || fail 'plain arrow is not green'
awk -v r="$ar" -v g="$ag" -v b="$ab" 'BEGIN{exit !(r>150 && r>g*3 && r>b*3)}' || fail 'activated arrow is not red'
for state in selected activated; do
  [[ $(pixel "$run/$state.png" 20,20) == "$(pixel "$run/plain.png" 20,20)" ]] || fail "$state changed menu background"
done
say "PASS DVD menu button pixels: selected=$sel plain=$plain activated=$act"
port=$(shuf -i 20000-50000 -n 1)
printf '\n\n\n\n\n\n\n\n\ntrue\n' > "$DISC_LIBRARY_DATA/settings"
CUDA_VISIBLE_DEVICES="" nice -n 19 "$bin" --serve "$port" > "$run/server.log" 2>&1 & server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
for i in $(seq 1 100); do [[ -f "$DISC_LIBRARY_DATA/harness-v2.key" ]] && break; sleep .1; done
[[ -f "$DISC_LIBRARY_DATA/harness-v2.key" ]] || fail 'RPC server did not create key'
key=$(cat "$DISC_LIBRARY_DATA/harness-v2.key")
body=$(jq -nc --arg s "$run/disc" --arg o "$run/rpc.png" '{jsonrpc:"2.0",id:1,method:"tools/call",params:{name:"dvd_nav",arguments:{action:"menu_picture",source:$s,output:$o,state:"selected",button:0,millis:0,menu_title:0,menu_number:1}}}')
cmd curl -fsS --retry 10 --retry-connrefused --retry-delay 1 -H "Authorization: Bearer $key" -H 'Content-Type: application/json' -d "$body" "http://127.0.0.1:$port/mcp" > "$run/rpc.json"
jq -e '.error == null and .result != null and .result.isError != true' "$run/rpc.json" > /dev/null || fail 'RPC returned error'
[[ -s "$run/rpc.png" ]] || fail 'RPC did not write PNG'
[[ $(pixel "$run/rpc.png" 115,136) == "$sel" ]] || fail 'RPC selected pixel differs from CLI'
say "PASS RPC menu_picture; outputs: $run"
