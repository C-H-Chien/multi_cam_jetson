#!/bin/bash
# Check the index and decode both streams independently of the recorder.
set -euo pipefail
export LC_ALL=C
cd "${1:?usage: verify.sh RECORDING_DIR [30|40|45]}"
fps=${2:-45}
if [[ $fps != 30 && $fps != 40 && $fps != 45 ]]; then
    echo "Expected 30, 40 or 45 fps" >&2
    exit 1
fi
codec=mjpeg
if [[ -f board0.h264 ]]; then codec=h264; fi
size0=$(stat -c %s "board0.$codec")
size1=$(stat -c %s "board1.$codec")
pairs=$(awk -F, -v fps="$fps" -v size0="$size0" -v size1="$size1" '
    BEGIN { period=int(1e9/fps) }
    function valid(dt) { return dt >= period-250000 && dt <= period+250000 }
    NR == 1 { next }
    NF != 10 || $1 != NR-2 || $4 != pos0+0 || $8 != pos1+0 || $5 <= 0 || $9 <= 0 ||
        $7-$3 != $10 || $10 < -1000000 || $10 > 1000000 ||
        (NR > 2 && ($2 != seq0+1 || $6 != seq1+1 ||
          !valid($3-t0) || !valid($7-t1))) {
        print "Invalid index at line " NR > "/dev/stderr"
        bad=1
        exit 1
    }
    { seq0=$2; seq1=$6; t0=$3; t1=$7; pos0+=$5; pos1+=$9 }
    END {
        if (bad) exit 1
        if (NR < 2 || size0 != pos0 || size1 != pos1) {
            print "Empty recording or video file size mismatch" > "/dev/stderr"
            exit 1
        }
        print NR-1
    }
' pairs.csv)

for board in 0 1; do
    video="board$board.$codec"
    if [[ $codec == h264 ]]; then
        rate=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$video")
        if [[ $rate != "$fps/1" ]]; then
            echo "$video: expected $fps fps, got $rate" >&2
            exit 1
        fi
        ffprobe -v error -show_entries frame=width,height,pkt_pos,pkt_size -of compact=p=0 "$video" |
            awk -F'|' -v col=$((4+4*board)) -v n="$pairs" -v file="$video" '
                BEGIN { getline header < "pairs.csv" }
                /pkt_pos=/ {
                    split("", fields)
                    for (i=1; i<=NF; ++i) {
                        split($i, kv, "=")
                        fields[kv[1]]=kv[2]
                    }
                    getline row < "pairs.csv"
                    split(row, idx, ",")
                    ++frames
                    if (fields["width"] != 5120 || fields["height"] != 800 ||
                        fields["pkt_pos"] != idx[col] || fields["pkt_size"] != idx[col+1]) {
                        print file ": invalid decoded frame " frames > "/dev/stderr"
                        exit 1
                    }
                }
                END { if (frames != n) { print file ": frame count mismatch" > "/dev/stderr"; exit 1 } }
            '
    else
        bytes=$(gst-launch-1.0 -q filesrc location="$video" ! jpegparse ! jpegdec ! \
            video/x-raw,format=GRAY8,width=5120,height=800 ! fdsink fd=1 sync=false | wc -c)
        if (( bytes != pairs * 5120 * 800 )); then
            echo "$video: decoded size mismatch" >&2
            exit 1
        fi
    fi
    echo "$video: decoded $pairs frames at 5120x800"
done
awk -F, 'NR > 1 {print ($10 < 0 ? -$10 : $10)}' pairs.csv | sort -n |
    awk -v n="$pairs" 'NR == int((95*n+99)/100) {p95=$1}
        END {printf "Absolute EOF delta: p95 %.3f ms, max %.3f ms\n", p95/1e6, $1/1e6}'
