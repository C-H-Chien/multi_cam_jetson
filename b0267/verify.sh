#!/bin/bash
# Check the index and decode both streams independently of the recorder.
set -euo pipefail
export LC_ALL=C
cd "${1:?usage: verify.sh RECORDING_DIR [30|40]}"
fps=${2:-30}
if [[ $fps != 30 && $fps != 40 ]]; then
    echo "Expected 30 or 40 fps" >&2
    exit 1
fi
pairs=$(awk -F, -v fps="$fps" -v size0="$(stat -c %s board0.mjpeg)" -v size1="$(stat -c %s board1.mjpeg)" '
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
            print "Empty recording or MJPEG file size mismatch" > "/dev/stderr"
            exit 1
        }
        print NR-1
    }
' pairs.csv)

for video in board{0,1}.mjpeg; do
    bytes=$(gst-launch-1.0 -q filesrc location="$video" ! jpegparse ! jpegdec ! \
        video/x-raw,format=GRAY8,width=5120,height=800 ! fdsink fd=1 sync=false | wc -c)
    if (( bytes != pairs * 5120 * 800 )); then
        echo "$video: decoded size mismatch" >&2
        exit 1
    fi
    echo "$video: decoded $pairs frames at 5120x800 GRAY8"
done
awk -F, 'NR > 1 {print ($10 < 0 ? -$10 : $10)}' pairs.csv | sort -n |
    awk -v n="$pairs" 'NR == int((95*n+99)/100) {p95=$1}
        END {printf "Absolute EOF delta: p95 %.3f ms, max %.3f ms\n", p95/1e6, $1/1e6}'
