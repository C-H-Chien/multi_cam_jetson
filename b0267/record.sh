#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
if [[ ! -x "$src/build/record" ]]; then
    echo "Run $src/build.sh before recording." >&2
    exit 1
fi
exec "$src/build/record" "$@"
