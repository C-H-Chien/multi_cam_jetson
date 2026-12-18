#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
if [[ ! -x "$src/build/preview" ]]; then
    echo "Run $src/build.sh before previewing." >&2
    exit 1
fi
exec "$src/build/preview" "$@"
