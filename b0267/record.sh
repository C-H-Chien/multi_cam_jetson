#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
build=$src/build
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DB0267_FETCH_DEPS=ON --log-level=NOTICE
cmake --build "$build" --target record
exec "$build/record" "$@"
