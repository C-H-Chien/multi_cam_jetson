#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DB0267_FETCH_DEPS=ON --log-level=NOTICE
cmake --build "$src/build"
