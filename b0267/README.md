# Record two B0267 boards on Jetson

Run these commands on the Jetson from the repository root. Each board supplies one 5120×800 GREY strip containing four 1280×800 views. The recorder uses `/dev/video0` as the reference and adjusts `/dev/video1` to follow it at a nominal 30 fps.

## Quick start

Install CMake 3.18+, a C++17 compiler, OpenCV development files with JPEG support, and the [B-CamSync core library](https://github.com/Brown-LEMS/B-CamSync/blob/main/docs/installation.md). The script builds the executable in `b0267/build` and links directly to `BCamSync::bcamsync`. It requires neither Python at runtime nor the managed capture add-on. The user must have read/write access to both camera devices.

For the tested ARM64 wheel installation, point CMake at the directory containing `include/bcamsync` and `lib/cmake/BCamSync` before the first build. Adjust the path for your installation. A standard system CMake prefix needs no export.

```sh
export CMAKE_PREFIX_PATH="$HOME/bcam-env/lib/python3.11/site-packages"
./b0267/record.sh --seconds 10 --out recordings/test01
./b0267/verify.sh recordings/test01
```

For continuous recording, run `./b0267/record.sh` and press Ctrl+C to finish pending pairs and close the files. The default output directory is `recordings/YYYYMMDD-HHMMSS` under the current directory. An explicit `--out` must name a new directory. Check free space before long runs. A 10-second test at quality 70 used about 177 MiB for both boards combined. Image content affects file size.

- `--seconds N` saves N × 30 pairs after B-CamSync reports ready. Calibration time is excluded.
- `--quality N` controls JPEG quality from 1 through 100, default 70.
- `--exposure N` sets both boards' V4L2 exposure control after streaming begins, default 400. The recorder accepts 1 through 1000 to leave room for frame-length adjustments.

## Files and checks

- `board0.mjpeg` and `board1.mjpeg` contain consecutive grayscale JPEGs in pair order. For playback with FFplay, use `ffplay -f mjpeg -framerate 30 recordings/test01/board0.mjpeg`.
- `pairs.csv` has one row per pair, starting at zero. For each board it gives the driver sequence, original V4L2 end-of-frame timestamp in nanoseconds, byte offset and JPEG size. `delta_ns` is board 1 time minus board 0 time. Use these timestamps for timing analysis. The elementary MJPEG streams have no embedded clock.
- `verify.sh` needs GStreamer tools with `jpegparse` and `jpegdec`. It checks sequence continuity, cadence, timestamp differences, index offsets and file sizes, then decodes both streams and checks total GRAY8 output sizes. For earlier 40 fps recordings, run `./b0267/verify.sh RECORDING_DIR 40`.

## Timing contract

The adapter targets the Arducam Jetson driver and B0267 mode tested on L4T R36.5. It checks for a 1360-line frame length after selecting 30 fps. It uses the Arducam private sensor ioctl to read frame length and applies only B-CamSync requests within ±2 lines (about 24.5 µs per line) through the follower's VTS low byte. The driver can change the frame rate range when selecting this mode. The recorder restores the mode's saved rate and exposure on exit.

The [B-CamSync session](https://github.com/Brown-LEMS/B-CamSync/blob/main/docs/integration.md) receives original EOF timestamps and their mapping from the Tegra system counter to boot time. Capture continues during session shutdown so the library can restore baseline timing. A requested-stop warning from B-CamSync is expected after saving.

Recording stops with an error on a frame discontinuity, loss of readiness, a pair over 1 ms apart, or a full queue. Inspect partial output with the verifier before using it. The measured differences describe driver EOF timing. Measuring optical exposure alignment requires a shared optical target.
