# Record two B0267 boards on Jetson

Run these commands on the Jetson from the repository root. Each board supplies one 5120×800 GREY strip containing four 1280×800 views. The recorder uses `/dev/video0` as the reference and adjusts `/dev/video1` to follow it at a nominal 30 fps.

## Quick start

Install CMake 3.18+, a C++17 compiler, OpenCV development files with JPEG support, and the [B-CamSync core library](https://github.com/Brown-LEMS/B-CamSync/blob/main/docs/installation.md). The script builds the executable in `b0267/build` and links directly to `BCamSync::bcamsync`. It requires neither Python at runtime nor the managed capture add-on. The user must have read/write access to both camera devices.

The default is **H.264 at 30 fps**. Install `libx264-dev` before the first build and `ffmpeg` for its `ffprobe` verifier. CMake detects x264 at configure time.

For the tested ARM64 wheel installation, point CMake at the directory containing `include/bcamsync` and `lib/cmake/BCamSync` before the first build. Adjust the path for your installation. A standard system CMake prefix needs no export.

```sh
export CMAKE_PREFIX_PATH="$HOME/bcam-env/lib/python3.11/site-packages"
./b0267/record.sh --seconds 60 --out recordings/h264-demo
./b0267/verify.sh recordings/h264-demo
```

To record MJPEG, select it explicitly. This mode can run without x264.

```sh
./b0267/record.sh --codec mjpeg --seconds 10 --out recordings/mjpeg-demo
./b0267/verify.sh recordings/mjpeg-demo
```

For continuous recording, omit `--seconds` and press Ctrl+C to finish pending pairs and close the files. Wait for `Saved N pairs` before removing storage. The default output directory is `recordings/YYYYMMDD-HHMMSS` under the current directory. An explicit `--out` must name a new directory. Check free space before long runs.

- `--seconds N` saves N × 30 pairs after B-CamSync reports ready. Calibration time is excluded.
- `--codec h264` is the default and uses two CPU encoders. `--crf N` sets the x264 constant rate factor from 1 through 51, default 23. Lower values retain more detail and generally increase file size.
- With `--codec mjpeg`, `--quality N` controls JPEG quality from 1 through 100, default 70.
- `--exposure N` sets both boards' V4L2 exposure control after streaming begins, default 400. The recorder accepts 1 through 1000 to leave room for frame-length adjustments.

## Files and checks

- `board0.mjpeg` and `board1.mjpeg` contain consecutive grayscale JPEGs in pair order. For playback with FFplay, use `ffplay -f mjpeg -framerate 30 recordings/mjpeg-demo/board0.mjpeg`.
- `board0.h264` and `board1.h264` contain Annex B elementary streams. Play with `ffplay recordings/h264-demo/board0.h264`. To seek to a specific frame, decode from the preceding keyframe. The maximum keyframe interval is 60 frames.
- `pairs.csv` has one row per pair, starting at zero. For each board it gives the driver sequence, original V4L2 end-of-frame timestamp in nanoseconds, byte offset and encoded byte count. `delta_ns` is board 1 time minus board 0 time. Use these timestamps for timing analysis.
- `verify.sh` checks sequence continuity, cadence, timestamp differences, index offsets and file sizes. For H.264, it uses FFprobe to decode each frame and compare dimensions, packet positions and sizes with the index. For MJPEG, it uses GStreamer tools with `jpegparse` and `jpegdec` to check total decoded GRAY8 output sizes. For earlier 40 fps recordings, run `./b0267/verify.sh RECORDING_DIR 40`.

## Jetson Orin Nano measurements

With the 15 W power profile, two 5120×800 boards and exposure 400, x264 at CRF 23 recorded 1,800 consecutive pairs in a 60-second test. Both streams decoded fully. Together they used 288 MiB. A separate 10-second MJPEG run at quality 70 used 176 MiB for 300 pairs. These runs measured different frames. Storage and encoding throughput depend on motion, detail and noise.

Each x264 encoder reads full-range grayscale directly, using the `ultrafast` preset, `zerolatency` tuning and three slice threads. Encoding runs concurrently across boards. Each stream emits one access unit per frame in capture order. The cameras continue supplying timing to B-CamSync during encoding and disk writes.

## Timing contract

The adapter targets the Arducam Jetson driver and B0267 mode tested on L4T R36.5. It checks for a 1360-line frame length after selecting 30 fps. It uses the Arducam private sensor ioctl to read frame length and applies only B-CamSync requests within ±2 lines (about 24.5 µs per line) through the follower's VTS low byte. The driver can change the frame rate range when selecting this mode. The recorder restores the mode's saved rate and exposure on exit.

The [B-CamSync session](https://github.com/Brown-LEMS/B-CamSync/blob/main/docs/integration.md) receives original EOF timestamps and their mapping from the Tegra system counter to boot time. Capture continues during session shutdown so the library can restore baseline timing. A requested-stop warning from B-CamSync is expected after saving.

A dedicated writer saves both streams and the CSV in pair order. During storage stalls the queue grows on demand up to 2 GiB of encoded buffers. A `Slow write` message reports a pair that took at least 250 ms to write. Progress counts written pairs, so it can pause while capture continues.

Recording stops with an error on a frame discontinuity, loss of readiness, a pair over 1 ms apart, or a full queue. The error distinguishes an eight-frame raw capture backlog from a full encoded write queue. Inspect partial output with the verifier before using it. The measured differences describe driver EOF timing. Measuring optical exposure alignment requires a shared optical target.
