#include "sync.hpp"
#include "pair_writer.hpp"
#ifdef HAVE_X264
#include "h264.hpp"
#endif
#include <opencv2/imgcodecs.hpp>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <chrono>
#include <csignal>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <future>
#include <iostream>
#include <optional>
#include <thread>

using namespace b0267;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

struct Options {
    fs::path out;
    std::string codec = "h264";
    CaptureMode mode = capture_mode(default_fps);
    int seconds = 0, exposure = 400;
    std::optional<int> quality, crf;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "record.sh [--fps 30|40|45] [--seconds N] [--out NEW_DIR] [--exposure 1..1000]\n"
                         "          [--codec h264 [--crf 1..51] | --codec mjpeg [--quality 1..100]]\n"
                         "By default, record both boards in H.264 at " << default_fps << " fps until Ctrl+C.\n";
            std::exit(0);
        }
        if (++i == argc) throw std::runtime_error("Missing value for " + key);
        std::string value = argv[i];
        if (key == "--codec") {
            if (value != "mjpeg" && value != "h264") throw std::runtime_error("Unknown codec: " + value);
            o.codec = value;
            continue;
        }
        if (key == "--out") {
            o.out = value;
            continue;
        }
        int n;
        const auto end = value.data() + value.size();
        auto [p, ec] = std::from_chars(value.data(), end, n);
        if (ec != std::errc{} || p != end || n < 1)
            throw std::runtime_error("Expected a positive integer for " + key);
        if (key == "--fps") o.mode = capture_mode(n);
        else if (key == "--seconds") o.seconds = n;
        else if (key == "--quality" && n <= 100) o.quality = n;
        else if (key == "--crf" && n <= 51) o.crf = n;
        else if (key == "--exposure" && n <= 1000) o.exposure = n;
        else throw std::runtime_error("Invalid option or range: " + key + " " + value);
    }
    if ((o.codec == "h264" && o.quality) || (o.codec == "mjpeg" && o.crf))
        throw std::runtime_error("Use --quality for MJPEG and --crf for H.264");
#ifndef HAVE_X264
    if (o.codec == "h264") throw std::runtime_error("H.264 needs libx264-dev. Install it and rebuild.");
#endif
    if (o.out.empty()) {
        auto now = std::time(nullptr);
        char name[32];
        std::strftime(name, sizeof(name), "%Y%m%d-%H%M%S", std::localtime(&now));
        o.out = fs::path("recordings") / name;
    }
    return o;
}

struct Image {
    unsigned sequence;
    int64_t eof_ns;
    cv::Mat pixels;
};

// Both capture threads stay live while SyncSession stops and restores controls.
class Stream {
    Camera camera;
    std::atomic<bool> running{true};
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Image> images;
    std::exception_ptr failure;
    std::thread worker;

public:
    std::shared_ptr<Timing> timing;

    Stream(int index, CounterMapping clock, CaptureMode mode)
        : camera("/dev/video" + std::to_string(index), mode),
          timing(std::make_shared<Timing>("board" + std::to_string(index), clock, mode)) {
        camera.start();
    }

    ~Stream() {
        running = false;
        if (worker.joinable()) worker.join();
    }

    void start(const Options& o, std::atomic<bool>& recording) {
        worker = std::thread([&] {
            try {
                camera.warmup(o.exposure);
                while (running) {
                    auto frame = camera.next();
                    timing->observe(camera, frame);
                    if (!recording) continue;

                    // Tegra MMAP memory is slow for repeated encoder reads. Copy once
                    // and return the driver buffer independently of encoder latency.
                    Image image{frame.sequence, frame.eof_ns, cv::Mat(height, width, CV_8UC1)};
                    std::memcpy(image.pixels.data, frame.pixels, width * height);
                    std::lock_guard guard(lock);
                    if (images.size() == 8) {
                        // Stop feeding the encoder, but keep timing live through session.stop().
                        recording = false;
                        failure = std::make_exception_ptr(std::runtime_error(
                            "Raw capture queue full (8 frames) at sequence " + std::to_string(frame.sequence)));
                        changed.notify_one();
                        continue;
                    }
                    images.push_back(std::move(image));
                    changed.notify_one();
                }
            } catch (...) {
                std::lock_guard guard(lock);
                failure = std::current_exception();
                changed.notify_one();
            }
        });
    }

    void check() {
        std::lock_guard guard(lock);
        if (failure) std::rethrow_exception(failure);
    }

    Image take() {
        std::unique_lock guard(lock);
        if (!changed.wait_for(guard, 3s, [&] { return failure || !images.empty(); }))
            throw std::runtime_error("Timed out waiting for a camera frame");
        if (failure) std::rethrow_exception(failure);
        Image result = std::move(images.front());
        images.pop_front();
        return result;
    }
};

Encoded jpeg(const Image& image, int quality) {
    Encoded result{image.sequence, image.eof_ns, {}};
    if (!cv::imencode(".jpg", image.pixels, result.bytes, {cv::IMWRITE_JPEG_QUALITY, quality}))
        throw std::runtime_error("JPEG encoding failed");
    return result;
}

void record(const Options& o, Stream& a, Stream& b, const bcamsync::SyncSession& session,
            std::atomic<bool>& recording, PairWriter& writer) {
#ifdef HAVE_X264
    std::optional<H264Encoder> enc0, enc1;
    if (o.codec == "h264") {
        enc0.emplace(o.crf.value_or(23), o.mode.fps);
        enc1.emplace(o.crf.value_or(23), o.mode.fps);
    }
#endif
    std::cout << "B-CamSync ready. Recording " << o.codec << " at " << o.mode.fps
              << " fps to " << fs::absolute(o.out) << std::endl;
    recording = true;
    std::deque<std::future<Pair>> pending;
    auto drain_jpeg = [&] {
        writer.submit(pending.front().get());
        pending.pop_front();
    };
    for (int64_t i = 0; !interrupted && (!o.seconds || i < int64_t(o.seconds) * o.mode.fps); ++i) {
        auto x = a.take(), y = b.take();
        // The start flag can land between callbacks of one pair. Only trim at entry.
        if (!i) {
            const auto half_period = o.mode.period_ns() / 2;
            if (x.eof_ns + half_period < y.eof_ns) x = a.take();
            else if (y.eof_ns + half_period < x.eof_ns) y = b.take();
        }
        auto delta = y.eof_ns - x.eof_ns;
        auto status = session.status();
        if (!status.ready || std::abs(delta) > 1000000)
            throw std::runtime_error("Lost synchronization at pair " + std::to_string(i) +
                                     ", delta_ns=" + std::to_string(delta) + " " + status.fault);
#ifdef HAVE_X264
        if (enc0) {
            // Parallelize across boards. Keep successive frames on each encoder ordered.
            auto first = std::async(std::launch::async, [&] { return enc0->encode(x.pixels.data, i); });
            auto second = enc1->encode(y.pixels.data, i);
            writer.submit({{x.sequence, x.eof_ns, first.get()}, {y.sequence, y.eof_ns, std::move(second)}});
            continue;
        }
#endif
        pending.push_back(std::async(std::launch::async, [x, y, quality = o.quality.value_or(70)] {
            return Pair{jpeg(x, quality), jpeg(y, quality)};
        }));
        if (pending.size() == 4) drain_jpeg();
    }
    recording = false;
    while (!pending.empty()) drain_jpeg();
}

void run(const Options& o) {
    if (!fs::create_directories(o.out)) throw std::runtime_error("Output exists: " + o.out.string());
    CounterMapping clock;
    std::atomic<bool> recording{false};
    Stream a(0, clock, o.mode), b(1, clock, o.mode);
    a.start(o, recording);
    b.start(o, recording);
    while (!interrupted && (a.timing->snapshot().frames.empty() || b.timing->snapshot().frames.empty())) {
        a.check();
        b.check();
        std::this_thread::sleep_for(20ms);
    }
    if (interrupted) return;

    bcamsync::SyncSession session(config(o.mode.fps), "jetson", {{"board0", a.timing}, {"board1", b.timing}});
    session.start();
    const auto end = std::chrono::steady_clock::now() + 90s;
    while (!interrupted) {
        a.check();
        b.check();
        auto status = session.status();
        if (!status.fault.empty()) throw std::runtime_error(status.fault);
        if (status.ready) {
            PairWriter writer(o.out, o.codec, o.mode.fps);
            try {
                record(o, a, b, session, recording, writer);
            } catch (...) {
                recording = false;
                throw;
            }
            writer.finish();
            break;
        }
        if (std::chrono::steady_clock::now() >= end)
            throw std::runtime_error("Timed out waiting for B-CamSync readiness");
        std::cout << "B-CamSync: " << status.state << std::endl;
        std::this_thread::sleep_for(1s);
    }
    session.stop();
}
} // namespace

int main(int argc, char** argv) try {
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    run(parse(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "Recording failed: " << e.what() << std::endl;
    return 1;
}
