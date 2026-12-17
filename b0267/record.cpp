#include "sync.hpp"
#include <opencv2/imgcodecs.hpp>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <chrono>
#include <csignal>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <thread>

using namespace b0267;
using namespace std::chrono_literals;
namespace fs = std::filesystem;

namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

struct Options {
    fs::path out;
    int seconds = 0, quality = 70, exposure = 400;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "record.sh [--seconds N] [--out NEW_DIR] [--quality 1..100] [--exposure 1..1000]\n"
                         "Record /dev/video0 and /dev/video1 at " << fps << " fps. Default: until Ctrl+C.\n";
            std::exit(0);
        }
        if (++i == argc) throw std::runtime_error("Missing value for " + key);
        std::string value = argv[i];
        if (key == "--out") {
            o.out = value;
            continue;
        }
        int n;
        const auto end = value.data() + value.size();
        auto [p, ec] = std::from_chars(value.data(), end, n);
        if (ec != std::errc{} || p != end || n < 1)
            throw std::runtime_error("Expected a positive integer for " + key);
        if (key == "--seconds") o.seconds = n;
        else if (key == "--quality" && n <= 100) o.quality = n;
        else if (key == "--exposure" && n <= 1000) o.exposure = n;
        else throw std::runtime_error("Invalid option or range: " + key + " " + value);
    }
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

    Stream(int index, CounterMapping clock)
        : camera("/dev/video" + std::to_string(index)),
          timing(std::make_shared<Timing>("board" + std::to_string(index), clock)) {
        camera.start();
    }

    ~Stream() {
        running = false;
        if (worker.joinable()) worker.join();
    }

    void start(const Options& o, const std::atomic<bool>& recording) {
        worker = std::thread([&] {
            try {
                camera.warmup(o.exposure);
                while (running) {
                    auto frame = camera.next();
                    timing->observe(camera, frame);
                    if (!recording) continue;

                    // Tegra MMAP memory is slow for JPEG's repeated reads. Copy once
                    // and return the driver buffer independently of encoder latency.
                    Image image{frame.sequence, frame.eof_ns, cv::Mat(height, width, CV_8UC1)};
                    std::memcpy(image.pixels.data, frame.pixels, width * height);
                    std::lock_guard guard(lock);
                    if (images.size() == 8) throw std::runtime_error("Recording queue full");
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

std::ofstream output(const fs::path& path) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    return file;
}

struct Encoded {
    unsigned sequence;
    int64_t eof_ns;
    std::vector<unsigned char> jpeg;
};

Encoded encode(const Image& image, int quality) {
    Encoded result{image.sequence, image.eof_ns, {}};
    if (!cv::imencode(".jpg", image.pixels, result.jpeg, {cv::IMWRITE_JPEG_QUALITY, quality}))
        throw std::runtime_error("JPEG encoding failed");
    return result;
}

void record(const Options& o, Stream& a, Stream& b, const bcamsync::SyncSession& session,
            std::atomic<bool>& recording) {
    auto left = output(o.out / "board0.mjpeg");
    auto right = output(o.out / "board1.mjpeg");
    auto csv = output(o.out / "pairs.csv");
    csv << "pair,seq0,eof0_ns,offset0,bytes0,seq1,eof1_ns,offset1,bytes1,delta_ns\n";
    std::cout << "B-CamSync ready. Recording " << fs::absolute(o.out) << std::endl;
    recording = true;
    using Pair = std::pair<Encoded, Encoded>;
    std::deque<std::future<Pair>> pending;
    int64_t count = 0;
    auto write_pair = [&] {
        auto [x, y] = pending.front().get();
        pending.pop_front();
        auto delta = y.eof_ns - x.eof_ns;
        auto pos0 = left.tellp(), pos1 = right.tellp();
        left.write(reinterpret_cast<const char*>(x.jpeg.data()), x.jpeg.size());
        right.write(reinterpret_cast<const char*>(y.jpeg.data()), y.jpeg.size());
        csv << count << ',' << x.sequence << ',' << x.eof_ns << ',' << pos0 << ',' << x.jpeg.size()
            << ',' << y.sequence << ',' << y.eof_ns << ',' << pos1 << ',' << y.jpeg.size()
            << ',' << delta << '\n';
        if (++count % fps == 0)
            std::cout << count << " pairs, EOF delta " << delta / 1000 << " us" << std::endl;
    };
    for (int64_t i = 0; !interrupted && (!o.seconds || i < int64_t(o.seconds) * fps); ++i) {
        auto x = a.take(), y = b.take();
        // The start flag can land between callbacks of one pair. Only trim at entry.
        if (!i) {
            if (x.eof_ns + period_ns / 2 < y.eof_ns) x = a.take();
            else if (y.eof_ns + period_ns / 2 < x.eof_ns) y = b.take();
        }
        auto delta = y.eof_ns - x.eof_ns;
        auto status = session.status();
        if (!status.ready || std::abs(delta) > 1000000)
            throw std::runtime_error("Lost synchronization at pair " + std::to_string(i) +
                                     ", delta_ns=" + std::to_string(delta) + " " + status.fault);
        pending.push_back(std::async(std::launch::async, [x, y, &o] {
            return Pair{encode(x, o.quality), encode(y, o.quality)};
        }));
        if (pending.size() == 4) write_pair();
    }
    recording = false;
    while (!pending.empty()) write_pair();
    left.close();
    right.close();
    csv.close();
    std::cout << "Saved " << count << " pairs" << std::endl;
}

void run(const Options& o) {
    if (!fs::create_directories(o.out)) throw std::runtime_error("Output exists: " + o.out.string());
    CounterMapping clock;
    std::atomic<bool> recording{false};
    Stream a(0, clock), b(1, clock);
    a.start(o, recording);
    b.start(o, recording);
    while (!interrupted && (a.timing->snapshot().frames.empty() || b.timing->snapshot().frames.empty())) {
        a.check();
        b.check();
        std::this_thread::sleep_for(20ms);
    }
    if (interrupted) return;

    bcamsync::SyncSession session(config(), "jetson", {{"board0", a.timing}, {"board1", b.timing}});
    session.start();
    try {
        const auto end = std::chrono::steady_clock::now() + 90s;
        while (!interrupted) {
            a.check();
            b.check();
            auto status = session.status();
            if (!status.fault.empty()) throw std::runtime_error(status.fault);
            if (status.ready) {
                record(o, a, b, session, recording);
                break;
            }
            if (std::chrono::steady_clock::now() >= end)
                throw std::runtime_error("Timed out waiting for B-CamSync readiness");
            std::cout << "B-CamSync: " << status.state << std::endl;
            std::this_thread::sleep_for(1s);
        }
    } catch (...) {
        recording = false;
        throw;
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
