#pragma once

#include "sync.hpp"
#include <opencv2/core.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace b0267 {
inline int positive_integer(const std::string& key, const std::string& value) {
    int n;
    const auto end = value.data() + value.size();
    auto [p, ec] = std::from_chars(value.data(), end, n);
    if (ec != std::errc{} || p != end || n < 1)
        throw std::runtime_error("Expected a positive integer for " + key);
    return n;
}

struct CaptureOptions {
    CaptureMode mode = capture_mode(default_fps);
    int exposure = 400;

    bool set_capture_option(const std::string& key, int n) {
        if (key == "--fps") mode = capture_mode(n);
        else if (key == "--exposure" && n <= 1000) exposure = n;
        else return false;
        return true;
    }
};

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

    void start(const CaptureOptions& o, std::atomic<bool>& recording) {
        worker = std::thread([this, exposure = o.exposure, &recording] {
            try {
                camera.warmup(exposure);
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
        if (!changed.wait_for(guard, std::chrono::seconds(3), [&] { return failure || !images.empty(); }))
            throw std::runtime_error("Timed out waiting for a camera frame");
        if (failure) std::rethrow_exception(failure);
        Image result = std::move(images.front());
        images.pop_front();
        return result;
    }
};
} // namespace b0267
