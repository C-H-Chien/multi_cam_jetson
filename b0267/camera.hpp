#pragma once

#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <system_error>
#include <vector>

namespace b0267 {
constexpr int width = 5120, height = 800, fps = 30;
constexpr int64_t period_ns = 1000000000 / fps;
constexpr int base_lines = 1360;
constexpr double line_us = 24.5;

constexpr bool valid_interval(int64_t ns) {
    return ns >= period_ns - 250000 && ns <= period_ns + 250000;
}

struct Frame {
    unsigned sequence;
    int64_t eof_ns;
    const unsigned char* pixels; // Valid until the next dequeue.
};

// Arducam private sensor register ABI, also used by recorder/utils.py.
struct Register { uint16_t address, value; };
constexpr auto read_reg = _IOWR('V', BASE_VIDIOC_PRIVATE, Register);
constexpr auto write_reg = _IOWR('V', BASE_VIDIOC_PRIVATE + 1, Register);
constexpr unsigned frame_rate = V4L2_CID_USER_BASE + 0x1006;

class Camera {
    const std::string path;
    int fd;
    std::vector<v4l2_buffer> buffers;
    std::vector<void*> mappings;
    v4l2_buffer held{};
    bool streaming = false;
    v4l2_control rate{frame_rate, 0}, exposure{V4L2_CID_EXPOSURE, 0};

    void call(unsigned long op, void* data) const {
        int rc;
        do { rc = ioctl(fd, op, data); } while (rc < 0 && errno == EINTR);
        if (rc < 0)
            throw std::system_error(errno, std::generic_category(), path + " ioctl " + std::to_string(op));
    }

    int sensor(uint16_t address) const {
        Register reg{address, 0};
        call(read_reg, &reg);
        return reg.value;
    }

public:
    explicit Camera(std::string device) : path(device), fd(open(path.c_str(), O_RDWR | O_NONBLOCK)) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    }
    Camera(const Camera&) = delete;

    ~Camera() {
        if (streaming) {
            auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            if (ioctl(fd, VIDIOC_S_CTRL, &rate) < 0) perror("restore frame rate");
            if (ioctl(fd, VIDIOC_S_CTRL, &exposure) < 0) perror("restore exposure");
            if (ioctl(fd, VIDIOC_STREAMOFF, &type) < 0) perror("stream off");
        }
        for (size_t i = 0; i < mappings.size(); ++i)
            munmap(mappings[i], buffers[i].length);
        close(fd);
    }

    void start() {
        v4l2_format f{};
        f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        auto& pix = f.fmt.pix;
        pix.width = width;
        pix.height = height;
        pix.pixelformat = V4L2_PIX_FMT_GREY;
        call(VIDIOC_S_FMT, &f);
        if (pix.width != width || pix.height != height || pix.bytesperline != width ||
            pix.pixelformat != V4L2_PIX_FMT_GREY)
            throw std::runtime_error(path + ": expected packed 5120x800 GREY");

        // Selecting this mode changes the driver's allowed frame rates.
        call(VIDIOC_G_CTRL, &rate);
        call(VIDIOC_G_CTRL, &exposure);
        v4l2_requestbuffers req{};
        req.count = 8;
        req.type = f.type;
        req.memory = V4L2_MEMORY_MMAP;
        call(VIDIOC_REQBUFS, &req);
        if (req.count < 2) throw std::runtime_error(path + ": insufficient buffers");
        buffers.resize(req.count);
        for (unsigned i = 0; i < req.count; ++i) {
            auto& b = buffers[i];
            b.type = req.type;
            b.memory = req.memory;
            b.index = i;
            call(VIDIOC_QUERYBUF, &b);
            if (b.length < width * height) throw std::runtime_error(path + ": short buffer");
            void* p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
            if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), path + " mmap");
            mappings.push_back(p);
            call(VIDIOC_QBUF, &b);
        }
        call(VIDIOC_STREAMON, &f.type);
        streaming = true;
    }

    // Set controls on the live stream. Startup buffers can be flagged as errors.
    void warmup(int shutter) {
        // Drain two buffer rotations. The Jetson driver resets controls during startup.
        for (size_t i = 0; i < 2 * buffers.size(); ++i) next();
        v4l2_control speed{frame_rate, fps}, light{V4L2_CID_EXPOSURE, shutter};
        call(VIDIOC_S_CTRL, &speed);
        call(VIDIOC_S_CTRL, &light);
        int consecutive = 0;
        Frame prev{};
        for (int i = 0; i < 100; ++i) {
            auto frame = next();
            auto dt = frame.eof_ns - prev.eof_ns;
            bool clean = prev.pixels && frame.pixels && frame.sequence == prev.sequence + 1 &&
                         valid_interval(dt);
            consecutive = clean ? consecutive + 1 : 0;
            if (consecutive == 8) {
                if (lines() != base_lines) throw std::runtime_error(path + ": unexpected baseline VTS");
                return;
            }
            prev = frame;
        }
        throw std::runtime_error(path + ": cannot establish " + std::to_string(fps) + " fps");
    }

    Frame next() {
        if (held.type) call(VIDIOC_QBUF, &held);
        pollfd p{fd, POLLIN, 0};
        int rc;
        do { rc = poll(&p, 1, 2000); } while (rc < 0 && errno == EINTR);
        if (rc <= 0) throw std::system_error(rc ? errno : ETIMEDOUT, std::generic_category(), path);
        held = {};
        held.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        held.memory = V4L2_MEMORY_MMAP;
        call(VIDIOC_DQBUF, &held);
        auto flags = held.flags;
        if ((flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC ||
            (flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK) != V4L2_BUF_FLAG_TSTAMP_SRC_EOF)
            throw std::runtime_error(path + ": expected monotonic EOF timestamps");
        auto t = held.timestamp;
        bool valid = !(flags & V4L2_BUF_FLAG_ERROR) && held.bytesused == width * height;
        return {held.sequence, t.tv_sec * 1000000000L + t.tv_usec * 1000L,
                valid ? static_cast<unsigned char*>(mappings.at(held.index)) : nullptr};
    }

    int lines() const { return sensor(0x380e) * 256 + sensor(0x380f); }

    // All supported corrections stay in the same high byte of the frame length.
    void set_lines(int lines) {
        if (lines < base_lines - 2 || lines > base_lines + 2)
            throw std::runtime_error(path + ": VTS outside calibrated range");
        Register reg{0x380f, static_cast<uint16_t>(lines & 0xff)};
        call(write_reg, &reg);
    }
};
} // namespace b0267
