#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace b0267 {
struct Encoded {
    unsigned sequence;
    int64_t eof_ns;
    std::vector<unsigned char> bytes;
};

using Pair = std::pair<Encoded, Encoded>;

// A single writer preserves pair order. Only compressed pairs count toward the limit.
class PairWriter {
    static constexpr size_t max_queued_bytes = 2ULL * 1024 * 1024 * 1024;
    std::ofstream left, right, csv;
    const int fps;
    std::mutex lock;
    std::condition_variable changed;
    std::deque<Pair> pending;
    size_t queued_bytes = 0;
    bool closing = false;
    std::exception_ptr failure;
    int64_t written = 0;
    std::thread worker;

    static size_t buffer_bytes(const Pair& pair) {
        return pair.first.bytes.capacity() + pair.second.bytes.capacity();
    }

    void write_pair(const Encoded& x, const Encoded& y) {
        auto start = std::chrono::steady_clock::now();
        auto pos0 = left.tellp(), pos1 = right.tellp();
        left.write(reinterpret_cast<const char*>(x.bytes.data()), x.bytes.size());
        right.write(reinterpret_cast<const char*>(y.bytes.data()), y.bytes.size());
        auto delta = y.eof_ns - x.eof_ns;
        csv << written << ',' << x.sequence << ',' << x.eof_ns << ',' << pos0 << ',' << x.bytes.size()
            << ',' << y.sequence << ',' << y.eof_ns << ',' << pos1 << ',' << y.bytes.size()
            << ',' << delta << '\n';
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (elapsed >= std::chrono::milliseconds(250))
            std::cerr << "Slow write at pair " << written << ": "
                      << std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() << " ms\n";
        if (++written % fps == 0)
            std::cout << written << " pairs, EOF delta " << delta / 1000 << " us" << std::endl;
    }

    void drain() {
        try {
            for (;;) {
                std::unique_lock guard(lock);
                changed.wait(guard, [&] { return closing || !pending.empty(); });
                if (pending.empty()) break;
                auto pair = std::move(pending.front());
                pending.pop_front();
                queued_bytes -= buffer_bytes(pair);
                guard.unlock();
                write_pair(pair.first, pair.second);
            }
            left.close();
            right.close();
            csv.close();
        } catch (...) {
            std::lock_guard guard(lock);
            failure = std::current_exception();
        }
    }

    void stop() {
        {
            std::lock_guard guard(lock);
            closing = true;
        }
        changed.notify_one();
        worker.join();
    }

public:
    PairWriter(const std::filesystem::path& dir, const std::string& codec, int fps)
        : left(dir / ("board0." + codec), std::ios::binary),
          right(dir / ("board1." + codec), std::ios::binary), csv(dir / "pairs.csv"), fps(fps) {
        for (auto* file : {&left, &right, &csv})
            file->exceptions(std::ios::badbit | std::ios::failbit);
        csv << "pair,seq0,eof0_ns,offset0,bytes0,seq1,eof1_ns,offset1,bytes1,delta_ns\n";
        worker = std::thread(&PairWriter::drain, this);
    }

    ~PairWriter() {
        if (worker.joinable()) stop();
    }

    void submit(Pair pair) {
        const size_t bytes = buffer_bytes(pair);
        {
            std::lock_guard guard(lock);
            if (failure) std::rethrow_exception(failure);
            if (queued_bytes + bytes > max_queued_bytes)
                throw std::runtime_error("Encoded write queue full (2 GiB) at sequence " +
                                         std::to_string(pair.first.sequence));
            pending.push_back(std::move(pair));
            queued_bytes += bytes;
        }
        changed.notify_one();
    }

    void finish() {
        stop();
        if (failure) std::rethrow_exception(failure);
        std::cout << "Saved " << written << " pairs" << std::endl;
    }
};
} // namespace b0267
