#pragma once

#include "camera.hpp"
#include <bcamsync/actuator.hpp>
#include <bcamsync/sync.hpp>
#include <cmath>
#include <deque>
#include <mutex>

namespace b0267 {
constexpr int limit_us = 49; // Two VTS lines on either side of the measured baseline.

inline bcamsync::SyncConfig config(int fps) {
    bcamsync::SyncConfig cfg;
    cfg.group_id = "jetson-b0267";
    cfg.fps = fps;
    cfg.nodes = {{"jetson", "", ""}};
    cfg.units = {{"board0", "jetson"}, {"board1", "jetson"}};
    cfg.reference_unit = "board0";
    cfg.phase_policy.startup_delta_us = limit_us;
    cfg.phase_policy.tracking_delta_us = limit_us;
    cfg.validate();
    return cfg;
}

// Tegra VI timestamps use the ARM system counter epoch despite the MONOTONIC flag.
// Share one offset between cameras and retain the untouched V4L2 time in every sample.
struct CounterMapping {
    int64_t offset_ns = 0, span_ns = INT64_MAX;

    CounterMapping() {
        uint64_t hz, ticks;
        asm volatile("mrs %0, cntfrq_el0" : "=r"(hz));
        for (int i = 0; i < 32; ++i) {
            const auto before = bcamsync::boot_time_ns();
            asm volatile("isb; mrs %0, cntvct_el0; isb" : "=r"(ticks) :: "memory");
            const auto after = bcamsync::boot_time_ns();
            if (after - before < span_ns) {
                span_ns = after - before;
                offset_ns = before + span_ns / 2 - int64_t(__uint128_t(ticks) * 1000000000 / hz);
            }
        }
    }
};

class Timing final : public bcamsync::SyncUnit {
    const std::string id;
    const CounterMapping clock;
    const CaptureMode mode;
    const int64_t period_us;
    mutable std::mutex lock;
    bcamsync::PhaseActuator actuator;
    bcamsync::PhaseActuator::Submission submitted{period_us};
    std::deque<bcamsync::FrameTiming> history;
    std::string session;
    uint64_t round = 0;

    static bcamsync::CorrectionStatus status(const bcamsync::PhaseActuator::State& s) {
        return {s.state, s.correction_id, s.restored_timestamp_ns};
    }

public:
    Timing(std::string name, CounterMapping mapping, CaptureMode mode)
        : id(name), clock(mapping), mode(mode), period_us(mode.period_ns() / 1000) {}

    void bind(const std::string& name, uint64_t number) override {
        std::lock_guard guard(lock);
        actuator.bind(name, number);
        session = name;
        round = number;
    }

    bcamsync::TimingSnapshot snapshot() const override {
        std::lock_guard guard(lock);
        return {id, bcamsync::boot_time_ns(), {history.begin(), history.end()},
                status(actuator.snapshot()), period_us - limit_us, period_us + limit_us};
    }

    bcamsync::CorrectionStatus adjust(const bcamsync::Pulse& p) override {
        std::lock_guard guard(lock);
        return status(actuator.adjust(session, round, p.correction_id, p.delta_us, p.count,
                                      p.expires_ns, bcamsync::boot_time_ns(), bcamsync::monotonic_ns(),
                                      period_us, period_us - limit_us, period_us + limit_us));
    }

    void cancel() override {
        std::lock_guard guard(lock);
        actuator.cancel(session, round);
    }

    std::string fault() const override { return {}; }

    void observe(Camera& camera, const Frame& frame) {
        if (!frame.pixels) throw std::runtime_error(id + ": invalid V4L2 buffer");
        const auto stamp = frame.eof_ns + clock.offset_ns;
        const auto age = bcamsync::boot_time_ns() - stamp;
        if (age < -1000000 || age > 250000000)
            throw std::runtime_error(id + ": unexpected EOF age (ns) " + std::to_string(age));

        // VTS readback describes the programmed period. Actual phase comes from EOF.
        const int lines = camera.lines();
        if (!mode.valid_lines(lines))
            throw std::runtime_error(id + ": unexpected VTS " + std::to_string(lines));
        const auto reported = std::lround(lines * line_us);
        int target;
        {
            std::lock_guard guard(lock);
            if (!history.empty()) {
                const auto& last = history.back();
                auto dt = stamp - last.timestamp_ns;
                if (frame.sequence != last.camera_sequence + 1 || !mode.valid_interval(dt))
                    throw std::runtime_error(id + ": discontinuity at sequence " + std::to_string(frame.sequence));
            }
            history.push_back({frame.sequence, frame.eof_ns, stamp, clock.span_ns,
                               submitted.duration_us, reported, submitted.correction_id});
            if (history.size() > 240) history.pop_front();
            actuator.observe_duration(submitted, frame.sequence, stamp, reported);
            submitted = actuator.next(period_us, bcamsync::monotonic_ns());
            target = mode.base_lines + std::lround((submitted.duration_us - period_us) / line_us);
        }
        if (target != lines) {
            if (id == "board0") throw std::runtime_error("Unexpected change to reference VTS");
            camera.set_lines(target);
        }
    }
};
} // namespace b0267
