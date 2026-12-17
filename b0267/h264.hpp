#pragma once

#include "camera.hpp"
#include <x264.h>

namespace b0267 {
// One ordered, full-range monochrome Annex B stream per board.
class H264Encoder {
    x264_t* encoder;

public:
    explicit H264Encoder(int crf) {
        x264_param_t p;
        if (x264_param_default_preset(&p, "ultrafast", "zerolatency") < 0)
            throw std::runtime_error("Invalid x264 preset");
        p.i_width = width;
        p.i_height = height;
        p.i_csp = X264_CSP_I400;
        p.vui.b_fullrange = 1;
        p.i_threads = 3;
        p.i_fps_num = fps;
        p.i_fps_den = 1;
        p.i_timebase_num = 1;
        p.i_timebase_den = fps;
        p.i_keyint_max = 2 * fps;
        p.b_repeat_headers = 1;
        p.b_annexb = 1;
        p.rc.i_rc_method = X264_RC_CRF;
        p.rc.f_rf_constant = crf;
        p.i_log_level = X264_LOG_WARNING;
        encoder = x264_encoder_open(&p);
        if (!encoder) throw std::runtime_error("Cannot open monochrome x264 encoder");
    }
    H264Encoder(const H264Encoder&) = delete;
    ~H264Encoder() { x264_encoder_close(encoder); }

    std::vector<unsigned char> encode(unsigned char* pixels, int64_t index) {
        x264_picture_t input, output;
        x264_picture_init(&input);
        input.img.i_csp = X264_CSP_I400;
        input.img.i_plane = 1;
        input.img.i_stride[0] = width;
        input.img.plane[0] = pixels;
        input.i_pts = index;
        x264_nal_t* nals;
        int count;
        int size = x264_encoder_encode(encoder, &nals, &count, &input, &output);
        // The CSV requires one complete access unit per input, without reordering.
        if (size <= 0 || count == 0 || output.i_pts != index || x264_encoder_delayed_frames(encoder))
            throw std::runtime_error("Expected one immediate x264 access unit");
        return {nals[0].p_payload, nals[0].p_payload + size};
    }
};
} // namespace b0267
