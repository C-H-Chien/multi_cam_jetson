#include "stream.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <csignal>
#include <cstdlib>
#include <iostream>

using namespace b0267;

namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

CaptureOptions parse(int argc, char** argv) {
    CaptureOptions o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help") {
            std::cout << "preview.sh [--fps 30|40|45] [--exposure 1..1000]\n"
                         "Press Q or Esc in the preview window to quit.\n";
            std::exit(0);
        }
        if (++i == argc) throw std::runtime_error("Missing value for " + key);
        std::string value = argv[i];
        if (!o.set_capture_option(key, positive_integer(key, value)))
            throw std::runtime_error("Invalid option or range: " + key + " " + value);
    }
    return o;
}

void preview(const CaptureOptions& o) {
    constexpr auto window = "B0267 preview";
    constexpr int rows = height / 4, cols = width / 4;
    cv::Mat canvas(2 * rows, cols, CV_8UC1);
    auto top = canvas.rowRange(0, rows);
    auto bottom = canvas.rowRange(rows, 2 * rows);
    cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::resizeWindow(window, cols, 2 * rows);

    CounterMapping clock;
    std::atomic<bool> displaying{true};
    Stream a(0, clock, o.mode), b(1, clock, o.mode);
    a.start(o, displaying, Delivery::latest);
    b.start(o, displaying, Delivery::latest);

    wait_for_cameras(a, b, interrupted);
    if (interrupted) return;
    bcamsync::SyncSession session(config(o.mode.fps), "jetson", {{"board0", a.timing}, {"board1", b.timing}});
    session.start();
    while (!interrupted) {
        auto x = a.take(), y = b.take();
        align_frames(a, b, x, y, o.mode);

        auto status = session.status();
        if (!status.fault.empty()) throw std::runtime_error(status.fault);
        cv::resize(x.pixels, top, top.size(), 0, 0, cv::INTER_AREA);
        cv::resize(y.pixels, bottom, bottom.size(), 0, 0, cv::INTER_AREA);
        cv::imshow(window, canvas);
        const int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q' || cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1)
            break;
    }
    displaying = false;
    session.stop();
}
} // namespace

int main(int argc, char** argv) try {
    std::signal(SIGINT, interrupt);
    std::signal(SIGTERM, interrupt);
    preview(parse(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "Preview failed: " << e.what() << std::endl;
    return 1;
}
