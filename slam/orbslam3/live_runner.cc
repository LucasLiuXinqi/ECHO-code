// SPDX-License-Identifier: GPL-3.0-or-later
// ECHO live ORB-SLAM3 runner: stereo frames and IMU samples arrive on stdin (slam/live/protocol.py), one pose line
// per frame leaves on stdout. At end of input it shuts ORB-SLAM3 down and writes keyframes.tsv (every keyframe's
// IMU bias; slam/orbslam3/imu_bias.py turns a live session into a warm-start calibration).
//
// usage: echo_live_runner vocabulary settings rect_rotation.txt output_dir stereo_imu|stereo
// stdin, little-endian, per frame:
//   "ECHL" u32 version(1) i64 t_ns u32 width u32 height u32 n_imu
//   n_imu x (i64 t_ns, f32 gx gy gz ax ay az)   camera clock, SI; frame 0's samples are ignored
//   width*height bytes left gray, width*height bytes right gray
// "ECHR" (4 bytes, between frames) resets the active map: ORB-SLAM3 clears it on the next frame and starts a new one
//   (System::ResetActiveMap, the path it takes itself when tracking fails early; the IMU warm start applies again).
// "ECHE" (or end of input) ends the session.
// stdout: "ECHO-LIVE: ready" once the vocabulary is loaded, then one tab-separated line per frame:
//   P t_ns state imu_initialized map_id map_revision processing_ms valid tx ty tz qx qy qz qw
//   (state: ORB-SLAM3 tracking state, 2 = OK; the pose is the raw left camera in the map frame, T_WC; empty if invalid;
//   map_revision counts map-wide corrections, EchoObserver::map_big_revision, not the local BA after each keyframe)
#include "echo_observer.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

static bool read_exact(void* buffer, size_t size) {
    return size == 0 || std::fread(buffer, 1, size, stdin) == size;
}

template <typename T> static T read_value() {
    T value;
    if (!read_exact(&value, sizeof(T))) throw std::runtime_error("input ended inside a frame");
    return value;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: echo_live_runner vocabulary settings rect_rotation.txt output_dir stereo_imu|stereo\n";
        return 2;
    }
    try {
        const std::string mode(argv[5]);
        const bool inertial = mode == "stereo_imu";
        if (!inertial && mode != "stereo") throw std::runtime_error("invalid mode");
        std::ifstream rf(argv[3]);
        Eigen::Matrix3f rotation;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) if (!(rf >> rotation(i, j))) throw std::runtime_error("invalid rectification rotation");
        const Sophus::SE3f T_rect_raw(rotation, Eigen::Vector3f::Zero());
        ORB_SLAM3::System slam(argv[1], argv[2], inertial ? ORB_SLAM3::System::IMU_STEREO : ORB_SLAM3::System::STEREO, false);
        std::cout << std::setprecision(9);
        std::cout << "ECHO-LIVE: ready" << std::endl;            // live_slam.py starts its sources on this line
        std::vector<uint8_t> left, right;
        int64_t origin = 0;
        bool first = true;
        unsigned long frames = 0;
        while (true) {
            char magic[4];
            if (!read_exact(magic, 4) || std::string(magic, 4) == "ECHE") break;
            if (std::string(magic, 4) == "ECHR") {
                slam.ResetActiveMap();
                std::cerr << "ECHO-LIVE: active map reset requested after frame " << frames << std::endl;
                continue;
            }
            if (std::string(magic, 4) != "ECHL") throw std::runtime_error("bad frame magic");
            if (read_value<uint32_t>() != 1) throw std::runtime_error("unsupported protocol version");
            const int64_t t_ns = read_value<int64_t>();
            const uint32_t width = read_value<uint32_t>(), height = read_value<uint32_t>(), n_imu = read_value<uint32_t>();
            if (width == 0 || height == 0 || width > 8192 || height > 8192 || n_imu > 100000) throw std::runtime_error("bad frame header");
            if (first) { origin = t_ns; }
            std::vector<ORB_SLAM3::IMU::Point> samples;
            samples.reserve(n_imu);
            for (uint32_t k = 0; k < n_imu; k++) {
                const int64_t s_ns = read_value<int64_t>();
                float v[6];
                if (!read_exact(v, sizeof(v))) throw std::runtime_error("input ended inside an IMU sample");
                if (!first) samples.emplace_back(v[3], v[4], v[5], v[0], v[1], v[2], (s_ns - origin) * 1e-9);
            }
            left.resize(size_t(width) * height);
            right.resize(size_t(width) * height);
            if (!read_exact(left.data(), left.size()) || !read_exact(right.data(), right.size())) throw std::runtime_error("input ended inside an image");
            const cv::Mat imLeft(int(height), int(width), CV_8UC1, left.data()), imRight(int(height), int(width), CV_8UC1, right.data());
            const auto begin = std::chrono::steady_clock::now();
            const Sophus::SE3f Tcw = slam.TrackStereo(imLeft, imRight, (t_ns - origin) * 1e-9, samples, std::to_string(frames));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
            const int state = slam.GetTrackingState();
            bool valid = state == 2 && Tcw.matrix().allFinite();
            const auto observation = ORB_SLAM3::EchoObserver::capture(slam, valid);
            valid = valid && observation.has_pose;
            std::cout << "P\t" << t_ns << '\t' << state << '\t' << observation.initialized << '\t' << observation.map << '\t'
                      << observation.big_revision << '\t' << ms << '\t' << valid;
            if (valid) {
                const Sophus::SE3f Twc = observation.relative.inverse() * T_rect_raw;
                const auto t = Twc.translation();
                const auto q = Twc.unit_quaternion();
                std::cout << '\t' << t.x() << '\t' << t.y() << '\t' << t.z() << '\t' << q.x() << '\t' << q.y() << '\t' << q.z() << '\t' << q.w();
            }
            std::cout << '\n' << std::flush;
            first = false;
            frames++;
        }
        std::cerr << "ECHO-LIVE: " << frames << " frames; shutting down" << std::endl;
        slam.Shutdown();
        ORB_SLAM3::EchoObserver::finish(slam);
        std::ofstream keyframes(std::string(argv[4]) + "/keyframes.tsv");
        if (!keyframes) throw std::runtime_error("cannot open keyframes output");
        keyframes << std::setprecision(10);
        ORB_SLAM3::EchoObserver::keyframes(slam, keyframes, origin);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ECHO-LIVE: " << e.what() << '\n';
        return 1;
    }
}
