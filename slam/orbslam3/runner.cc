// SPDX-License-Identifier: GPL-3.0-or-later
// ECHO headless adapter; links the separately installed ORB-SLAM3 library.
#include <System.h>
#include <Tracking.h>
#include <Map.h>
#include <KeyFrame.h>
#include <LoopClosing.h>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>
#include <cmath>
#include <algorithm>
#include <map>

#include "echo_observer.h"

struct Pair { std::string id, left, right; int64_t ns; };
struct Imu { int64_t ns; float gx, gy, gz, ax, ay, az; };

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> result;
    std::stringstream s(line); std::string value;
    while (std::getline(s, value, '\t')) {
        if(!value.empty() && value.back()=='\r') value.pop_back();
        result.push_back(value);
    }
    return result;
}

void pose(std::ostream& out, const Sophus::SE3f& Twc, bool valid) {
    if (!valid) { out << "\t\t\t\t\t\t\t"; return; }
    auto t = Twc.translation(); auto q = Twc.unit_quaternion();
    out << '\t' << t.x() << '\t' << t.y() << '\t' << t.z()
        << '\t' << q.x() << '\t' << q.y() << '\t' << q.z() << '\t' << q.w();
}

int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr << "usage: runner vocabulary settings stereo_imu|stereo pairs.tsv imu.tsv rect_rotation.txt output_dir realtime(0|1)\n";
        return 2;
    }
    try {
        bool inertial = std::string(argv[3]) == "stereo_imu";
        if (!inertial && std::string(argv[3]) != "stereo") throw std::runtime_error("invalid mode");
        std::vector<Pair> pairs; std::vector<Imu> imu;
        std::ifstream pf(argv[4]), inf(argv[5]), rf(argv[6]); std::string line;
        if (!pf || !inf || !rf) throw std::runtime_error("cannot open runner input");
        std::getline(pf, line);
        while (std::getline(pf,line)) { auto v=split(line); pairs.push_back({v.at(0),v.at(2),v.at(3),std::stoll(v.at(1))}); }
        std::getline(inf,line);
        while (std::getline(inf,line)) {
            auto v=split(line); imu.push_back({std::stoll(v.at(0)),std::stof(v.at(1)),std::stof(v.at(2)),std::stof(v.at(3)),std::stof(v.at(4)),std::stof(v.at(5)),std::stof(v.at(6))});
        }
        if (pairs.empty() || (inertial && imu.empty())) throw std::runtime_error("empty input");
        Eigen::Matrix3f rotation;
        for(int i=0;i<3;i++) for(int j=0;j<3;j++) if (!(rf>>rotation(i,j))) throw std::runtime_error("invalid rectification rotation");
        Sophus::SE3f T_rect_raw(rotation,Eigen::Vector3f::Zero());
        ORB_SLAM3::System slam(argv[1],argv[2], inertial ? ORB_SLAM3::System::IMU_STEREO : ORB_SLAM3::System::STEREO, false);
        std::ofstream causal(std::string(argv[7])+"/causal.tsv"), refined(std::string(argv[7])+"/refined.tsv");
        if (!causal || !refined) throw std::runtime_error("cannot open runner output");
        std::string header="pair_id\ttimestamp_ns\tmap_id\trevision\tbackend_state\timu_initialized\tpose_valid\tprocessing_ms\ttx_m\tty_m\ttz_m\tqx\tqy\tqz\tqw\n";
        causal << header << std::setprecision(10); refined << header << std::setprecision(10);
        using Snapshot=ORB_SLAM3::EchoObserver::Snapshot;
        std::vector<Snapshot> observations; std::vector<int> states; std::vector<bool> validity; std::vector<double> durations;
        size_t cursor=0; int64_t origin=pairs.front().ns;
        while(cursor+1<imu.size() && imu[cursor+1].ns<=origin) ++cursor;
        auto started=std::chrono::steady_clock::now();
        for(size_t i=0;i<pairs.size();i++) {
            const auto& p=pairs[i];
            cv::Mat left=cv::imread(p.left,cv::IMREAD_GRAYSCALE), right=cv::imread(p.right,cv::IMREAD_GRAYSCALE);
            if(left.empty() || right.empty()) throw std::runtime_error("failed image: "+p.id);
            std::vector<ORB_SLAM3::IMU::Point> samples;
            // Preserve the previous boundary sample and the first sample at/after
            // the frame: ORB interpolates its preintegration boundaries.
            if(inertial && i>0) {
                size_t end=cursor;
                while(end+1<imu.size() && imu[end].ns<p.ns) ++end;
                for(size_t k=cursor;k<=end;k++) {
                    const auto& x=imu[k];
                    samples.emplace_back(x.ax,x.ay,x.az,x.gx,x.gy,x.gz,(x.ns-origin)*1e-9);
                }
                cursor=end+1;
            }
            auto begin=std::chrono::steady_clock::now();
            auto Tcw=slam.TrackStereo(left,right,(p.ns-origin)*1e-9,samples,p.id);
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            int state=slam.GetTrackingState();
            bool valid=state==2 && Tcw.matrix().allFinite();
            auto observation=ORB_SLAM3::EchoObserver::capture(slam,valid);
            valid=valid && observation.has_pose;
            observations.push_back(observation); states.push_back(state); validity.push_back(valid); durations.push_back(ms);
            causal << p.id << '\t' << p.ns << '\t' << observation.map << '\t' << observation.revision << '\t' << state << '\t' << observation.initialized << '\t' << valid << '\t' << ms;
            pose(causal,observation.relative.inverse()*T_rect_raw,valid); causal << '\n';
            if(i%100==0) causal.flush();
            if(std::string(argv[8])=="1" && i+1<pairs.size())
                std::this_thread::sleep_until(started+std::chrono::nanoseconds(pairs[i+1].ns-origin));
        }
        slam.Shutdown();
        ORB_SLAM3::EchoObserver::finish(slam);
        auto final=ORB_SLAM3::EchoObserver::final_associations(slam);
        for(size_t i=0;i<pairs.size();i++) {
            auto observation=observations[i];
            auto association=final.find((pairs[i].ns-origin)*1e-9);
            bool valid=validity[i] && association!=final.end();
            if(valid) {
                bool initialized=observation.initialized;
                observation=association->second; observation.initialized=initialized;
            }
            auto* ref=valid ? observation.reference : nullptr;
            Sophus::SE3f Tcw;
            if(valid) {
                unsigned depth=0;
                while(ref->isBad() && depth++<10000) {
                    observation.relative=observation.relative*ref->mTcp; ref=ref->GetParent();
                    if(!ref) { valid=false; break; }
                }
                if(depth>=10000) valid=false;
                if(valid) {
                    observation.map=ref->GetMap()->GetId();
                    Tcw=observation.relative*ref->GetPose();
                    valid=Tcw.matrix().allFinite();
                }
            }
            refined << pairs[i].id << '\t' << pairs[i].ns << '\t' << observation.map << "\t-1\t" << states[i] << '\t' << observation.initialized << '\t' << valid << '\t' << durations[i];
            pose(refined,Tcw.inverse()*T_rect_raw,valid); refined << '\n';
        }
        std::ofstream keyframes(std::string(argv[7])+"/keyframes.tsv");
        if (!keyframes) throw std::runtime_error("cannot open keyframes output");
        keyframes << std::setprecision(10);
        ORB_SLAM3::EchoObserver::keyframes(slam,keyframes,origin);
        return 0;
    } catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
