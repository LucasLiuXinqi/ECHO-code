// SPDX-License-Identifier: GPL-3.0-or-later
// ECHO's window into a running ORB-SLAM3 System (System.h declares `friend class EchoObserver`, added by
// patch_upstream.py): per-frame map snapshots, worker shutdown, final trajectory associations and the keyframe
// export. Shared by the offline replay runner (runner.cc) and the live runner (live_runner.cc).
#pragma once
#include <System.h>
#include <Tracking.h>
#include <Map.h>
#include <KeyFrame.h>
#include <LoopClosing.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <ostream>
#include <thread>
#include <vector>

namespace ORB_SLAM3 {
class EchoObserver {
public:
    struct Snapshot {
        unsigned long map;
        int revision;          // Map::GetMapChangeIndex: also bumped by the local BA after every keyframe
        int big_revision;      // map_big_revision: map-wide corrections only
        bool initialized;
        KeyFrame* reference;
        Sophus::SE3f relative;
        bool has_pose;
    };
    // Corrections that move the whole map, which a live consumer re-anchors on: loop closure and global BA
    // (Map::GetLastBigChangeIdx) and the inertial initialisation steps (init, VIBA 1, VIBA 2), which re-rotate the map
    // to gravity and re-estimate it. Monotonic within a map; a merge or reset changes the map id instead.
    static int map_big_revision(Map* map) {
        return map->GetLastBigChangeIdx() + map->isImuInitialized() + map->GetIniertialBA1() + map->GetIniertialBA2();
    }
    static Snapshot capture(System& s, bool valid) {
        Map* map = s.mpAtlas->GetCurrentMap();
        std::unique_lock<std::mutex> lock(map->mMutexMapUpdate);
        bool has_pose=valid && s.mpTracker->mCurrentFrame.HasPose();
        Sophus::SE3f Tcw;
        if(has_pose) Tcw=s.mpTracker->mCurrentFrame.GetPose();
        // Causal validity depends on the actual frame pose, not whether its
        // reference keyframe has subsequently been culled. Final associations
        // are recovered separately from the engine's updated trajectory lists.
        return {map->GetId(), map->GetMapChangeIndex(), map_big_revision(map), map->isImuInitialized(), nullptr, Tcw, has_pose};
    }
    static void finish(System& s) {
        // Upstream Shutdown requests completion without joining these workers.
        if(s.mptLocalMapping->joinable()) s.mptLocalMapping->join();
        if(s.mptLoopClosing->joinable()) s.mptLoopClosing->join();
        while(s.mpLoopCloser->isRunningGBA())
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    static void keyframes(System& s, std::ostream& out, int64_t origin) {
        // Every live keyframe of every map after shutdown: its IMU bias and velocity (the warm-start calibration
        // reads the biases of a map that completed VIBA 2) and its camera centre.
        out << "map_id\tkf_id\ttimestamp_ns\tmap_imu_initialized\tmap_viba1\tmap_viba2\tkf_imu"
               "\tbgx\tbgy\tbgz\tbax\tbay\tbaz\tvx\tvy\tvz\ttx_m\tty_m\ttz_m\n";
        for(Map* map : s.mpAtlas->GetAllMaps()) {
            std::vector<KeyFrame*> kfs = map->GetAllKeyFrames();
            std::sort(kfs.begin(), kfs.end(), [](KeyFrame* a, KeyFrame* b) { return a->mnId < b->mnId; });
            for(KeyFrame* kf : kfs) {
                if(!kf || kf->isBad()) continue;
                Eigen::Vector3f bg = kf->GetGyroBias(), ba = kf->GetAccBias(), v = kf->GetVelocity(), c = kf->GetCameraCenter();
                out << map->GetId() << '\t' << kf->mnId << '\t' << origin + (int64_t)llround(kf->mTimeStamp * 1e9) << '\t'
                    << map->isImuInitialized() << '\t' << map->GetIniertialBA1() << '\t' << map->GetIniertialBA2() << '\t' << kf->bImu;
                for(const Eigen::Vector3f* x : {&bg, &ba, &v, &c}) out << '\t' << (*x)(0) << '\t' << (*x)(1) << '\t' << (*x)(2);
                out << '\n';
            }
        }
    }
    static std::map<double,Snapshot> final_associations(System& s) {
        // Use the engine's final relative poses: inertial initialization can
        // rescale these after capture. Preserve its exact replay-time association
        // instead of parsing rounded trajectory exports or freezing old offsets.
        std::map<double,Snapshot> result;
        auto pose=s.mpTracker->mlRelativeFramePoses.begin();
        auto ref=s.mpTracker->mlpReferences.begin();
        auto time=s.mpTracker->mlFrameTimes.begin();
        auto lost=s.mpTracker->mlbLost.begin();
        while(pose!=s.mpTracker->mlRelativeFramePoses.end() && ref!=s.mpTracker->mlpReferences.end()
              && time!=s.mpTracker->mlFrameTimes.end() && lost!=s.mpTracker->mlbLost.end()) {
            if(!*lost && *ref) result.emplace(*time,Snapshot{(*ref)->GetMap()->GetId(),-1,-1,false,*ref,*pose,true});
            ++pose; ++ref; ++time; ++lost;
        }
        return result;
    }
};
}
