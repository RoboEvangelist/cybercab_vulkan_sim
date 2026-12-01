#pragma once
// Shared zero-allocation safety, soil-redundancy, and road-Frenet helpers
// reused across v14 TrajectoryPlanner, v15 AutoregSafety, AutoregressivePolicy,
// and Stage-2 LeWM scene encoding.

#include "perception/PerceptionTypes.hpp"
#include "world/WorldEngine.hpp"
#include <array>
#include <cmath>

namespace cybercab::safety {

inline constexpr float kSoilBlindProbThresh = 0.60f;
inline constexpr float kSoilBlindWeightMax = 0.40f;
inline constexpr int kNumForwardCameras = 3;

/// Returns true if a single camera is effectively blinded by lens soiling.
inline bool isCameraBlinded(const SoilCameraSummary& cam,
                            float probThresh = kSoilBlindProbThresh,
                            float weightMax = kSoilBlindWeightMax) {
  return cam.meanSoilProb > probThresh && cam.tokenWeight < weightMax;
}

/// Counts blinded forward cameras across [Front Main, Front Narrow, Front Wide].
inline int countSoiledForwardCameras(
    const std::array<SoilCameraSummary, 8>& cams,
    float probThresh = kSoilBlindProbThresh,
    float weightMax = kSoilBlindWeightMax) {
  int blinded = 0;
  for (int c = 0; c < kNumForwardCameras; ++c) {
    if (isCameraBlinded(cams[static_cast<size_t>(c)], probThresh, weightMax)) {
      ++blinded;
    }
  }
  return blinded;
}

/// FMEA redundancy gate: all 3 forward cameras simultaneously blinded -> MRM.
inline bool isForwardSoilRedundancyLost(
    const std::array<SoilCameraSummary, 8>& cams) {
  return countSoiledForwardCameras(cams) >= kNumForwardCameras;
}

/// Signed longitudinal velocity component along unit tangent (dirX, dirZ).
inline float signedLongitudinalSpeed(const Vec3& vel, float dirX, float dirZ) {
  return vel.x * dirX + vel.z * dirZ;
}

/// Projects world XY/XZ position onto the loop road centerline and returns
/// signed lateral offset (+left, -right) in meters. Zero heap allocations.
inline float roadLateralOffsetM(const WorldEngine& world, const Vec3& pos,
                                float* outU = nullptr, Vec3* outTan = nullptr) {
  const float u = world.findClosestLoopU(pos);
  const auto& cl = world.centerline();
  const Vec3 tan = cl.getTangentAt(u);
  const Vec3 left{tan.z, 0.0f, -tan.x};
  if (outU) {
    *outU = u;
  }
  if (outTan) {
    *outTan = tan;
  }
  return (Vec3{pos.x, 0.0f, pos.z} - cl.getPointAt(u)).dot(left);
}

/// Assigns a short/long literal string into a reusable std::string without
/// triggering dynamic SSO-overflow allocations on the hot path.
inline void assignBehaviorString(std::string& dst, const char* tag) {
  if (dst.capacity() < 32u) {
    dst.reserve(32u);
  }
  dst.assign(tag ? tag : "CRUISING");
}

}  // namespace cybercab::safety
