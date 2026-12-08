#pragma once
// Backend-agnostic zero-allocation obstacle iteration, blind-spot, and GT eval
// helpers shared across v14/v15 planners, world models, and encoders.

#include "perception/spatial/SpatialStaticGuard.hpp"
#include <algorithm>
#include <cstddef>
#include <vector>

namespace cybercab::spatial {

struct RoadObstacleSample {
  float wx = 0.0f;
  float wy = 0.0f;
  float wz = 0.0f;
  float vx = 0.0f;
  float vz = 0.0f;
  float radiusPadM = 0.0f;
  float sigma = 0.0f;
  SemanticClass sem = SemanticClass::Empty;
};

template <typename Fn>
inline void forEachRoadObstacle(const WorldEngine& world,
                                const PerceptionFrameOutput& perc,
                                float minConf, float maxHeightM,
                                size_t voxelStride, Fn&& fn) {
  if (!perc.activeVoxels.empty()) {
    const size_t stride = std::max<size_t>(1u, voxelStride);
    for (size_t i = 0u; i < perc.activeVoxels.size(); i += stride) {
      const auto& v = perc.activeVoxels[i];
      if (v.wy > maxHeightM || v.confidence <= minConf ||
          v.sem == SemanticClass::Overhang ||
          v.sem == SemanticClass::SignalSign ||
          v.sem == SemanticClass::Curb ||
          v.sem == SemanticClass::OccShadow ||
          v.sem == SemanticClass::Empty) {
        continue;
      }
      if (v.sem == SemanticClass::Static &&
          !isOnRoadBlockingStaticVoxel(world, v)) {
        continue;
      }
      fn(RoadObstacleSample{
        v.wx, v.wy, v.wz, v.vx, v.vz, 0.0f, v.epistemicSigma, v.sem});
    }
    return;
  }
  for (const auto& g : perc.spatialGaussians()) {
    if (!isValidGaussianPrimitive(g) || g.meanOpacity.y > maxHeightM ||
        g.colorConf.w <= minConf) {
      continue;
    }
    const auto sem =
      static_cast<SemanticClass>(static_cast<int>(std::lround(g.scaleSem.w)));
    if (sem != SemanticClass::Vehicle && sem != SemanticClass::Pedestrian &&
        !(sem == SemanticClass::Static &&
          isOnRoadBlockingStaticGaussian(world, g))) {
      continue;
    }
    const bool isDyn = (g.velYaw.w > 0.5f);
    const float radPad = 0.25f * std::max(g.scaleSem.x, g.scaleSem.z);
    const float sigma = clampf(1.0f - g.colorConf.w, 0.05f, 0.60f);
    fn(RoadObstacleSample{
      g.meanOpacity.x, g.meanOpacity.y, g.meanOpacity.z,
      isDyn ? g.velYaw.x : 0.0f, isDyn ? g.velYaw.y : 0.0f,
      radPad, sigma, sem});
  }
}

inline bool hasBlindSpotVehicleObstacle(
    const PerceptionFrameOutput& perc, const EgoState& ego,
    float egoObbCx, float egoObbCz, float tgtLatRel,
    float minS, float maxS, float maxLat, float maxHeightM, float minConf) {
  const float sE = std::sin(ego.yaw);
  const float cE = std::cos(ego.yaw);
  int hits = 0;
  if (!perc.activeVoxels.empty()) {
    for (const auto& v : perc.activeVoxels) {
      if (v.sem != SemanticClass::Vehicle || v.wy > maxHeightM ||
          v.confidence <= minConf) {
        continue;
      }
      const float sV = sE * (v.wx - egoObbCx) + cE * (v.wz - egoObbCz);
      const float lV = cE * (v.wx - ego.pos.x) - sE * (v.wz - ego.pos.z);
      if (sV > minS && sV < maxS && std::abs(lV - tgtLatRel) < maxLat) ++hits;
    }
    return hits >= 3;
  }
  for (const auto& g : perc.spatialGaussians()) {
    if (!isValidGaussianPrimitive(g) || g.meanOpacity.y > maxHeightM ||
        g.colorConf.w <= minConf) {
      continue;
    }
    const int sem = static_cast<int>(std::lround(g.scaleSem.w));
    if (sem != static_cast<int>(SemanticClass::Vehicle)) continue;
    const float sG =
      sE * (g.meanOpacity.x - egoObbCx) + cE * (g.meanOpacity.z - egoObbCz);
    const float lG =
      cE * (g.meanOpacity.x - ego.pos.x) - sE * (g.meanOpacity.z - ego.pos.z);
    if (sG > minS && sG < maxS && std::abs(lG - tgtLatRel) < maxLat) ++hits;
  }
  return hits >= 1;
}

inline void accumulateGroundTruthSpatialCounts(
    const PerceptionFrameOutput& out, const WorldEngine& world,
    float evalRangeM, int& outTruckVeh, int& outTruckPed, int& outSignPole) {
  const Vec2 signAnchors[] = {
    {6.5f, WorldEngine::kLoopHalfZ - 6.2f},
    {12.5f, -WorldEngine::kLoopHalfZ - 5.6f},
    {-34.0f, WorldEngine::kLoopHalfZ + 5.6f},
    {WorldEngine::kLoopHalfX - 6.0f, 0.0f},
    {WorldEngine::kLoopHalfX + 6.0f, 0.0f},
  };
  const bool useVoxels = !out.activeVoxels.empty();
  const EgoState& ego = world.ego();
  const bool hasTruck = !world.vehicles().empty() &&
    std::hypot(world.vehicles()[0].pos.x - ego.pos.x,
               world.vehicles()[0].pos.z - ego.pos.z) <= evalRangeM;

  auto visit = [&](float wx, float wy, float wz, SemanticClass sem) {
    if (hasTruck) {
      const auto& truck = world.vehicles()[0];
      const float cosY = std::cos(truck.yaw);
      const float sinY = std::sin(truck.yaw);
      const float dx = wx - truck.pos.x;
      const float dz = wz - truck.pos.z;
      const float locX = dx * cosY - dz * sinY;
      const float locZ = dx * sinY + dz * cosY;
      if (std::abs(locX) <= truck.halfExtents.x + 0.6f &&
          std::abs(locZ) <= truck.halfExtents.z + 0.6f &&
          wy <= truck.halfExtents.y * 2.0f + 0.6f) {
        if (sem == SemanticClass::Vehicle) ++outTruckVeh;
        else if (sem == SemanticClass::Pedestrian) ++outTruckPed;
      }
    }
    if (sem == SemanticClass::SignalSign || sem == SemanticClass::Static) {
      for (const auto& sa : signAnchors) {
        if (std::hypot(wx - sa.x, wz - sa.y) <= 2.2f) {
          ++outSignPole;
          break;
        }
      }
    }
  };

  if (useVoxels) {
    for (const auto& v : out.activeVoxels) visit(v.wx, v.wy, v.wz, v.sem);
  } else {
    for (const auto& g : out.spatialGaussians()) {
      if (!isValidGaussianPrimitive(g)) continue;
      visit(g.meanOpacity.x, g.meanOpacity.y, g.meanOpacity.z,
            static_cast<SemanticClass>(static_cast<int>(std::lround(g.scaleSem.w))));
    }
  }
}

}  // namespace cybercab::spatial
