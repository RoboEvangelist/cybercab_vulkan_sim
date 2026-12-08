#pragma once
// Backend-agnostic grounded on-road Static-class voxel and Gaussian predicates
// shared across v14/v15 safety shields, world models, and rollout scoring.

#include "perception/PerceptionTypes.hpp"
#include "perception/spatial/SpatialContract.hpp"
#include "world/WorldEngine.hpp"
#include <cmath>

namespace cybercab::spatial {

inline constexpr float kStaticVoxMinYM = 0.35f;
inline constexpr float kStaticVoxMaxYM = 1.85f;
inline constexpr float kStaticVoxMinConf = 0.78f;
inline constexpr float kStaticVoxMinOccSigma = 0.10f;
inline constexpr float kStaticVoxMaxRoadLatM = 3.1f;

inline constexpr float kStaticGaussMinYM = 0.22f;
inline constexpr float kStaticGaussMaxYM = 1.85f;
inline constexpr float kStaticGaussMinOpacity = 0.58f;

inline bool isGroundedStaticVoxel(const ActiveVoxel& v) {
  return v.wy >= kStaticVoxMinYM && v.wy <= kStaticVoxMaxYM &&
         v.confidence > kStaticVoxMinConf &&
         v.epistemicSigma >= kStaticVoxMinOccSigma;
}

inline float roadLateralAtWorldXZ(const WorldEngine& world,
                                  float wx, float wz) {
  const float loopU = world.findClosestLoopU({wx, 0.0f, wz});
  const auto& cl = world.centerline();
  const Vec3 tan = cl.getTangentAt(loopU);
  const Vec3 left{tan.z, 0.0f, -tan.x};
  const Vec3 rel = Vec3{wx, 0.0f, wz} - cl.getPointAt(loopU);
  return rel.dot(left);
}

inline float voxelRoadLateralM(const WorldEngine& world,
                               const ActiveVoxel& v) {
  return roadLateralAtWorldXZ(world, v.wx, v.wz);
}

inline bool isOnRoadBlockingStaticVoxel(const WorldEngine& world,
                                        const ActiveVoxel& v) {
  if (!isGroundedStaticVoxel(v)) return false;
  return std::abs(voxelRoadLateralM(world, v)) <= kStaticVoxMaxRoadLatM;
}

inline bool isGroundedStaticGaussian(const GaussianPrimitive3D& g) {
  if (!isValidGaussianPrimitive(g) || g.velYaw.w >= 0.5f) return false;
  const int sem = static_cast<int>(std::lround(g.scaleSem.w));
  if (sem != static_cast<int>(SemanticClass::Static)) return false;
  const float topY = g.meanOpacity.y + g.scaleSem.y;
  const float botY = g.meanOpacity.y - g.scaleSem.y;
  return g.meanOpacity.y >= kStaticGaussMinYM &&
         g.meanOpacity.y <= kStaticGaussMaxYM &&
         botY <= 0.65f && topY >= 0.45f &&
         g.meanOpacity.w >= kStaticGaussMinOpacity &&
         g.colorConf.w > kStaticVoxMinConf;
}

inline float gaussianRoadLateralM(const WorldEngine& world,
                                  const GaussianPrimitive3D& g) {
  return roadLateralAtWorldXZ(world, g.meanOpacity.x, g.meanOpacity.z);
}

inline bool isOnRoadBlockingStaticGaussian(const WorldEngine& world,
                                           const GaussianPrimitive3D& g) {
  if (!isGroundedStaticGaussian(g)) return false;
  return std::abs(gaussianRoadLateralM(world, g)) <= kStaticVoxMaxRoadLatM;
}

}  // namespace cybercab::spatial
