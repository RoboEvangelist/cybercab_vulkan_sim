#include "perception/v15/RoadGaussianSoA.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include "perception/v15/GaussianWorldModel.hpp"

#include <algorithm>
#include <cmath>

namespace cybercab::v15 {
namespace {

constexpr float kDynScaleGrowthPerSec = 0.15f;
constexpr float kDynamicFlagThresh = 0.5f;
constexpr float kMinRoadGaussianOpacity = 0.05f;
constexpr float kMinRoadGaussianScaleYM = 0.10f;
constexpr float kMaxRoadGaussianCenterYM = 2.40f;
constexpr float kMinStaticSoaAxisM = 0.62f;
constexpr float kMinGaussianAxisM = 0.15f;
constexpr float kMahalanobisSqCutoff = 18.0f;
constexpr float kMahalanobisSqIsoGuard = 18.01f;
constexpr float kGaussianExpHalf = -0.5f;
constexpr float kMaxGaussianOccProb = 0.999f;

bool isFiniteGaussianFields(const V15Gaussian3D& g) {
  return std::isfinite(g.meanOpacity.x) && std::isfinite(g.meanOpacity.y) &&
         std::isfinite(g.meanOpacity.z) && std::isfinite(g.meanOpacity.w) &&
         std::isfinite(g.scaleSem.x) && std::isfinite(g.scaleSem.y) &&
         std::isfinite(g.scaleSem.z) && std::isfinite(g.velYaw.x) &&
         std::isfinite(g.velYaw.y) && std::isfinite(g.velYaw.z);
}

bool isRoadBlockingSemantic(float semF) {
  return semF >= 0.5f && semF < 2.5f;
}

bool isDynamicRoadPrimitive(const V15Gaussian3D& g) {
  return isRoadBlockingSemantic(g.scaleSem.w) &&
         g.meanOpacity.w >= kMinRoadGaussianOpacity &&
         g.scaleSem.y > kMinRoadGaussianScaleYM &&
         g.meanOpacity.y <= kMaxRoadGaussianCenterYM &&
         isFiniteGaussianFields(g);
}

} // namespace

void RoadGaussianSoA::clear() {
  count_ = 0u;
  overflow_ = false;
  fallbackSrc_ = nullptr;
}

void RoadGaussianSoA::packRoadBlocking(
    const std::vector<V15Gaussian3D>& gaussians) {
  packFiltered(gaussians, [&](const V15Gaussian3D& g, bool& outIsDyn,
                              bool& outStaticPad) {
    if (!isDynamicRoadPrimitive(g)) return false;
    outIsDyn = (g.velYaw.w > kDynamicFlagThresh);
    outStaticPad = false;
    return true;
  });
}

void RoadGaussianSoA::packRoadBlockingWithOnRoadStatic(
    const WorldEngine& world, const std::vector<V15Gaussian3D>& gaussians) {
  packFiltered(gaussians, [&](const V15Gaussian3D& g, bool& outIsDyn,
                              bool& outStaticPad) {
    if (isDynamicRoadPrimitive(g)) {
      outIsDyn = (g.velYaw.w > kDynamicFlagThresh);
      outStaticPad = false;
      return true;
    }
    if (spatial::isOnRoadBlockingStaticGaussian(world, g)) {
      outIsDyn = false;
      outStaticPad = true;
      return true;
    }
    return false;
  });
}

template <typename FilterFn>
void RoadGaussianSoA::packFiltered(const std::vector<V15Gaussian3D>& gaussians,
                                   FilterFn&& filter) {
  count_ = 0u;
  overflow_ = false;
  fallbackSrc_ = &gaussians;

  for (const auto& g : gaussians) {
    bool isDyn = false;
    bool staticPad = false;
    if (!filter(g, isDyn, staticPad)) continue;
    if (count_ >= kMaxGaussians) {
      overflow_ = true;
      return;
    }

    const size_t idx = count_++;
    mx_[idx] = g.meanOpacity.x;
    my_[idx] = g.meanOpacity.y;
    mz_[idx] = g.meanOpacity.z;
    alpha_[idx] = g.meanOpacity.w;
    sx_[idx] = staticPad ? std::max(kMinStaticSoaAxisM, g.scaleSem.x) : g.scaleSem.x;
    const float sy = std::max(kMinGaussianAxisM, g.scaleSem.y);
    invSySq_[idx] = 1.0f / (sy * sy);
    sz_[idx] = staticPad ? std::max(kMinStaticSoaAxisM, g.scaleSem.z) : g.scaleSem.z;
    dynFlag_[idx] = isDyn ? 1.0f : 0.0f;
    vx_[idx] = isDyn ? g.velYaw.x : 0.0f;
    vz_[idx] = isDyn ? g.velYaw.y : 0.0f;
    sinYaw_[idx] = std::sin(g.velYaw.z);
    cosYaw_[idx] = std::cos(g.velYaw.z);
  }
}

float RoadGaussianSoA::queryOccupancyProb(const Vec3& worldPt,
                                          float horizonSec) const {
  if (overflow_ && fallbackSrc_) {
    return GaussianWorldModel::queryOccupancyProb(
      *fallbackSrc_, worldPt, horizonSec, true);
  }
  if (count_ == 0u) return 0.0f;

  const float t = std::max(0.0f, horizonSec);
  const float growT = kDynScaleGrowthPerSec * t;
  double emptyProb = 1.0;

  for (size_t i = 0; i < count_; ++i) {
    const float dy = worldPt.y - my_[i];
    const float mY = (dy * dy) * invSySq_[i];
    if (mY > kMahalanobisSqIsoGuard) continue;

    const float dx = worldPt.x - (mx_[i] + vx_[i] * t);
    const float dz = worldPt.z - (mz_[i] + vz_[i] * t);
    const float dynGrow = 1.0f + growT * dynFlag_[i];
    const float sx = std::max(kMinGaussianAxisM, sx_[i] * dynGrow);
    const float sz = std::max(kMinGaussianAxisM, sz_[i] * dynGrow);
    const float maxS = std::max(sx, sz);
    if ((dx * dx + dz * dz) > kMahalanobisSqIsoGuard * (maxS * maxS)) {
      continue;
    }

    const float syaw = sinYaw_[i];
    const float cyaw = cosYaw_[i];
    const float lx = dx * cyaw - dz * syaw;
    const float lz = dx * syaw + dz * cyaw;
    const float mSq =
      (lx * lx) / (sx * sx) + mY + (lz * lz) / (sz * sz);
    if (mSq > kMahalanobisSqCutoff) continue;

    const double occ = clampf(
      alpha_[i] * std::exp(kGaussianExpHalf * mSq), 0.0f,
      kMaxGaussianOccProb);
    emptyProb *= (1.0 - occ);
  }
  return clampf(static_cast<float>(1.0 - emptyProb), 0.0f, 1.0f);
}

} // namespace cybercab::v15
