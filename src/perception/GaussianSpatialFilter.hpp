#pragma once
// Shared zero-allocation spatial filters preventing empty-space 3D Gaussian
// hallucination from foreground radial ray-bleed, detached high static ghosts,
// uncorroborated static memory, and low-confidence off-road voxel decay tails.

#include "config/SimConfig.hpp"
#include "perception/BEVFormer.hpp"
#include "perception/PerceptionTypes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cybercab {

/// Tracks minimum range to confident SignalSign voxels per 10-degree azimuth
/// bin around the forward camera housing so radial ray-bleed streaks behind
/// real poles/gantries are suppressed before seeding 3D Gaussians.
class ForegroundSignConeFilter {
public:
  static constexpr int kNumAzBins = 36;
  static constexpr float kCamOrigX = 1.20f;
  static constexpr float kMinSignConf = 0.34f;
  static constexpr float kMinBleedDeltaM = 1.85f;
  static constexpr float kLargeRangeM = 1e6f;

  void reset() { minRangeM_.fill(kLargeRangeM); }

  void build(const std::vector<ActiveVoxel>& voxels) {
    reset();
    for (const auto& v : voxels) {
      if (v.sem != SemanticClass::SignalSign ||
          !std::isfinite(v.confidence) || v.confidence < kMinSignConf ||
          !std::isfinite(v.egoX) || !std::isfinite(v.egoY)) {
        continue;
      }
      const float r = std::hypot(v.egoX - kCamOrigX, v.egoY);
      const int b = azimuthBin(v.egoX, v.egoY);
      minRangeM_[static_cast<size_t>(b)] =
        std::min(minRangeM_[static_cast<size_t>(b)], r);
    }
  }

  bool isRadialSignBleed(const ActiveVoxel& v) const {
    if (v.sem != SemanticClass::SignalSign) return false;
    if (!std::isfinite(v.egoX) || !std::isfinite(v.egoY)) return true;
    const float r = std::hypot(v.egoX - kCamOrigX, v.egoY);
    const int b = azimuthBin(v.egoX, v.egoY);
    float bestFront = kLargeRangeM;
    for (int d = -2; d <= 2; ++d) {
      const int idx = ((b + d) % kNumAzBins + kNumAzBins) % kNumAzBins;
      bestFront = std::min(bestFront, minRangeM_[static_cast<size_t>(idx)]);
    }
    return r > bestFront + kMinBleedDeltaM;
  }

private:
  int azimuthBin(float egoX, float egoY) const {
    const float ang = std::atan2(egoY, egoX - kCamOrigX);
    if (!std::isfinite(ang)) return 0;
    const float norm = (ang + kPi) / (2.0f * kPi);
    const int bin = static_cast<int>(std::floor(norm * kNumAzBins));
    return ((bin % kNumAzBins) + kNumAzBins) % kNumAzBins;
  }

  std::array<float, kNumAzBins> minRangeM_{};
};

/// Returns physical camera housing (X, Y) in ISO ego meters for lateral yIso.
inline Vec2 physicalHousingOriginIso(float yIso) {
  if (std::abs(yIso) > 2.2f) {
    return {0.55f, (yIso >= 0.0f) ? 0.80f : -0.80f};
  }
  return {1.20f, 0.0f};
}

/// Returns true if an active voxel has enough semantic confidence to seed a
/// Gaussian, keeping grounded near-road corridor sensitivity intact while
/// pruning high or off-road low-confidence decay tails.
inline bool shouldSeedVoxelForGaussian(const ActiveVoxel& v, float baseMinConf) {
  if (v.sem == SemanticClass::Empty || v.sem == SemanticClass::OccShadow) {
    return false;
  }
  if (!std::isfinite(v.confidence) || !std::isfinite(v.egoX) ||
      !std::isfinite(v.egoY) || !std::isfinite(v.wy) ||
      v.confidence < baseMinConf) {
    return false;
  }
  if (v.sem == SemanticClass::Vehicle && std::abs(v.egoY) >= 5.5f) {
    return false;
  }
  if (v.sem != SemanticClass::SignalSign && v.sem != SemanticClass::Overhang &&
      v.wy <= 2.20f && v.egoX > -1.5f && std::abs(v.egoY) < 4.6f) {
    return true;
  }
  if (v.sem == SemanticClass::Static) {
    return v.confidence >= std::max(baseMinConf, 0.55f);
  }
  if (v.sem == SemanticClass::Vehicle || v.sem == SemanticClass::Pedestrian) {
    return v.confidence >= std::max(baseMinConf, 0.56f);
  }
  return v.confidence >= std::max(baseMinConf, 0.38f);
}

/// Returns true when an unconfirmed/lost Vehicle track is far off-road
/// (|egoY| >= 7.5 m), avoiding false building-window glare actors.
inline bool isUnconfirmedOffRoadVehicleTrack(const Mat4& isoFromWorld,
                                             const Track3D& tr) {
  if (tr.semantic != SemanticClass::Vehicle ||
      tr.state == TrackState::Tracked) {
    return false;
  }
  const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
  return std::abs(tIso.y) >= 7.5f;
}

/// Returns true if tr is a confirmed Vehicle track with finite XZ coordinates.
inline bool isConfirmedVehicleTrack(const Track3D& tr) {
  return tr.state == TrackState::Tracked &&
         tr.semantic == SemanticClass::Vehicle &&
         std::isfinite(tr.worldPos.x) && std::isfinite(tr.worldPos.z);
}

/// Stack-allocated ray filter suppressing radial Vehicle voxel streaks along
/// camera viewing rays already represented by confirmed Tracked Vehicle actors.
class TrackedVehicleRayFilter {
public:
  static constexpr size_t kMaxVehRays = 32u;

  void build(const EgoState& ego, const std::vector<Track3D>& tracks) {
    count_ = 0u;
    bool hasActiveVeh = false;
    for (const auto& tr : tracks) {
      if (isConfirmedVehicleTrack(tr)) {
        hasActiveVeh = true;
        break;
      }
    }
    if (!hasActiveVeh) return;

    const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
    for (const auto& tr : tracks) {
      if (count_ >= kMaxVehRays) break;
      if (!isConfirmedVehicleTrack(tr)) {
        continue;
      }
      const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
      const Vec2 cam = physicalHousingOriginIso(tIso.y);
      const float vx = tIso.x - cam.x;
      const float vy = tIso.y - cam.y;
      const float rTr = std::hypot(vx, vy);
      if (!std::isfinite(rTr) || rTr <= 1e-3f) continue;

      RayEntry& e = rays_[count_++];
      e.camX = cam.x;
      e.camY = cam.y;
      e.dirX = vx / rTr;
      e.dirY = vy / rTr;
      e.rTr = rTr;
      e.crossRad =
        std::clamp(std::min(tr.halfExtents.x, tr.halfExtents.z), 0.5f, 1.4f);
    }
  }

  bool isVehicleRaySmear(const ActiveVoxel& v) const {
    if (v.sem != SemanticClass::Vehicle || count_ == 0u) return false;
    if (!std::isfinite(v.egoX) || !std::isfinite(v.egoY)) return true;
    for (size_t i = 0u; i < count_; ++i) {
      const RayEntry& r = rays_[i];
      const float dx = v.egoX - r.camX;
      const float dy = v.egoY - r.camY;
      const float along = dx * r.dirX + dy * r.dirY;
      if (along <= 1.5f || along < 0.45f * r.rTr) continue;
      const float perp = std::abs(dx * r.dirY - dy * r.dirX);
      const float tol = r.crossRad + 0.95f + 0.06f * std::abs(along - r.rTr);
      if (perp <= tol) return true;
    }
    return false;
  }

private:
  struct RayEntry {
    float camX = 0.0f;
    float camY = 0.0f;
    float dirX = 1.0f;
    float dirY = 0.0f;
    float rTr = 0.0f;
    float crossRad = 0.5f;
  };

  std::array<RayEntry, kMaxVehRays> rays_{};
  size_t count_ = 0u;
};

} // namespace cybercab
