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

// Physical camera housing origins in ISO ego meters.
inline constexpr float kSideHousingSwitchAbsYM = 2.2f;
inline constexpr float kSideHousingOriginXM = 0.55f;
inline constexpr float kSideHousingOriginAbsYM = 0.80f;
inline constexpr float kFrontHousingOriginXM = 1.20f;

// Active-voxel seeding thresholds for 3D Gaussian initialization.
inline constexpr float kMaxVehicleVoxelAbsYM = 5.5f;
inline constexpr float kNearCorridorMaxHeightM = 2.20f;
inline constexpr float kNearCorridorMinEgoXM = -1.5f;
inline constexpr float kNearCorridorMaxAbsYM = 4.6f;
inline constexpr float kMinStaticSeedConf = 0.55f;
inline constexpr float kMinDynamicSeedConf = 0.56f;
inline constexpr float kMinSignalSignSeedConf = 0.48f;
inline constexpr float kMinFallbackSeedConf = 0.38f;

// Off-road, horizon, and Lost-track coasting gates for Gaussian emission.
inline constexpr float kUnconfirmedOffRoadAbsYM = 7.5f;
inline constexpr float kBeyondBevHorizonRangeM = 50.0f;
inline constexpr float kStationaryHorizonMaxSpeedMps = 1.5f;
inline constexpr int kHorizonGhostMaxHits = 10;
inline constexpr int kMinMultiCamCorroboration = 2;
inline constexpr float kBuildingGlareMinAbsYM = 9.0f;
inline constexpr int kTransientGlareMaxHits = 6;
inline constexpr float kTransientGlareMaxSpeedMps = 1.2f;
inline constexpr float kSlowReflectionMaxSpeedMps = 2.2f;
inline constexpr float kSlowReflectionMaxScore = 0.58f;
inline constexpr float kRearReflectionMaxEgoXM = -5.0f;
inline constexpr float kRearReflectionMinAbsYM = 6.8f;
inline constexpr float kRearReflectionMaxScore = 0.60f;
inline constexpr float kRearReflectionMaxSpeedMps = 1.5f;
inline constexpr float kBrakingCorridorMinXM = 0.0f;
inline constexpr float kBrakingCorridorMaxXM = 36.0f;
inline constexpr float kBrakingCorridorMaxAbsYM = 4.2f;
inline constexpr int kBrakingCorridorMinHits = 6;
inline constexpr float kCorridorOrVruMaxLostSec = 0.65f;
inline constexpr float kCorridorOrVruMaxPosSigmaM = 1.50f;
inline constexpr int kOutsideCorridorMultiCamMinHits = 10;
inline constexpr int kOutsideCorridorSingleCamMinHits = 18;
inline constexpr float kConfirmedVehicleMaxLostSec = 0.25f;
inline constexpr float kUnconfirmedVehicleMaxLostSec = 0.06f;
inline constexpr float kOutsideCorridorMaxPosSigmaM = 1.15f;

/// Returns physical camera housing (X, Y) in ISO ego meters for lateral yIso.
inline Vec2 physicalHousingOriginIso(float yIso) {
  if (std::abs(yIso) > kSideHousingSwitchAbsYM) {
    return {kSideHousingOriginXM,
            (yIso >= 0.0f) ? kSideHousingOriginAbsYM : -kSideHousingOriginAbsYM};
  }
  return {kFrontHousingOriginXM, 0.0f};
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
  if (v.sem == SemanticClass::Vehicle && std::abs(v.egoY) >= kMaxVehicleVoxelAbsYM) {
    return false;
  }
  if (v.sem != SemanticClass::SignalSign && v.sem != SemanticClass::Overhang &&
      v.wy <= kNearCorridorMaxHeightM && v.egoX > kNearCorridorMinEgoXM &&
      std::abs(v.egoY) < kNearCorridorMaxAbsYM) {
    return true;
  }
  if (v.sem == SemanticClass::Static) {
    return v.confidence >= std::max(baseMinConf, kMinStaticSeedConf);
  }
  if (v.sem == SemanticClass::Vehicle || v.sem == SemanticClass::Pedestrian) {
    return v.confidence >= std::max(baseMinConf, kMinDynamicSeedConf);
  }
  if (v.sem == SemanticClass::SignalSign) {
    return v.confidence >= std::max(baseMinConf, kMinSignalSignSeedConf);
  }
  return v.confidence >= std::max(baseMinConf, kMinFallbackSeedConf);
}

/// Returns true when an unconfirmed/lost Vehicle track is far off-road,
/// stationary beyond the BEV horizon, or a low-score single-camera
/// off-road building/curb reflection.
inline bool isUnconfirmedOffRoadVehicleTrack(const Mat4& isoFromWorld,
                                             const Track3D& tr) {
  if (tr.semantic != SemanticClass::Vehicle) {
    return false;
  }
  const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
  if (tr.state != TrackState::Tracked) {
    return std::abs(tIso.y) >= kUnconfirmedOffRoadAbsYM;
  }
  if (tr.hits <= 0) {
    return false;
  }
  const float speed = std::hypot(tr.worldVel.x, tr.worldVel.z);
  if (std::hypot(tIso.x, tIso.y) > kBeyondBevHorizonRangeM &&
      speed < kStationaryHorizonMaxSpeedMps &&
      tr.hits < kHorizonGhostMaxHits) {
    return true;
  }
  if (tr.corroboratingCamCount >= kMinMultiCamCorroboration) {
    return false;
  }
  if (std::abs(tIso.y) >= kBuildingGlareMinAbsYM &&
      ((tr.hits < kTransientGlareMaxHits && speed < kTransientGlareMaxSpeedMps) ||
       (speed < kSlowReflectionMaxSpeedMps && tr.score < kSlowReflectionMaxScore))) {
    return true;
  }
  return tIso.x < kRearReflectionMaxEgoXM &&
         std::abs(tIso.y) >= kRearReflectionMinAbsYM &&
         tr.score < kRearReflectionMaxScore &&
         speed < kRearReflectionMaxSpeedMps;
}

/// Returns true when a track should not emit a 3D Gaussian splat (removed,
/// off-road false track, or stale/uncorroborated Lost track coasting).
inline bool shouldSkipTrackForGaussian(const Mat4& isoFromWorld,
                                       const Track3D& tr) {
  if (tr.state == TrackState::Removed ||
      isUnconfirmedOffRoadVehicleTrack(isoFromWorld, tr)) {
    return true;
  }
  if (tr.state == TrackState::Lost) {
    if (tr.semantic == SemanticClass::Vehicle) {
      const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
      const bool inBrakingCorridor =
        (tIso.x > kBrakingCorridorMinXM && tIso.x <= kBrakingCorridorMaxXM &&
         std::abs(tIso.y) < kBrakingCorridorMaxAbsYM);
      if (inBrakingCorridor &&
          (tr.corroboratingCamCount >= kMinMultiCamCorroboration ||
           tr.hits >= kBrakingCorridorMinHits)) {
        return tr.timeSinceUpdateSec > kCorridorOrVruMaxLostSec &&
               tr.posSigmaM > kCorridorOrVruMaxPosSigmaM;
      }
      const bool confirmed =
        (tr.corroboratingCamCount >= kMinMultiCamCorroboration &&
         tr.hits >= kOutsideCorridorMultiCamMinHits) ||
        tr.hits >= kOutsideCorridorSingleCamMinHits;
      const float maxLostSec =
        confirmed ? kConfirmedVehicleMaxLostSec : kUnconfirmedVehicleMaxLostSec;
      if (tr.timeSinceUpdateSec > maxLostSec ||
          tr.posSigmaM > kOutsideCorridorMaxPosSigmaM) {
        return true;
      }
    } else if (tr.timeSinceUpdateSec > kCorridorOrVruMaxLostSec &&
               tr.posSigmaM > kCorridorOrVruMaxPosSigmaM) {
      return true;
    }
  }
  return false;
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
  static constexpr float kMinCrossRadM = 0.5f;
  static constexpr float kMaxCrossRadM = 1.4f;
  static constexpr float kMinAlongDistM = 1.5f;
  static constexpr float kMinAlongTrackFrac = 0.45f;
  static constexpr float kRayTolBasePadM = 0.95f;
  static constexpr float kRayTolRangeSlope = 0.06f;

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
      e.crossRad = std::clamp(
        std::min(tr.halfExtents.x, tr.halfExtents.z), kMinCrossRadM, kMaxCrossRadM);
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
      if (along <= kMinAlongDistM || along < kMinAlongTrackFrac * r.rTr) continue;
      const float perp = std::abs(dx * r.dirY - dy * r.dirX);
      const float tol =
        r.crossRad + kRayTolBasePadM + kRayTolRangeSlope * std::abs(along - r.rTr);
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

/// Stack-allocated BEV cell bitmask (up to 4096 cells) tracking 3D voxel
/// support, near-field shadows, and vehicle occlusion cones with zero allocs.
class BevSupportMask {
public:
  static constexpr int kMaxCells = 4096;
  static constexpr float kMaxSupportVoxelYM = 2.20f;
  static constexpr float kMinSupportVoxelConf = 0.58f;
  static constexpr float kMaxShadowRangeM = 22.0f;
  static constexpr float kMinTrackRadiusM = 0.4f;
  static constexpr float kMinOcclusionTrackRangeM = 1.2f;
  static constexpr float kOccConeBasePadM = 0.65f;
  static constexpr float kOccConeSlope = 0.10f;
  static constexpr float kMaxOccTailDistM = 9.5f;

  void clear() { bits_.fill(0u); }

  bool hasSupport(int ix, int iy, int nx, int ny) const {
    if (!inBounds(ix, iy, nx, ny)) return false;
    const int idx = iy * nx + ix;
    return ((bits_[static_cast<size_t>(idx >> 6)] >> (idx & 63)) & 1ull) != 0ull;
  }

  void markCell(int ix, int iy, int nx, int ny, int halo = 0) {
    if (nx <= 0 || ny <= 0 || nx * ny > kMaxCells) return;
    const int x0 = std::max(0, ix - halo);
    const int x1 = std::min(nx - 1, ix + halo);
    const int y0 = std::max(0, iy - halo);
    const int y1 = std::min(ny - 1, iy + halo);
    for (int y = y0; y <= y1; ++y) {
      for (int x = x0; x <= x1; ++x) {
        const int idx = y * nx + x;
        bits_[static_cast<size_t>(idx >> 6)] |= (1ull << (idx & 63));
      }
    }
  }

  void buildFromVoxelsShadowsAndTracks(
      const SimConfig& cfg, int nx, int ny, const EgoState& ego,
      const std::vector<ActiveVoxel>& voxels,
      const std::vector<ActiveVoxel>* shadowVoxels,
      const std::vector<Track3D>& tracks,
      const ForegroundSignConeFilter& signFilter) {
    clear();
    if (nx <= 0 || ny <= 0 || nx * ny > kMaxCells) return;
    const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(nx);
    const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(ny);
    if (cellDx <= 1e-4f || cellDy <= 1e-4f) return;

    for (const auto& v : voxels) {
      if (v.sem != SemanticClass::Static && v.sem != SemanticClass::SignalSign) {
        continue;
      }
      if (!std::isfinite(v.confidence) || !std::isfinite(v.wy) ||
          v.wy > kMaxSupportVoxelYM || v.confidence < kMinSupportVoxelConf ||
          signFilter.isRadialSignBleed(v) ||
          !std::isfinite(v.egoX) || !std::isfinite(v.egoY)) {
        continue;
      }
      const int ix = static_cast<int>(std::floor((v.egoX - cfg.bevMinX) / cellDx));
      const int iy = static_cast<int>(std::floor((v.egoY - cfg.bevMinY) / cellDy));
      markCell(ix, iy, nx, ny, 0);
    }

    if (shadowVoxels) {
      for (const auto& s : *shadowVoxels) {
        if (!std::isfinite(s.egoX) || !std::isfinite(s.egoY)) continue;
        if (std::hypot(s.egoX, s.egoY) > kMaxShadowRangeM) continue;
        const int ix = static_cast<int>(std::floor((s.egoX - cfg.bevMinX) / cellDx));
        const int iy = static_cast<int>(std::floor((s.egoY - cfg.bevMinY) / cellDy));
        markCell(ix, iy, nx, ny, 0);
      }
    }

    bool hasActiveVeh = false;
    for (const auto& tr : tracks) {
      if (isConfirmedVehicleTrack(tr)) {
        hasActiveVeh = true;
        break;
      }
    }
    if (!hasActiveVeh) return;

    constexpr float kMinTrackInvRangeEps = 1e-4f;
    constexpr float kCellCenterHalf = 0.5f;
    constexpr int kAabbPadCells = 1;
    const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
    for (const auto& tr : tracks) {
      if (!isConfirmedVehicleTrack(tr)) {
        continue;
      }
      const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
      const float trRad = std::max(
        kMinTrackRadiusM, std::max(tr.halfExtents.x, tr.halfExtents.z));
      if (kMaxOccTailDistM <= trRad) {
        continue;
      }
      const Vec2 cam = physicalHousingOriginIso(tIso.y);
      const float camX = cam.x;
      const float camY = cam.y;
      const float vTrX = tIso.x - camX;
      const float vTrY = tIso.y - camY;
      const float rTr = std::sqrt(vTrX * vTrX + vTrY * vTrY);
      if (!std::isfinite(rTr) || rTr <= kMinOcclusionTrackRangeM) {
        continue;
      }
      const float invRTr = (rTr > kMinTrackInvRangeEps) ? (1.0f / rTr) : 0.0f;
      const float dirX = vTrX * invRTr;
      const float dirY = vTrY * invRTr;

      const float minRCone = rTr + trRad;
      const float maxRCone = rTr + kMaxOccTailDistM;
      const float maxConeHalf =
        trRad + kOccConeBasePadM + kOccConeSlope * kMaxOccTailDistM;
      const float latPadX = std::abs(dirY) * maxConeHalf;
      const float latPadY = std::abs(dirX) * maxConeHalf;
      const float minX = camX + std::min(minRCone * dirX, maxRCone * dirX) - latPadX;
      const float maxX = camX + std::max(minRCone * dirX, maxRCone * dirX) + latPadX;
      const float minY = camY + std::min(minRCone * dirY, maxRCone * dirY) - latPadY;
      const float maxY = camY + std::max(minRCone * dirY, maxRCone * dirY) + latPadY;

      const int ixMin = std::max(
        0, static_cast<int>(std::floor((minX - cfg.bevMinX) / cellDx - kCellCenterHalf)) -
             kAabbPadCells);
      const int ixMax = std::min(
        nx - 1,
        static_cast<int>(std::ceil((maxX - cfg.bevMinX) / cellDx - kCellCenterHalf)) +
          kAabbPadCells);
      const int iyMin = std::max(
        0, static_cast<int>(std::floor((minY - cfg.bevMinY) / cellDy - kCellCenterHalf)) -
             kAabbPadCells);
      const int iyMax = std::min(
        ny - 1,
        static_cast<int>(std::ceil((maxY - cfg.bevMinY) / cellDy - kCellCenterHalf)) +
          kAabbPadCells);

      for (int iy = iyMin; iy <= iyMax; ++iy) {
        const float yIso =
          cfg.bevMinY + (static_cast<float>(iy) + kCellCenterHalf) * cellDy;
        const float vCellY = yIso - camY;
        for (int ix = ixMin; ix <= ixMax; ++ix) {
          const float xIso =
            cfg.bevMinX + (static_cast<float>(ix) + kCellCenterHalf) * cellDx;
          const float vCellX = xIso - camX;
          const float along = vCellX * dirX + vCellY * dirY;
          if (along <= minRCone || along > maxRCone) {
            continue;
          }
          const float perp = std::abs(vCellX * dirY - vCellY * dirX);
          if (perp > maxConeHalf) {
            continue;
          }
          const float rCell = std::sqrt(vCellX * vCellX + vCellY * vCellY);
          const float tailDist = rCell - rTr;
          const float coneHalf =
            trRad + kOccConeBasePadM + kOccConeSlope * std::max(0.0f, tailDist);
          if (rCell > minRCone && tailDist <= kMaxOccTailDistM && perp <= coneHalf) {
            markCell(ix, iy, nx, ny, 0);
          }
        }
      }
    }
  }

private:
  bool inBounds(int ix, int iy, int nx, int ny) const {
    return nx > 0 && ny > 0 && nx * ny <= kMaxCells &&
           ix >= 0 && ix < nx && iy >= 0 && iy < ny;
  }

  std::array<uint64_t, 64> bits_{};
};

/// Rejects detached mid-air Static voxels (wy > 2.20 m with zero grounded Static
/// or Curb support below wy <= 1.85 m) while preserving tall building walls and
/// Overhang/SignalSign structures.
class GroundedStaticColumnFilter {
public:
  static constexpr int kDefaultBevNx = 60;
  static constexpr int kDefaultBevNy = 40;
  static constexpr int kMaxBevGridDim = 64;
  static constexpr float kMaxGroundSupportYM = 1.85f;
  static constexpr float kMinGroundSupportConf = 0.42f;
  static constexpr float kDetachedStaticMinYM = 2.20f;

  void build(const SimConfig& cfg, int nx, int ny,
             const std::vector<ActiveVoxel>& voxels) {
    cols_.clear();
    const int effNx = resolveDim(nx, kDefaultBevNx);
    const int effNy = resolveDim(ny, kDefaultBevNy);
    if (effNx * effNy > BevSupportMask::kMaxCells) return;
    const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(effNx);
    const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(effNy);
    if (cellDx <= 1e-4f || cellDy <= 1e-4f) return;

    for (const auto& v : voxels) {
      if (v.sem != SemanticClass::Static && v.sem != SemanticClass::Curb) {
        continue;
      }
      if (!std::isfinite(v.wy) || v.wy > kMaxGroundSupportYM ||
          !std::isfinite(v.confidence) || v.confidence < kMinGroundSupportConf ||
          !std::isfinite(v.egoX) || !std::isfinite(v.egoY)) {
        continue;
      }
      const int ix = static_cast<int>(std::floor((v.egoX - cfg.bevMinX) / cellDx));
      const int iy = static_cast<int>(std::floor((v.egoY - cfg.bevMinY) / cellDy));
      cols_.markCell(ix, iy, effNx, effNy, 1);
    }
  }

  bool isDetachedHighStatic(const SimConfig& cfg, int nx, int ny,
                            const ActiveVoxel& v) const {
    if (v.sem != SemanticClass::Static || !std::isfinite(v.wy) ||
        v.wy <= kDetachedStaticMinYM) {
      return false;
    }
    const int effNx = resolveDim(nx, kDefaultBevNx);
    const int effNy = resolveDim(ny, kDefaultBevNy);
    if (effNx * effNy > BevSupportMask::kMaxCells) return false;
    const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(effNx);
    const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(effNy);
    if (cellDx <= 1e-4f || cellDy <= 1e-4f ||
        !std::isfinite(v.egoX) || !std::isfinite(v.egoY)) {
      return false;
    }
    const int ix = static_cast<int>(std::floor((v.egoX - cfg.bevMinX) / cellDx));
    const int iy = static_cast<int>(std::floor((v.egoY - cfg.bevMinY) / cellDy));
    return !cols_.hasSupport(ix, iy, effNx, effNy);
  }

private:
  static int resolveDim(int dim, int fallback) {
    return (dim > 0 && dim <= kMaxBevGridDim) ? dim : fallback;
  }

  BevSupportMask cols_{};
};

} // namespace cybercab
