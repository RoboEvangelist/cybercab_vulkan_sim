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

/// Stack-allocated BEV cell bitmask (up to 4096 cells) tracking 3D voxel
/// support, near-field shadows, and vehicle occlusion cones with zero allocs.
class BevSupportMask {
public:
  static constexpr int kMaxCells = 4096;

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
          v.wy > 2.20f || v.confidence < 0.58f ||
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
        if (std::hypot(s.egoX, s.egoY) > 22.0f) continue;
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

    const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
    for (const auto& tr : tracks) {
      if (!isConfirmedVehicleTrack(tr)) {
        continue;
      }
      const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
      const float trRad = std::max(0.4f, std::max(tr.halfExtents.x, tr.halfExtents.z));
      const Vec2 cam = physicalHousingOriginIso(tIso.y);
      const float camX = cam.x;
      const float camY = cam.y;
      const float vTrX = tIso.x - camX;
      const float vTrY = tIso.y - camY;
      const float rTr = std::hypot(vTrX, vTrY);
      const float invRTr = (rTr > 1e-4f) ? (1.0f / rTr) : 0.0f;
      const float dirX = vTrX * invRTr;
      const float dirY = vTrY * invRTr;

      for (int iy = 0; iy < ny; ++iy) {
        const float yIso = cfg.bevMinY + (static_cast<float>(iy) + 0.5f) * cellDy;
        for (int ix = 0; ix < nx; ++ix) {
          const float xIso = cfg.bevMinX + (static_cast<float>(ix) + 0.5f) * cellDx;
          if (rTr > 1.2f) {
            const float vCellX = xIso - camX;
            const float vCellY = yIso - camY;
            const float rCell = std::hypot(vCellX, vCellY);
            const float along = vCellX * dirX + vCellY * dirY;
            const float perp = std::abs(vCellX * dirY - vCellY * dirX);
            const float tailDist = rCell - rTr;
            const float coneHalf = trRad + 0.65f + 0.10f * std::max(0.0f, tailDist);
            if (rCell > rTr + trRad && tailDist <= 9.5f &&
                along > rTr + trRad && perp <= coneHalf) {
              markCell(ix, iy, nx, ny, 0);
            }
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
  void build(const SimConfig& cfg, int nx, int ny,
             const std::vector<ActiveVoxel>& voxels) {
    cols_.clear();
    const int effNx = resolveDim(nx, 60);
    const int effNy = resolveDim(ny, 40);
    if (effNx * effNy > BevSupportMask::kMaxCells) return;
    const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(effNx);
    const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(effNy);
    if (cellDx <= 1e-4f || cellDy <= 1e-4f) return;

    for (const auto& v : voxels) {
      if (v.sem != SemanticClass::Static && v.sem != SemanticClass::Curb) {
        continue;
      }
      if (!std::isfinite(v.wy) || v.wy > 1.85f ||
          !std::isfinite(v.confidence) || v.confidence < 0.42f ||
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
    if (v.sem != SemanticClass::Static || !std::isfinite(v.wy) || v.wy <= 2.20f) {
      return false;
    }
    const int effNx = resolveDim(nx, 60);
    const int effNy = resolveDim(ny, 40);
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
    return (dim > 0 && dim <= 64) ? dim : fallback;
  }

  BevSupportMask cols_{};
};

} // namespace cybercab
