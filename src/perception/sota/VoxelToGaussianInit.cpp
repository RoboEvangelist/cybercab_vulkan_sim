#include "perception/sota/VoxelToGaussianInit.hpp"

#include "perception/BEVFormer.hpp"
#include "perception/GaussianSpatialFilter.hpp"
#include "perception/HeadingMath.hpp"

#include <algorithm>
#include <cmath>

namespace cybercab::sota {
namespace {

constexpr float kTrackSeedScaleFloorXZ = 0.35f;
constexpr float kTrackSeedScaleFloorY = 0.50f;
constexpr float kTrackSeedCenterYFloor = 0.55f;
constexpr float kTrackOpacityBase = 0.42f;
constexpr float kTrackOpacityGain = 0.54f;
constexpr float kTrackDuplicateRadScale = 0.85f;
constexpr float kDominantLogitScale = 4.0f;
constexpr float kBackgroundLogit = -1.5f;
constexpr float kStaticCellMinConf = 0.50f;
constexpr float kStaticCellHalfExtentXZ = 0.52f;
constexpr float kStaticCellMinHeightM = 0.70f;
constexpr float kStaticCellOpacityBase = 0.45f;
constexpr float kStaticCellOpacityGain = 0.50f;
constexpr float kTemporalMatchMaxDistM = 1.60f;
constexpr float kVoxelStepExpandFrac = 0.50f;
constexpr float kVoxelClusterExpandFrac = 0.35f;
constexpr float kMaxVoxelClusterScaleXZ = 0.90f;
constexpr float kMaxClusterExtentM = 4.20f;
constexpr float kVehicleTrackDupScale = 1.85f;
constexpr float kNonVehicleTrackDupScale = 1.55f;
constexpr size_t kMinDenseSceneVoxelCount = 24u;
constexpr float kVehicleClusterTrackMatchRadiusM = 6.5f;
constexpr float kVehicleClusterMaxOffRoadAbsYM = 4.4f;
constexpr float kVehicleClusterMinRearEgoXM = -8.0f;
constexpr float kIsolatedStaticMinHeightM = 2.0f;
constexpr float kIsolatedStaticMinEgoXM = -1.5f;
constexpr float kIsolatedStaticOffRoadAbsYM = 4.6f;
constexpr int kMinOffRoadStaticClusterSize = 2;
constexpr float kElevatedStaticNearTrackMinYM = 1.35f;
constexpr float kStaticNearActiveTrackRadiusM = 4.2f;
constexpr float kClusterDuplicateMergeFrac = 0.75f;

bool areVoxelClassesMergeable(SemanticClass a, SemanticClass b) {
    if (a == b) return true;
    const bool aStaticLike = (a == SemanticClass::Static || a == SemanticClass::Curb);
    const bool bStaticLike = (b == SemanticClass::Static || b == SemanticClass::Curb);
    return aStaticLike && bStaticLike;
}

bool nearExistingGaussian(const SpatialHashIndex3D& gaussianHash,
                          const std::vector<Gaussian3DPrimitive>& existing,
                          const Vec3& pos,
                          float radiusM,
                          SemanticClass sem) {
  const float rSq = radiusM * radiusM;
  bool found = false;
  const float searchRad = std::max(radiusM, kMaxClusterExtentM);
  gaussianHash.forEachNeighbor(pos.x, pos.z, searchRad, [&](int idx) {
    const auto& g = existing[static_cast<size_t>(idx)];
    const SemanticClass gSem = g.argmaxSemantic();
    if (gSem != sem && !areVoxelClassesMergeable(gSem, sem)) return true;
    const float dx = g.mean.x - pos.x;
    const float dy = g.mean.y - pos.y;
    const float dz = g.mean.z - pos.z;
    const float dupScale = g.fromTrack
      ? ((gSem == SemanticClass::Vehicle) ? kVehicleTrackDupScale : kNonVehicleTrackDupScale)
      : kTrackDuplicateRadScale;
    const float scaleR = std::max(radiusM, dupScale * std::max(g.scale.x, g.scale.z));
    if ((dx * dx + dy * dy + dz * dz) <= std::max(rSq, scaleR * scaleR)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

bool isNearActiveVehicleTrackXZ(const std::vector<Track3D>& tracks,
                                float wx,
                                float wz,
                                float radiusM) {
  for (const auto& tr : tracks) {
    if (!isConfirmedVehicleTrack(tr)) {
      continue;
    }
    if (std::hypot(wx - tr.worldPos.x, wz - tr.worldPos.z) <= radiusM) {
      return true;
    }
  }
  return false;
}

bool isNearAnyVehicleTrackXZ(const Mat4& isoFromWorld,
                             const std::vector<Track3D>& tracks,
                             float wx,
                             float wz,
                             float radiusM) {
  for (const auto& tr : tracks) {
    if (tr.semantic != SemanticClass::Vehicle ||
        shouldSkipTrackForGaussian(isoFromWorld, tr) ||
        !std::isfinite(tr.worldPos.x) ||
        !std::isfinite(tr.worldPos.z)) {
      continue;
    }
    if (std::hypot(wx - tr.worldPos.x, wz - tr.worldPos.z) <= radiusM) {
      return true;
    }
  }
  return false;
}

} // namespace

void VoxelToGaussianInit::reserve(uint32_t maxGaussians) {
    const size_t cap = static_cast<size_t>(std::max(maxGaussians, 256u));
    visitedScratch_.reserve(cap * 16u);
    voxelHash_.reserve(cap * 32u);
    gaussianHash_.reserve(cap);
    prevHash_.reserve(cap);
}

void VoxelToGaussianInit::seedSemanticLogits(Gaussian3DPrimitive& g,
                                             SemanticClass sem,
                                             float conf) {
    const uint32_t target = std::min(static_cast<uint32_t>(sem), kNumGaussianSemClasses - 1u);
    const float peak = clampf(kDominantLogitScale * (0.45f + 0.55f * conf), 0.5f, kSemLogitMax);
    for (uint32_t c = 0u; c < kNumGaussianSemClasses; ++c) {
        g.semLogits[c] = (c == target) ? peak : kBackgroundLogit;
    }
}

Gaussian3DPrimitive VoxelToGaussianInit::makeSeedFromTrack(const Track3D& tr, uint32_t /*maxClasses*/) {
    Gaussian3DPrimitive g{};
    const float hy = std::max(kTrackSeedScaleFloorY, tr.halfExtents.y);
    float hx = std::max(kTrackSeedScaleFloorXZ, tr.halfExtents.x);
    float hz = std::max(kTrackSeedScaleFloorXZ, tr.halfExtents.z);
    if (tr.semantic == SemanticClass::Vehicle) {
        const MarginalizedHalfExtents marg = marginalizeHalfExtentsByYawSigma(
            hx, hz, tr.yawSigmaRad, kGaussianYawUncertScale, kGaussianYawUncertMaxSigRad);
        hx = marg.hx;
        hz = marg.hz;
    }
    g.mean = {tr.worldPos.x, std::max(kTrackSeedCenterYFloor, hy), tr.worldPos.z};
    g.scale = {
        clampf(hx, kDefaultMinScaleM, kDefaultMaxScaleM),
        clampf(hy, kDefaultMinScaleM, kDefaultMaxScaleM),
        clampf(hz, kDefaultMinScaleM, kDefaultMaxScaleM)
    };
    g.rot = Quat3D::fromYaw(tr.yaw);
    g.opacity = clampf(kTrackOpacityBase + kTrackOpacityGain * tr.score, kMinGaussianOpacity, kMaxGaussianOpacity);
    g.velWorld = {tr.worldVel.x, 0.0f, tr.worldVel.z};
    g.confidence = clampf(tr.score, 0.0f, 1.0f);
    g.isDynamic = true;
    g.fromTrack = true;
    seedSemanticLogits(g, tr.semantic, g.confidence);
    return g;
}

void VoxelToGaussianInit::applyTemporalPrior(const GaussianFormer3DConfig& gfCfg,
                                             const SpatialHashIndex3D& prevHash,
                                             const std::vector<Gaussian3DPrimitive>& prevGaussians,
                                             Gaussian3DPrimitive& g) {
    if (prevGaussians.empty() || gfCfg.temporalSmoothAlpha <= 0.0f) return;
    const SemanticClass targetSem = g.argmaxSemantic();
    float bestDistSq = kTemporalMatchMaxDistM * kTemporalMatchMaxDistM;
    const Gaussian3DPrimitive* bestPrev = nullptr;
    prevHash.forEachNeighbor(g.mean.x, g.mean.z, kTemporalMatchMaxDistM, [&](int idx) {
        const auto& prev = prevGaussians[static_cast<size_t>(idx)];
        if (prev.argmaxSemantic() != targetSem) return true;
        const float dx = prev.mean.x - g.mean.x;
        const float dy = prev.mean.y - g.mean.y;
        const float dz = prev.mean.z - g.mean.z;
        const float dSq = dx * dx + dy * dy + dz * dz;
        if (dSq < bestDistSq) {
            bestDistSq = dSq;
            bestPrev = &prev;
        }
        return true;
    });
    if (!bestPrev) return;
    const float wPrev = clampf(gfCfg.temporalSmoothAlpha * bestPrev->confidence, 0.0f, 0.65f);
    const float wCurr = 1.0f - wPrev;
    g.scale = g.scale * wCurr + bestPrev->scale * wPrev;
    g.opacity = clampf(wCurr * g.opacity + wPrev * bestPrev->opacity, kMinGaussianOpacity, kMaxGaussianOpacity);
    for (uint32_t c = 0u; c < kNumGaussianSemClasses; ++c) {
        g.semLogits[c] = clampf(wCurr * g.semLogits[c] + wPrev * bestPrev->semLogits[c],
                                kSemLogitMin, kSemLogitMax);
    }
}

uint32_t VoxelToGaussianInit::initialize(const SimConfig& cfg,
                                         const GaussianFormer3DConfig& gfCfg,
                                         const EgoState& ego,
                                         const std::vector<ActiveVoxel>& voxels,
                                         const std::vector<Track3D>& tracks,
                                         const std::vector<v15::StaticCellGpu>* staticCells,
                                         int staticNx,
                                         int staticNy,
                                         const std::vector<Gaussian3DPrimitive>* prevGaussians,
                                         std::vector<Gaussian3DPrimitive>& outGaussians) {
    outGaussians.clear();
    const uint32_t cap = std::max(1u, gfCfg.maxGaussians);
    gaussianHash_.reset(cap, std::max(1.5f, gfCfg.mergeRadiusM * 2.0f));
    const bool hasPrev = (prevGaussians && !prevGaussians->empty() && gfCfg.temporalSmoothAlpha > 0.0f);
    if (hasPrev) {
        prevHash_.reset(prevGaussians->size(), kTemporalMatchMaxDistM);
        for (size_t i = 0u; i < prevGaussians->size(); ++i) {
            prevHash_.insert(static_cast<int>(i), (*prevGaussians)[i].mean.x, (*prevGaussians)[i].mean.z);
        }
    }

    auto pushGaussian = [&](const Gaussian3DPrimitive& g) {
        const int idx = static_cast<int>(outGaussians.size());
        outGaussians.push_back(g);
        gaussianHash_.insert(idx, g.mean.x, g.mean.z);
    };

    // 1. Seed tracked dynamic actors first so salient traffic participants never get dropped.
    const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
    for (const auto& tr : tracks) {
      if (outGaussians.size() >= cap) break;
      if (shouldSkipTrackForGaussian(isoFromWorld, tr)) {
        continue;
      }
      Gaussian3DPrimitive g = makeSeedFromTrack(tr, kNumGaussianSemClasses);
      if (hasPrev) applyTemporalPrior(gfCfg, prevHash_, *prevGaussians, g);
      pushGaussian(g);
    }

    // 2. Cluster non-empty active 3D voxels via O(1) spatial hash lookup.
    ForegroundSignConeFilter signFilter;
    signFilter.build(voxels);
    GroundedStaticColumnFilter groundCols;
    groundCols.build(cfg, cfg.bevNx, cfg.bevNy, voxels);
    TrackedVehicleRayFilter vehRayFilter;
    vehRayFilter.build(ego, tracks);
    auto shouldRejectVoxel = [&](const ActiveVoxel& v) -> bool {
      return signFilter.isRadialSignBleed(v) ||
             groundCols.isDetachedHighStatic(cfg, cfg.bevNx, cfg.bevNy, v) ||
             vehRayFilter.isVehicleRaySmear(v) ||
             !shouldSeedVoxelForGaussian(v, gfCfg.minInitConf);
    };
    if (visitedScratch_.capacity() < voxels.size()) {
      visitedScratch_.reserve(voxels.size());
    }
    visitedScratch_.assign(voxels.size(), 0u);
    voxelHash_.reset(voxels.size(), std::max(0.75f, gfCfg.mergeRadiusM));
    for (size_t i = 0u; i < voxels.size(); ++i) {
      const auto& v = voxels[i];
      if (shouldRejectVoxel(v)) {
        visitedScratch_[i] = 1u;
        continue;
      }
      voxelHash_.insert(static_cast<int>(i), v.wx, v.wz);
    }

    const float mergeRadSq = gfCfg.mergeRadiusM * gfCfg.mergeRadiusM;
    const Quat3D egoYawRot = Quat3D::fromYaw(ego.yaw);

  for (int cPass = 0; cPass < 2 && outGaussians.size() < cap; ++cPass) {
    for (size_t i = 0; i < voxels.size() && outGaussians.size() < cap; ++i) {
      if (visitedScratch_[i] != 0u) continue;
      const auto& seed = voxels[i];
      if (shouldRejectVoxel(seed)) {
        continue;
      }
      const bool highPrioritySeed =
        (seed.sem == SemanticClass::Pedestrian) ||
        (seed.egoX > -2.0f && std::abs(seed.egoY) < 4.5f);
      if ((cPass == 0) != highPrioritySeed) continue;

      visitedScratch_[i] = 1u;
      int clusterCount = 1;
      float wSum = std::max(0.05f, seed.confidence);
      float maxVoxelConf = seed.confidence;
      Vec3 posSum = Vec3{seed.wx, seed.wy, seed.wz} * wSum;
      Vec3 velSum = Vec3{seed.vx, 0.0f, seed.vz} * wSum;
      Vec3 minLoc{};
      Vec3 maxLoc{};
      std::array<float, kNumGaussianSemClasses> classWeight{};
      const uint32_t seedCls = std::min(static_cast<uint32_t>(seed.sem), kNumGaussianSemClasses - 1u);
      classWeight[seedCls] += wSum;

      voxelHash_.forEachNeighbor(seed.wx, seed.wz, gfCfg.mergeRadiusM, [&](int jIdx) {
        const size_t j = static_cast<size_t>(jIdx);
        if (j == i || visitedScratch_[j] != 0u) return true;
        const auto& v = voxels[j];
        if (!areVoxelClassesMergeable(seed.sem, v.sem)) return true;
        const Vec3 delta{v.wx - seed.wx, v.wy - seed.wy, v.wz - seed.wz};
        const bool isSignPole =
          (seed.sem == SemanticClass::SignalSign && v.sem == SemanticClass::SignalSign);
        const float distSq = isSignPole
          ? (delta.x * delta.x + delta.z * delta.z)
          : delta.normSq();
        if (distSq > mergeRadSq) return true;

        visitedScratch_[j] = 1u;
        ++clusterCount;
        const float w = std::max(0.05f, v.confidence);
        wSum += w;
        maxVoxelConf = std::max(maxVoxelConf, v.confidence);
        posSum += Vec3{v.wx, v.wy, v.wz} * w;
        velSum += Vec3{v.vx, 0.0f, v.vz} * w;
        const Vec3 loc = egoYawRot.invRotateVector(delta);
        minLoc.x = std::min(minLoc.x, loc.x);
        minLoc.y = std::min(minLoc.y, loc.y);
        minLoc.z = std::min(minLoc.z, loc.z);
        maxLoc.x = std::max(maxLoc.x, loc.x);
        maxLoc.y = std::max(maxLoc.y, loc.y);
        maxLoc.z = std::max(maxLoc.z, loc.z);
        const uint32_t cls = std::min(static_cast<uint32_t>(v.sem), kNumGaussianSemClasses - 1u);
        classWeight[cls] += w;
        return true;
      });

      const Vec3 mean = posSum * (1.0f / wSum);
      uint32_t domCls = seedCls;
      for (uint32_t c = 0u; c < kNumGaussianSemClasses; ++c) {
        if (classWeight[c] > classWeight[domCls]) domCls = c;
      }
      SemanticClass domSem = static_cast<SemanticClass>(domCls);
      if (voxels.size() > kMinDenseSceneVoxelCount && domSem == SemanticClass::Vehicle) {
        if (!isNearAnyVehicleTrackXZ(
              isoFromWorld, tracks, mean.x, mean.z, kVehicleClusterTrackMatchRadiusM)) {
          if (!tracks.empty() ||
              std::abs(seed.egoY) >= kVehicleClusterMaxOffRoadAbsYM ||
              seed.egoX <= kVehicleClusterMinRearEgoXM) {
            continue;
          }
          domCls = static_cast<uint32_t>(SemanticClass::Static);
          domSem = SemanticClass::Static;
          classWeight.fill(0.0f);
          classWeight[domCls] = wSum;
        }
      }
      if (voxels.size() > kMinDenseSceneVoxelCount && domSem == SemanticClass::Static) {
        const bool isolatedHighOrOffRoad =
          (seed.wy > kIsolatedStaticMinHeightM ||
           seed.egoX <= kIsolatedStaticMinEgoXM ||
           std::abs(seed.egoY) >= kIsolatedStaticOffRoadAbsYM);
        if (isolatedHighOrOffRoad && clusterCount < kMinOffRoadStaticClusterSize) {
          continue;
        }
        if ((mean.y > kElevatedStaticNearTrackMinYM ||
             std::abs(seed.egoY) >= kIsolatedStaticOffRoadAbsYM) &&
            isNearActiveVehicleTrackXZ(
              tracks, mean.x, mean.z, kStaticNearActiveTrackRadiusM)) {
          continue;
        }
      }
      if (nearExistingGaussian(
            gaussianHash_, outGaussians, mean,
            kClusterDuplicateMergeFrac * gfCfg.mergeRadiusM, domSem)) {
        continue;
      }

      const float spanX = std::min(kMaxClusterExtentM, maxLoc.x - minLoc.x);
      const float spanY = std::min(kMaxClusterExtentM, maxLoc.y - minLoc.y);
      const float spanZ = std::min(kMaxClusterExtentM, maxLoc.z - minLoc.z);
      Gaussian3DPrimitive g{};
      g.mean = mean;
      g.scale = {
        clampf(0.5f * spanX + kVoxelClusterExpandFrac * cfg.occStepY, kDefaultMinScaleM, kMaxVoxelClusterScaleXZ),
        clampf(0.5f * spanY + kVoxelStepExpandFrac * cfg.occStepZ, kDefaultMinScaleM, kDefaultMaxScaleM),
        clampf(0.5f * spanZ + kVoxelClusterExpandFrac * cfg.occStepX, kDefaultMinScaleM, kMaxVoxelClusterScaleXZ)
      };
      g.rot = egoYawRot;
      const float avgVoxelConf = clampf(wSum / static_cast<float>(clusterCount), 0.0f, 1.0f);
      g.confidence = clampf(std::max(avgVoxelConf, 0.96f * maxVoxelConf), 0.0f, 1.0f);
      g.opacity = clampf(g.confidence, kMinGaussianOpacity, kMaxGaussianOpacity);
      g.velWorld = velSum * (1.0f / wSum);
      g.isDynamic = (domSem == SemanticClass::Vehicle || domSem == SemanticClass::Pedestrian);
      for (uint32_t c = 0u; c < kNumGaussianSemClasses; ++c) {
        const float share = classWeight[c] / std::max(0.05f, wSum);
        g.semLogits[c] = (share > 0.01f)
          ? clampf(kDominantLogitScale * share, kSemLogitMin, kSemLogitMax)
          : kBackgroundLogit;
      }
      if (hasPrev) applyTemporalPrior(gfCfg, prevHash_, *prevGaussians, g);
      pushGaussian(g);
    }
  }

  // 3. Backfill corroborated locked static memory structures not already covered.
  const float staticOccThresh = std::max(0.45f, std::min(0.35f, gfCfg.minVoxelOccProb));
  if (staticCells && staticNx > 0 && staticNy > 0 &&
      static_cast<int>(staticCells->size()) == staticNx * staticNy) {
    BevSupportMask support;
    support.buildFromVoxelsShadowsAndTracks(
      cfg, staticNx, staticNy, ego, voxels, nullptr, tracks, signFilter);
    const Mat4 wFromIso = BEVFormer::worldFromIsoEgo(ego);
    const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(staticNx);
    const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(staticNy);
    // Prioritize forward roadside locked structures before behind-ego cells.
    for (int pass = 0; pass < 2 && outGaussians.size() < cap; ++pass) {
      for (int iy = 0; iy < staticNy && outGaussians.size() < cap; ++iy) {
        const float yIso = cfg.bevMinY + (static_cast<float>(iy) + 0.5f) * cellDy;
        for (int ix = 0; ix < staticNx && outGaussians.size() < cap; ++ix) {
          const auto& c = (*staticCells)[static_cast<size_t>(iy) * staticNx + ix];
          if (c.meta.z <= 0.5f || c.featConf.x < staticOccThresh ||
              c.featConf.w < 0.78f) {
            continue;
          }
          const float xIso = cfg.bevMinX + (static_cast<float>(ix) + 0.5f) * cellDx;
          if (std::abs(yIso) <= 2.4f) continue;
          const int cellPass = (xIso > 0.0f) ? 0 : 1;
          if (cellPass != pass) continue;
          if (!support.hasSupport(ix, iy, staticNx, staticNy)) continue;

          const int rawSem = static_cast<int>(std::lround(c.featConf.z));
          const SemanticClass sem = (rawSem == static_cast<int>(SemanticClass::SignalSign))
            ? SemanticClass::SignalSign
            : SemanticClass::Static;
          const Vec3 wp = wFromIso.transformPoint({xIso, yIso, 0.0f});
          if (sem == SemanticClass::Static &&
              isNearActiveVehicleTrackXZ(tracks, wp.x, wp.z, 4.5f)) {
            continue;
          }
          const float h = std::max(kStaticCellMinHeightM, c.featConf.y);
          const Vec3 center{wp.x, 0.5f * h, wp.z};
          const float dedupRad = std::max(1.35f, gfCfg.mergeRadiusM * 1.6f);
          if (nearExistingGaussian(gaussianHash_, outGaussians, center, dedupRad, sem)) {
            continue;
          }

          Gaussian3DPrimitive g{};
          g.mean = center;
          g.scale = {kStaticCellHalfExtentXZ, 0.5f * h, kStaticCellHalfExtentXZ};
          g.rot = egoYawRot;
          g.confidence = clampf(c.featConf.w, 0.0f, 1.0f);
          g.opacity = clampf(kStaticCellOpacityBase + kStaticCellOpacityGain * g.confidence,
                             kMinGaussianOpacity, kMaxGaussianOpacity);
          g.fromStaticMem = true;
          g.staticMemLocked = true;
          seedSemanticLogits(g, sem, g.confidence);
          pushGaussian(g);
        }
      }
    }
  }

    return static_cast<uint32_t>(outGaussians.size());
}

} // namespace cybercab::sota
