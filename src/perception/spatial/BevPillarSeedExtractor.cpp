#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "perception/GaussianSpatialFilter.hpp"
#include <algorithm>
#include <cmath>

namespace cybercab::spatial {
namespace {

constexpr float kSignSeedYM = 1.45f;
constexpr float kOverhangSeedYM = 3.55f;

float smoothstepf(float e0, float e1, float x) {
  const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

void computeTrackMasks(float egoX, float egoY, float metaZ,
                       const std::vector<TrackPriorGpu>& tracks,
                       bool& outRayBleed, bool& outNearTrack) {
  outRayBleed = false;
  outNearTrack = false;
  const size_t nTr = std::min<size_t>(tracks.size(), 64u);
  for (size_t t = 0u; t < nTr; ++t) {
    const auto& tr = tracks[t];
    const int trSem = static_cast<int>(std::lround(tr.sizeMeta.z));
    if (tr.yawValid.w < 0.5f || trSem == static_cast<int>(SemanticClass::SignalSign)) {
      continue;
    }
    const float trRad = std::max(tr.sizeMeta.x, tr.sizeMeta.y);
    if (std::hypot(egoX - tr.posVel.x, egoY - tr.posVel.y) <= trRad + 1.80f) {
      outNearTrack = true;
    }
    if (metaZ < 1.55f && !outRayBleed) {
      const Vec2 cam = physicalHousingOriginIso(tr.posVel.y);
      const float vxT = tr.posVel.x - cam.x;
      const float vyT = tr.posVel.y - cam.y;
      const float rTr = std::hypot(vxT, vyT);
      const float vxP = egoX - cam.x;
      const float vyP = egoY - cam.y;
      const float rP = std::hypot(vxP, vyP);
      if (rTr > 1.2f && rP > rTr + trRad + 0.60f) {
        const float dx = vxT / rTr;
        const float dy = vyT / rTr;
        const float along = vxP * dx + vyP * dy;
        const float perp = std::abs(vxP * dy - vyP * dx);
        const float coneHalf = trRad + 0.55f + 0.14f * (rP - rTr);
        if (along > rTr && perp <= coneHalf) {
          outRayBleed = true;
        }
      }
    }
  }
}

}  // namespace

void BevPillarSeedExtractor::extract(const SimConfig& cfg,
                                     const EgoState& ego,
                                     const BevPillarHostView& view,
                                     const std::vector<TrackPriorGpu>& tracks,
                                     std::vector<ActiveVoxel>& outSeeds) {
  outSeeds.clear();
  if (!view.isValid()) return;

  const float stepX = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(view.nx);
  const float stepY = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(view.ny);
  const float sinEgo = std::sin(ego.yaw);
  const float cosEgo = std::cos(ego.yaw);

  for (int iy = 0; iy < view.ny; ++iy) {
    const float egoY = cfg.bevMinY + (static_cast<float>(iy) + 0.5f) * stepY;
    for (int ix = 0; ix < view.nx; ++ix) {
      const float egoX = cfg.bevMinX + (static_cast<float>(ix) + 0.5f) * stepX;
      if (egoX > -1.35f && egoX < 3.75f && std::abs(egoY) < 1.25f) continue;

      const size_t cell = static_cast<size_t>(iy) * static_cast<size_t>(view.nx) +
                          static_cast<size_t>(ix);
      const Vec4 meta = view.meta[cell];
      if (meta.x <= 0.12f) continue;

      const Vec4 f0 = view.feat[cell * 4u + 0u];
      const Vec4 f1 = view.feat[cell * 4u + 1u];
      const Vec4 f2 = view.feat[cell * 4u + 2u];
      const Vec4 zResp = view.pillarZ[cell];

      const float skyRoadDyn =
        clampf(1.0f - f2.x * 1.5f - f1.w * 0.35f - f2.y * 0.65f, 0.15f, 1.0f);
      const float fSig = std::max(f1.z, f2.w);
      const bool isSigPillar =
        (f2.w > 0.08f && fSig >= f1.x * 0.70f && fSig >= f1.y * 1.15f && f1.y < 0.08f);
      const float skyRoadMask = isSigPillar
        ? std::max(skyRoadDyn, clampf(0.50f + fSig * 0.85f, 0.50f, 1.0f))
        : skyRoadDyn;
      const float structMask = std::max({
        smoothstepf(0.008f, 0.035f, f0.z + f2.z * 0.5f),
        smoothstepf(0.32f, 0.58f, f1.x) * 0.92f,
        smoothstepf(0.08f, 0.22f, f2.w) * 0.95f});

      bool rayBleed = false;
      bool nearTrack = false;
      computeTrackMasks(egoX, egoY, meta.z, tracks, rayBleed, nearTrack);
      const float bleedMul = rayBleed ? 0.0f : 1.0f;
      const float baseTerm =
        f1.x * 0.85f + f1.y * 1.15f + std::max(f1.z * 0.70f, f2.w * 1.45f);
      const float gain = skyRoadMask * structMask * meta.x * bleedMul;
      const float wx = ego.pos.x + egoX * sinEgo + egoY * cosEgo;
      const float wz = ego.pos.z + egoX * cosEgo - egoY * sinEgo;
      const float sigma = std::sqrt(std::max(0.0f, meta.y));

      const float zGround = std::max(zResp.x, zResp.y * 0.90f);
      const float seedY = (zResp.x >= zResp.y) ? 0.55f : 1.05f;
      const bool isElevSign =
        (fSig > f1.x && fSig >= f1.y &&
         (f2.w > 0.08f || std::max(zResp.z, zResp.w) > 0.15f));
      const float groundGate = isElevSign
        ? smoothstepf(0.03f, 0.12f, zResp.x)
        : smoothstepf(0.04f, 0.18f, zResp.x);
      const float zForGround =
        isElevSign ? std::max({zGround, zResp.z, zResp.w}) : zGround;
      const float occGround = clampf(
        (zForGround * 1.25f + baseTerm) * gain * groundGate, 0.0f, 1.0f);
      const bool sigCol = (fSig > f1.x && fSig >= f1.y && f2.w > 0.12f);
      const float occGate = sigCol ? cfg.occThreshold : std::max(cfg.occThreshold, 0.46f);

      if (occGround > occGate &&
          (zForGround > 0.15f || (sigCol && zForGround > 0.09f))) {
        const float conf = clampf(occGround * 1.15f, 0.35f, 0.95f);
        const bool tallVeh =
          (f1.x > 0.14f && (zResp.w > 0.16f || zResp.z > 0.22f)) ||
          (f1.x > 0.22f && zResp.y > 0.20f);
        if (f1.y > f1.x * 1.08f + 0.02f && f1.y > fSig && !tallVeh) {
          if (!nearTrack) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + 0.90f, wx, wz,
                                SemanticClass::Pedestrian, conf, 0.0f, 0.0f, sigma});
          }
        } else if (isElevSign) {
          if (std::abs(egoY) < 4.2f || zResp.x > 0.08f) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + kSignSeedYM, wx, wz,
                                SemanticClass::SignalSign, conf, 0.0f, 0.0f, sigma});
          }
        } else if (f1.x > 0.25f) {
          if (!nearTrack && egoX > 0.0f && std::abs(egoY) < 4.2f && zResp.x > 0.12f) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + seedY, wx, wz,
                                SemanticClass::Static, conf, 0.0f, 0.0f, sigma});
          }
        } else {
          const bool offRoad = (egoX < 0.0f || std::abs(egoY) >= 4.2f);
          if (!offRoad || (!nearTrack && zResp.x > 0.14f && conf >= 0.60f)) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + seedY, wx, wz,
                                SemanticClass::Static, conf, 0.0f, 0.0f, sigma});
          }
        }
      }

      const float zHi = zResp.w * 0.70f;
      const float gateHi = isSigPillar ? smoothstepf(0.02f, 0.10f, zResp.x) : 1.0f;
      const float occHi = clampf((zHi * 1.25f + baseTerm) * gain * gateHi, 0.0f, 1.0f);
      if (egoX > 0.0f && std::abs(egoY) < 4.8f &&
          occHi > std::max(cfg.occThreshold, 0.46f) && zHi > 0.15f &&
          zResp.w > zResp.x * 1.4f && f1.x < 0.25f) {
        outSeeds.push_back({egoX, egoY, ego.pos.y + kOverhangSeedYM, wx, wz,
                            SemanticClass::Overhang,
                            clampf(occHi * 1.15f, 0.35f, 0.95f), 0.0f, 0.0f, sigma});
      }
    }
  }
}

}  // namespace cybercab::spatial
