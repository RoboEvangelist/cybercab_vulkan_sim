#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "perception/GaussianSpatialFilter.hpp"
#include <algorithm>
#include <cmath>

namespace cybercab::spatial {
namespace {

constexpr float kSignSeedYM = 1.45f;
constexpr float kOverhangSeedYM = 3.55f;
constexpr float kPedSeedYM = 0.90f;
constexpr float kLowGroundSeedYM = 0.55f;
constexpr float kHighGroundSeedYM = 1.05f;

constexpr size_t kMaxPriorTracks = 64u;
constexpr float kValidTrackFlagThresh = 0.5f;
constexpr float kNearTrackPadM = 1.80f;
constexpr float kSingleCamMaxHitCount = 1.55f;
constexpr float kMinRayTrackRangeM = 1.2f;
constexpr float kRayBleedBackOffsetM = 0.60f;
constexpr float kRayConeBasePadM = 0.55f;
constexpr float kRayConeSlope = 0.14f;

constexpr float kMinElevPoleFeat = 0.085f;
constexpr float kMinElevPoleGroundResp = 0.06f;
constexpr float kMinSignalLedFeat = 0.08f;
constexpr float kStrongSignalLedFeat = 0.10f;
constexpr float kMinElevUpperResp = 0.15f;
constexpr float kMinSignPoleLateralAbsYM = 2.1f;
constexpr float kRoadCorridorMaxAbsYM = 4.2f;
constexpr float kOverhangCorridorMaxAbsYM = 4.8f;
constexpr float kMinStaticVehGroundResp = 0.12f;
constexpr float kMinOffRoadStaticGroundResp = 0.14f;
constexpr float kMinOffRoadStaticConf = 0.60f;

constexpr float kCellCenterHalf = 0.5f;
constexpr float kEgoFootprintMinXM = -1.35f;
constexpr float kEgoFootprintMaxXM = 3.75f;
constexpr float kEgoFootprintHalfYM = 1.25f;
constexpr float kMinCellMetaWeight = 0.12f;
constexpr float kSmoothstepThree = 3.0f;
constexpr float kSmoothstepTwo = 2.0f;

constexpr size_t kCellFeatStride = 4u;
constexpr size_t kFeatSlot0 = 0u;
constexpr size_t kFeatSlot1 = 1u;
constexpr size_t kFeatSlot2 = 2u;

constexpr float kSkyRoadF2xWeight = 1.5f;
constexpr float kSkyRoadF1wWeight = 0.35f;
constexpr float kSkyRoadF2yWeight = 0.65f;
constexpr float kSkyRoadMinDyn = 0.15f;
constexpr float kSigPillarMinF2w = 0.08f;
constexpr float kSigPillarVehRatio = 0.70f;
constexpr float kSigPillarPedRatio = 1.15f;
constexpr float kSigPillarMaxPedFeat = 0.08f;
constexpr float kSigPillarSkyBase = 0.50f;
constexpr float kSigPillarSkyGain = 0.85f;

constexpr float kStructEdgeLo = 0.008f, kStructEdgeHi = 0.035f;
constexpr float kStructF2zWeight = 0.5f;
constexpr float kStructVehLo = 0.32f, kStructVehHi = 0.58f, kStructVehWeight = 0.92f;
constexpr float kStructSigLo = 0.08f, kStructSigHi = 0.22f, kStructSigWeight = 0.95f;

constexpr float kBaseVehWeight = 0.85f;
constexpr float kBasePedWeight = 1.15f;
constexpr float kBaseLedWeight = 0.70f;
constexpr float kBasePoleWeight = 1.45f;
constexpr float kZMidWeight = 0.90f;

constexpr float kElevGroundGateLo = 0.03f, kElevGroundGateHi = 0.12f;
constexpr float kStdGroundGateLo = 0.04f, kStdGroundGateHi = 0.18f;
constexpr float kOccZScale = 1.25f;
constexpr float kSigColMinF2w = 0.12f;
constexpr float kMinStdOccThreshold = 0.46f;
constexpr float kMinGroundZResp = 0.15f;
constexpr float kMinSigColZResp = 0.09f;

constexpr float kSeedConfScale = 1.15f;
constexpr float kMinSeedConf = 0.35f;
constexpr float kMaxSeedConf = 0.95f;

constexpr float kTallVehHighFeatThresh = 0.14f;
constexpr float kTallVehWThresh = 0.16f;
constexpr float kTallVehZThresh = 0.22f;
constexpr float kTallVehMidFeatThresh = 0.22f;
constexpr float kTallVehYThresh = 0.20f;
constexpr float kPedOverVehScale = 1.08f;
constexpr float kPedOverVehBias = 0.02f;
constexpr float kStaticVehFeatThresh = 0.25f;

constexpr float kOverhangZScale = 0.70f;
constexpr float kOverhangSigGateLo = 0.02f, kOverhangSigGateHi = 0.10f;
constexpr float kOverhangVsGroundRatio = 1.4f;

struct PackedPriorTrack {
  float posX = 0.0f;
  float posY = 0.0f;
  float trRad = 0.0f;
  float nearRadSq = 0.0f;
  float camX = 0.0f;
  float camY = 0.0f;
  float rTr = 0.0f;
  float dirX = 0.0f;
  float dirY = 0.0f;
  float minBleedRP = 0.0f;
  float minBleedRPSq = 0.0f;
  bool canCastBleed = false;
};

float smoothstepf(float e0, float e1, float x) {
  const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
  return t * t * (kSmoothstepThree - kSmoothstepTwo * t);
}

size_t packPriorTracks(const std::vector<TrackPriorGpu>& tracks,
                       std::array<PackedPriorTrack, kMaxPriorTracks>& outPacked) {
  size_t count = 0u;
  const size_t nTr = std::min<size_t>(tracks.size(), kMaxPriorTracks);
  for (size_t t = 0u; t < nTr; ++t) {
    const auto& tr = tracks[t];
    if (tr.yawValid.w < kValidTrackFlagThresh) {
      continue;
    }
    const int trSem = static_cast<int>(std::lround(tr.sizeMeta.z));
    if (trSem == static_cast<int>(SemanticClass::SignalSign)) {
      continue;
    }
    PackedPriorTrack& dst = outPacked[count++];
    const float trRad = std::max(tr.sizeMeta.x, tr.sizeMeta.y);
    const float nearRad = trRad + kNearTrackPadM;
    dst.posX = tr.posVel.x;
    dst.posY = tr.posVel.y;
    dst.trRad = trRad;
    dst.nearRadSq = nearRad * nearRad;

    const Vec2 cam = physicalHousingOriginIso(tr.posVel.y);
    const float vxT = tr.posVel.x - cam.x;
    const float vyT = tr.posVel.y - cam.y;
    const float rTr = std::hypot(vxT, vyT);
    dst.camX = cam.x;
    dst.camY = cam.y;
    dst.rTr = rTr;
    dst.canCastBleed = (rTr > kMinRayTrackRangeM);
    if (dst.canCastBleed) {
      const float invR = 1.0f / rTr;
      dst.dirX = vxT * invR;
      dst.dirY = vyT * invR;
      dst.minBleedRP = rTr + trRad + kRayBleedBackOffsetM;
      dst.minBleedRPSq = dst.minBleedRP * dst.minBleedRP;
    }
  }
  return count;
}

void computeTrackMasksFast(float egoX, float egoY, float metaZ,
                           const PackedPriorTrack* packed, size_t packedCount,
                           bool& outRayBleed, bool& outNearTrack) {
  outRayBleed = false;
  outNearTrack = false;
  const bool needRayBleed = (metaZ < kSingleCamMaxHitCount);
  for (size_t t = 0u; t < packedCount; ++t) {
    const PackedPriorTrack& tr = packed[t];
    if (!outNearTrack) {
      const float dx = egoX - tr.posX;
      const float dy = egoY - tr.posY;
      if ((dx * dx + dy * dy) <= tr.nearRadSq) {
        outNearTrack = true;
      }
    }
    if (needRayBleed && !outRayBleed && tr.canCastBleed) {
      const float vxP = egoX - tr.camX;
      const float vyP = egoY - tr.camY;
      const float along = vxP * tr.dirX + vyP * tr.dirY;
      if (along > tr.rTr) {
        const float rPSq = vxP * vxP + vyP * vyP;
        if (rPSq > tr.minBleedRPSq) {
          const float rP = std::sqrt(rPSq);
          const float perp = std::abs(vxP * tr.dirY - vyP * tr.dirX);
          const float coneHalf =
            tr.trRad + kRayConeBasePadM + kRayConeSlope * (rP - tr.rTr);
          if (rP > tr.minBleedRP && perp <= coneHalf) {
            outRayBleed = true;
          }
        }
      }
    }
    if (outNearTrack && (!needRayBleed || outRayBleed)) {
      break;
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

  std::array<PackedPriorTrack, kMaxPriorTracks> packedTracks{};
  const size_t packedCount = packPriorTracks(tracks, packedTracks);

  const float stepX = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(view.nx);
  const float stepY = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(view.ny);
  const float sinEgo = std::sin(ego.yaw);
  const float cosEgo = std::cos(ego.yaw);

  for (int iy = 0; iy < view.ny; ++iy) {
    const float egoY = cfg.bevMinY + (static_cast<float>(iy) + kCellCenterHalf) * stepY;
    const size_t rowBase = static_cast<size_t>(iy) * static_cast<size_t>(view.nx);
    for (int ix = 0; ix < view.nx; ++ix) {
      const float egoX = cfg.bevMinX + (static_cast<float>(ix) + kCellCenterHalf) * stepX;
      if (egoX > kEgoFootprintMinXM && egoX < kEgoFootprintMaxXM &&
          std::abs(egoY) < kEgoFootprintHalfYM) {
        continue;
      }

      const size_t cell = rowBase + static_cast<size_t>(ix);
      const Vec4 meta = view.meta[cell];
      if (meta.x <= kMinCellMetaWeight) continue;

      const Vec4 f0 = view.feat[cell * kCellFeatStride + kFeatSlot0];
      const Vec4 f1 = view.feat[cell * kCellFeatStride + kFeatSlot1];
      const Vec4 f2 = view.feat[cell * kCellFeatStride + kFeatSlot2];
      const Vec4 zResp = view.pillarZ[cell];

      const float skyRoadDyn =
        clampf(1.0f - f2.x * kSkyRoadF2xWeight - f1.w * kSkyRoadF1wWeight - f2.y * kSkyRoadF2yWeight,
               kSkyRoadMinDyn, 1.0f);
      const float fSig = std::max(f1.z, f2.w);
      const bool isSigPillar =
        (f2.w > kSigPillarMinF2w && fSig >= f1.x * kSigPillarVehRatio &&
         fSig >= f1.y * kSigPillarPedRatio && f1.y < kSigPillarMaxPedFeat);
      const float skyRoadMask = isSigPillar
        ? std::max(skyRoadDyn, clampf(kSigPillarSkyBase + fSig * kSigPillarSkyGain, kSigPillarSkyBase, 1.0f))
        : skyRoadDyn;
      const float structMask = std::max({
        smoothstepf(kStructEdgeLo, kStructEdgeHi, f0.z + f2.z * kStructF2zWeight),
        smoothstepf(kStructVehLo, kStructVehHi, f1.x) * kStructVehWeight,
        smoothstepf(kStructSigLo, kStructSigHi, f2.w) * kStructSigWeight});

      bool rayBleed = false;
      bool nearTrack = false;
      if (packedCount > 0u) {
        computeTrackMasksFast(egoX, egoY, meta.z, packedTracks.data(), packedCount,
                              rayBleed, nearTrack);
      }
      const float bleedMul = rayBleed ? 0.0f : 1.0f;
      const float baseTerm =
        f1.x * kBaseVehWeight + f1.y * kBasePedWeight +
        std::max(f1.z * kBaseLedWeight, f2.w * kBasePoleWeight);
      const float gain = skyRoadMask * structMask * meta.x * bleedMul;
      const float wx = ego.pos.x + egoX * sinEgo + egoY * cosEgo;
      const float wz = ego.pos.z + egoX * cosEgo - egoY * sinEgo;
      const float sigma = std::sqrt(std::max(0.0f, meta.y));

      const float zGround = std::max(zResp.x, zResp.y * kZMidWeight);
      const float seedY = (zResp.x >= zResp.y) ? kLowGroundSeedYM : kHighGroundSeedYM;
      const bool isElevSign =
        (fSig > f1.x && fSig >= f1.y &&
         ((f2.w > kMinElevPoleFeat && zResp.x > kMinElevPoleGroundResp) ||
          (f1.z > kMinSignalLedFeat && std::max(zResp.z, zResp.w) > kMinElevUpperResp)));
      const float groundGate = isElevSign
        ? smoothstepf(kElevGroundGateLo, kElevGroundGateHi, zResp.x)
        : smoothstepf(kStdGroundGateLo, kStdGroundGateHi, zResp.x);
      const float zForGround =
        isElevSign ? std::max({zGround, zResp.z, zResp.w}) : zGround;
      const float occGround = clampf(
        (zForGround * kOccZScale + baseTerm) * gain * groundGate, 0.0f, 1.0f);
      const bool sigCol = (fSig > f1.x && fSig >= f1.y && f2.w > kSigColMinF2w);
      const float occGate = sigCol ? cfg.occThreshold : std::max(cfg.occThreshold, kMinStdOccThreshold);

      if (occGround > occGate &&
          (zForGround > kMinGroundZResp || (sigCol && zForGround > kMinSigColZResp))) {
        const float conf = clampf(occGround * kSeedConfScale, kMinSeedConf, kMaxSeedConf);
        const bool tallVeh =
          (f1.x > kTallVehHighFeatThresh &&
           (zResp.w > kTallVehWThresh || zResp.z > kTallVehZThresh)) ||
          (f1.x > kTallVehMidFeatThresh && zResp.y > kTallVehYThresh);
        if (f1.y > f1.x * kPedOverVehScale + kPedOverVehBias && f1.y > fSig && !tallVeh) {
          if (!nearTrack) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + kPedSeedYM, wx, wz,
                                SemanticClass::Pedestrian, conf, 0.0f, 0.0f, sigma});
          }
        } else if (isElevSign) {
          if (!nearTrack &&
              (f1.z > kStrongSignalLedFeat ||
               (std::abs(egoY) >= kMinSignPoleLateralAbsYM &&
                zResp.x > kMinElevPoleGroundResp))) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + kSignSeedYM, wx, wz,
                                SemanticClass::SignalSign, conf, 0.0f, 0.0f, sigma});
          }
        } else if (f1.x > kStaticVehFeatThresh) {
          if (!nearTrack && egoX > 0.0f &&
              std::abs(egoY) < kRoadCorridorMaxAbsYM &&
              zResp.x > kMinStaticVehGroundResp) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + seedY, wx, wz,
                                SemanticClass::Static, conf, 0.0f, 0.0f, sigma});
          }
        } else {
          const bool offRoad = (egoX < 0.0f || std::abs(egoY) >= kRoadCorridorMaxAbsYM);
          if (!offRoad || (!nearTrack &&
                           zResp.x > kMinOffRoadStaticGroundResp &&
                           conf >= kMinOffRoadStaticConf)) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + seedY, wx, wz,
                                SemanticClass::Static, conf, 0.0f, 0.0f, sigma});
          }
        }
      }

      const float zHi = zResp.w * kOverhangZScale;
      const float gateHi =
        isSigPillar ? smoothstepf(kOverhangSigGateLo, kOverhangSigGateHi, zResp.x) : 1.0f;
      const float occHi = clampf((zHi * kOccZScale + baseTerm) * gain * gateHi, 0.0f, 1.0f);
      if (egoX > 0.0f && std::abs(egoY) < kOverhangCorridorMaxAbsYM &&
          occHi > std::max(cfg.occThreshold, kMinStdOccThreshold) && zHi > kMinGroundZResp &&
          zResp.w > zResp.x * kOverhangVsGroundRatio && f1.x < kStaticVehFeatThresh) {
        outSeeds.push_back({egoX, egoY, ego.pos.y + kOverhangSeedYM, wx, wz,
                            SemanticClass::Overhang,
                            clampf(occHi * kSeedConfScale, kMinSeedConf, kMaxSeedConf),
                            0.0f, 0.0f, sigma});
      }
    }
  }
}

}  // namespace cybercab::spatial
