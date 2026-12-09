#include "planning/v15/AutoregressivePolicy.hpp"
#include "perception/HeadingMath.hpp"
#include "perception/v15/RoadGaussianSoA.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include "planning/RssCorridor.hpp"
#include "planning/SafetyCommon.hpp"
#include "planning/sota/WorldModelGuidance.hpp"
#include "planning/v15/AutoregSafety.hpp"
#include "planning/v15/GaussianRolloutScorer.hpp"
#include "planning/v15/StaticVoxelGuard.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace cybercab::v15 {
namespace {
constexpr float kOnRoadMaxLatM = 3.65f, kEvalMaxDistM = 24.0f, kVoxelMaxDistM = 18.0f, kVoxelMaxHeightM = 2.2f;
constexpr float kVoxelPedRadM = 1.95f, kVoxelVehRadM = 1.35f, kVoxelCostGain = 140.0f, kVoxelMaxCost = 280.0f;
constexpr float kTrackPedRadM = 2.10f, kTrackPedCostGain = 650.0f, kTrackVehCostGain = 320.0f;
constexpr float kBlindVoxMinX = -5.5f, kBlindVoxMaxX = 7.5f, kBlindVoxLatM = 1.35f;
constexpr int kBlindVoxMinCnt = 3, kCorridorSteps = 36;
constexpr float kStaticMaxVelMs = 0.35f, kStaticMinFwdM = 0.5f, kStaticMaxFwdM = 9.5f, kStaticLatM = 1.35f;
constexpr float kCandBlockedThresh = 40.0f, kSignalSouthZ = 36.0f, kSignalBackWinM = 36.0f, kSignalMarginM = 1.5f;
constexpr float kStopSignNorthZ = -36.0f, kStopSignMinX = 13.0f, kStopSignMaxX = 40.0f, kStopSignLineX = 14.5f;
constexpr float kMinKappaFloor = 0.015f, kSigmaCruiseGain = 0.32f, kSigmaBase = 0.22f, kCorridorMinM = 32.0f;
constexpr size_t kScratchReserveCap = 64u;
constexpr int kNumLaneCands = 2;
constexpr float kInvalidRoadLatM = 1e3f;
constexpr float kLane0NearMaxLatM = -0.4f;
constexpr float kLane0NearMinFwdM = -10.0f;
constexpr float kLane0NearMaxFwdM = 26.0f;
constexpr float kCorridorExtraLenM = 4.0f;
constexpr float kCorridorGroundYM = 0.08f;
constexpr float kMinSigmaSpeedScale = 0.65f;
constexpr float kPosSigmaPadScale = 0.15f;
constexpr float kPosSigmaPadMaxM = 0.45f;
constexpr float kAutoregYawPadLenFrac = 0.12f;
constexpr float kAutoregYawPadSigScale = 0.20f;
constexpr float kAutoregYawPadMaxAngleRad = 0.30f;
constexpr float kAutoregYawPadMaxM = 0.08f;
} // namespace

float AutoregressivePolicy::clampToMiddleOfLane(float lat, const V15PolicyConfig& p) {
    const float sign = (lat >= 0.0f) ? 1.0f : -1.0f;
    return sign * clampf(std::abs(lat), p.minLaneAbsM, p.maxLaneAbsM);
}

float AutoregressivePolicy::computeTruckShyOffset(float baseLaneLat, const EgoState& ego,
                                                  const std::vector<Track3D>& tracks,
                                                  const V15PolicyConfig& p) {
    const float laneSign = (baseLaneLat >= 0.0f) ? 1.0f : -1.0f;
    float target = laneSign * p.laneCenterAbsM;
    const float sE = std::sin(ego.yaw), cE = std::cos(ego.yaw);
    for (const auto& tr : tracks) {
        if (tr.semantic != SemanticClass::Vehicle || tr.halfExtents.z < p.truckHalfLengthMinM) continue;
        const float dx = tr.worldPos.x - ego.pos.x, dz = tr.worldPos.z - ego.pos.z;
        const float sFwd = sE * dx + cE * dz, dLeft = cE * dx - sE * dz;
        const float truckRoadLat = ego.currentLateralOffset + dLeft;
        const float absLat = std::abs(truckRoadLat - baseLaneLat);
        if (sFwd > p.truckShyFwdMinM && sFwd < p.truckShyFwdMaxM &&
            absLat > p.adjLaneMinSepM && absLat < p.adjLaneMaxSepM) {
            const float shySign = (truckRoadLat > baseLaneLat) ? -1.0f : 1.0f;
            const float fadeSpan = std::max(1.0f, p.truckShyFwdMaxM - 8.0f);
            const float w = clampf(1.0f - std::max(0.0f, sFwd - 8.0f) / fadeSpan, 0.25f, 1.0f);
            target = laneSign * p.laneCenterAbsM + shySign * (p.maxTruckShyM * w);
            break;
        }
    }
    return clampToMiddleOfLane(target, p);
}

void AutoregressivePolicy::rolloutMiddleOfLane(const EgoState& ego, const ClosedCatmullRomCurve3& centerline,
                                               float loopU, float currentLat, float targetLat,
                                               int steps, float lookaheadDist,
                                               std::vector<Vec3>& outTraj, float& outMaxKappa,
                                               const V15PolicyConfig& p) {
    const int n = std::max(6, steps);
    const float totalLen = centerline.getLength(), cleanLat = clampToMiddleOfLane(targetLat, p);
    const float ds = lookaheadDist / static_cast<float>(n - 1);
    const float dtStep = ds / std::max(std::abs(ego.speed), p.rolloutMinSpeedMs);
    outTraj.resize(static_cast<size_t>(n));
    // Autoregressive lateral state rollout d_{k+1} = d_k + clamp(k_p*(d_tgt - d_k), +-v_lat_max) * dtStep
    float lat = currentLat;
    for (int s = 0; s < n; ++s) {
        const float distAlong = static_cast<float>(s) * ds;
        float u = std::fmod(loopU + distAlong / totalLen, 1.0f);
        if (u < 0.0f) u += 1.0f;
        const Vec3 cPt = centerline.getPointAt(u), tan = centerline.getTangentAt(u);
        const Vec3 left{tan.z, 0.0f, -tan.x};
        Vec3 wp = cPt + left * lat;
        wp.y = 0.12f;
        outTraj[static_cast<size_t>(s)] = wp;
        const float vLat = clampf((cleanLat - lat) * p.latGainPerS, -p.maxLatSpeedMs, p.maxLatSpeedMs);
        lat += vLat * dtStep;
    }
    outMaxKappa = 0.0f;
    const float halfChord = p.curveChordHalfM, duChord = halfChord / std::max(totalLen, 1.0f);
    for (float sM : {2.0f, 6.0f, 10.0f, 14.0f}) {
        float uc = std::fmod(loopU + sM / totalLen, 1.0f);
        if (uc < 0.0f) uc += 1.0f;
        float um = std::fmod(uc - duChord + 1.0f, 1.0f), up = std::fmod(uc + duChord, 1.0f);
        const Vec3 t0 = centerline.getTangentAt(um), t1 = centerline.getTangentAt(up);
        outMaxKappa = std::max(outMaxKappa, std::abs(wrapAngle(std::atan2(t1.x, t1.z) - std::atan2(t0.x, t0.z))) / (2.0f * halfChord));
    }
}

void AutoregressivePolicy::plan(const SimConfig& cfg, WorldEngine& world,
                                const PerceptionFrameOutput& perc, PlannerCommand& cmd,
                                const AutoregConfig& acfg) {
    (void)acfg;
  const V15PolicyConfig& p = cfg.v15Policy;
  const EgoState& ego = world.ego();
  const auto& centerline = world.centerline();
  const float totalLoopLen = centerline.getLength();
  float loopU = 0.0f;
  Vec3 curTan{};
  const float currentLat = safety::roadLateralOffsetM(world, ego.pos, &loopU, &curTan);
    const float latHeading = (std::sin(ego.yaw) * curTan.z) - (std::cos(ego.yaw) * curTan.x);
    const float lookaheadDist = std::max(p.minLookaheadM, std::max(0.0f, ego.speed) * p.lookaheadTimeSec + p.lookaheadBaseM);
    const int trajSteps = std::max(8, cfg.trajSteps);
    const bool sirenRecedingBehind =
      (std::abs(perc.v15.sirenBearingRad) > 2.09f && perc.v15.sirenDopplerHz < -6.0f);
    const bool sirenYield =
      (perc.v15.sirenDetected && perc.v15.sirenConfidence > p.sirenConfThresh && !sirenRecedingBehind);
    const float baseLats[2] = {-p.laneCenterAbsM, p.laneCenterAbsM};
    const int curLane = (currentLat >= 0.0f) ? 1 : 0;
    const float sE = std::sin(ego.yaw), cE = std::cos(ego.yaw);
    const float bumperFwd = ego.hz + ego.centerOffsetForward;
    const float egoObbCx = ego.pos.x + sE * ego.centerOffsetForward, egoObbCz = ego.pos.z + cE * ego.centerOffsetForward;
    const float frontBumperX = ego.pos.x + sE * bumperFwd, frontBumperZ = ego.pos.z + cE * bumperFwd;

    const SignalPhase laneSig = world.signalPhaseForLane(curLane);
    const bool sigRedOrYel =
      (laneSig == SignalPhase::Red || laneSig == SignalPhase::Yellow);
    const bool redOrYellow =
      (ego.pos.z > kSignalSouthZ &&
       ego.pos.x > WorldEngine::kStopLineX - kSignalBackWinM &&
       ego.pos.x < WorldEngine::kStopLineX + kSignalMarginM && sigRedOrYel);
    const bool atStopSign = (ego.pos.z < kStopSignNorthZ && ego.pos.x > kStopSignMinX &&
                             ego.pos.x < kStopSignMaxX && ego.passedStopSignCooldown <= 0.0f);
    float stopHorizonM = kEvalMaxDistM;
    if (redOrYellow) stopHorizonM = std::min(stopHorizonM, std::max(4.5f, (WorldEngine::kStopLineX - frontBumperX) + 1.0f));
    if (atStopSign) stopHorizonM = std::min(stopHorizonM, std::max(4.5f, (frontBumperX - kStopSignLineX) + 1.0f));

  thread_local std::vector<float> trRoadLat;
  trRoadLat.reserve(kScratchReserveCap);
  trRoadLat.assign(perc.tracks.size(), kInvalidRoadLatM);
  bool lane0VehicleNearby = false;
  for (size_t i = 0; i < perc.tracks.size(); ++i) {
    const auto& tr = perc.tracks[i];
    if (tr.semantic != SemanticClass::Vehicle) continue;
    trRoadLat[i] = safety::roadLateralOffsetM(world, tr.worldPos);
    const float sFwd =
      sE * (tr.worldPos.x - ego.pos.x) + cE * (tr.worldPos.z - ego.pos.z);
    if (trRoadLat[i] < kLane0NearMaxLatM && trRoadLat[i] > -kOnRoadMaxLatM &&
        sFwd > kLane0NearMinFwdM && sFwd < kLane0NearMaxFwdM) {
      lane0VehicleNearby = true;
    }
  }

  cmd.candidateTrajectories.resize(kNumLaneCands);
  cmd.candidateBlocked.assign(kNumLaneCands, false);
  float candOffsets[kNumLaneCands]{};
  float candKappa[kNumLaneCands]{};
  float candLeadGap[kNumLaneCands]{kUnboundedGapM, kUnboundedGapM};
  float candSpeedScale[kNumLaneCands]{kUnitSpeedScale, kUnitSpeedScale};
  bool staticBlocked[kNumLaneCands]{false, false};
  int bestIdx = curLane;
  float bestScore = std::numeric_limits<float>::infinity();

  thread_local RoadGaussianSoA roadGaussians;
  if (perc.activeVoxels.empty()) {
    roadGaussians.packRoadBlockingWithOnRoadStatic(world, perc.spatialGaussians());
  } else {
    roadGaussians.packRoadBlocking(perc.spatialGaussians());
  }

  for (int c = 0; c < kNumLaneCands; ++c) {
    const float baseC = sirenYield
      ? ((c == 0) ? p.sirenRightPullM : baseLats[curLane])
      : computeTruckShyOffset(baseLats[c], ego, perc.tracks, p);
    const ComfortRolloutChoice choice = sirenYield
      ? ComfortRolloutChoice{baseC, kUnitSpeedScale, 0.0f, 0.0f, kUnboundedGapM}
      : selectComfortSubRolloutSoA(
          baseC, currentLat, (c == curLane) ? currentLat : baseLats[c], ego,
          centerline, loopU, lookaheadDist, stopHorizonM, roadGaussians, p);
    candOffsets[c] = choice.targetLatM;
    candSpeedScale[c] = choice.speedScale;
    candLeadGap[c] = std::min(candLeadGap[c], choice.minGaussianGapM);
    rolloutMiddleOfLane(ego, centerline, loopU, currentLat, candOffsets[c],
                        trajSteps, lookaheadDist, cmd.candidateTrajectories[c],
                        candKappa[c], p);
    float cost = choice.comfortJerkCost +
                 sota::candidateGuidanceCost(cfg, perc, candOffsets[c], c, curLane, sirenYield);
    float voxCost = 0.0f, obsCost = choice.gaussianCost;
    const SignalPhase cSig = world.signalPhaseForLane(c);
    const bool sigLockC = (cSig == SignalPhase::Red || cSig == SignalPhase::Yellow) &&
      (ego.pos.z > kSignalSouthZ && ego.pos.x > WorldEngine::kStopLineX - kSignalBackWinM &&
       ego.pos.x < WorldEngine::kStopLineX + kSignalMarginM);
    if (sirenYield) {
      cost += (c == 1) ? 35.0f : 0.0f;
    } else if (curLane == 0 && c == 1) {
      cost += p.rightLaneSwitchCost;
    } else if (curLane == 1) {
      const float returnCost = lane0VehicleNearby ? p.leftLaneReturnHoldCost : 0.0f;
      const float stayCost = lane0VehicleNearby ? 0.0f : p.leftLaneStayCost;
      cost += (c == 0) ? returnCost : stayCost;
    }
    if (!sirenYield && (redOrYellow || sigLockC || atStopSign) && c != curLane) {
      cost += p.intersectionLaneLockCost;
    }
        if (!sirenYield && std::abs(currentLat) < p.dividerBandM) {
            if (latHeading > p.headingCommitThresh && c == 0) cost += p.headingCommitCost;
            if (latHeading < -p.headingCommitThresh && c == 1) cost += p.headingCommitCost;
        }
        if (c != curLane) {
            for (size_t i = 0; i < perc.tracks.size(); ++i) {
                const auto& tr = perc.tracks[i];
                if (tr.semantic != SemanticClass::Vehicle || std::abs(trRoadLat[i]) > kOnRoadMaxLatM) continue;
                const float sCenter = sE * (tr.worldPos.x - egoObbCx) + cE * (tr.worldPos.z - egoObbCz);
                const float trAlong = sE * tr.worldVel.x + cE * tr.worldVel.z;
                const float rearReq = ego.hz + tr.halfExtents.z + p.blindSpotRearGapM + std::max(0.0f, trAlong - ego.speed) * p.blindSpotClosingTimeS;
                const float fwdReq = ego.hz + tr.halfExtents.z + p.blindSpotFwdGapM + std::max(0.0f, ego.speed - trAlong) * p.blindSpotClosingTimeS;
                if (std::abs(trRoadLat[i] - candOffsets[c]) < (ego.hx + tr.halfExtents.x + p.blindSpotLatPadM) &&
                    sCenter > -rearReq && sCenter < fwdReq) {
                    obsCost += p.blindSpotBlockCost;
                }
            }
            const float tgtLatRel = candOffsets[c] - currentLat;
            if (spatial::hasBlindSpotVehicleObstacle(
                  perc, ego, egoObbCx, egoObbCz, tgtLatRel,
                  kBlindVoxMinX, kBlindVoxMaxX, kBlindVoxLatM,
                  kVoxelMaxHeightM, p.voxelMinConf)) {
              obsCost += p.blindSpotBlockCost * 0.5f;
            }
        }

        int voxHits = 0;
        for (int s = 1; s < trajSteps; ++s) {
            const float distAlong = (static_cast<float>(s) / static_cast<float>(trajSteps - 1)) * lookaheadDist;
            if (distAlong > stopHorizonM) break;
            const float tPred = distAlong / std::max(4.0f, std::abs(ego.speed));
            const Vec3& wp = cmd.candidateTrajectories[c][s];
            const Vec3 seg = wp - cmd.candidateTrajectories[c][s - 1];
            const float segL = std::max(1e-4f, std::hypot(seg.x, seg.z));
            const Vec3 wpTan{seg.x / segL, 0.0f, seg.z / segL};
            const Vec3 wpObb = wp + wpTan * ego.centerOffsetForward, wpFront = wp + wpTan * (ego.centerOffsetForward + ego.hz * 0.85f);
            if (distAlong <= kVoxelMaxDistM) {
                spatial::forEachRoadObstacle(
                  world, perc, p.voxelMinConf, kVoxelMaxHeightM, 2u,
                  [&](const spatial::RoadObstacleSample& obs) {
                    if (perc.activeVoxels.empty() &&
                        obs.sem != SemanticClass::Static) {
                      return;
                    }
                    const float r =
                      ((obs.sem == SemanticClass::Pedestrian) ? kVoxelPedRadM : kVoxelVehRadM) +
                      obs.radiusPadM;
                    const float tClamped = std::min(1.5f, tPred);
                    const float oxP = obs.wx + obs.vx * tClamped;
                    const float ozP = obs.wz + obs.vz * tClamped;
                    const float d = std::min(
                      std::hypot(wpObb.x - oxP, wpObb.z - ozP),
                      std::hypot(wpFront.x - oxP, wpFront.z - ozP));
                    if (d < r) {
                      ++voxHits;
                      voxCost += (r - d) * kVoxelCostGain;
                      candLeadGap[c] = std::min(candLeadGap[c], distAlong);
                    }
                  });
            }
            for (size_t i = 0; i < perc.tracks.size(); ++i) {
                const auto& tr = perc.tracks[i];
                if (tr.semantic == SemanticClass::Static || tr.semantic == SemanticClass::SignalSign) continue;
                if (tr.semantic == SemanticClass::Vehicle && std::abs(trRoadLat[i]) > kOnRoadMaxLatM) continue;
                if (tr.semantic == SemanticClass::Vehicle && std::hypot(tr.worldVel.x, tr.worldVel.z) < kStaticMaxVelMs) {
                    const float sFwd = sE * (tr.worldPos.x - ego.pos.x) + cE * (tr.worldPos.z - ego.pos.z);
                    if (sFwd > kStaticMinFwdM && sFwd < kStaticMaxFwdM && std::abs(trRoadLat[i] - candOffsets[c]) < kStaticLatM) {
                        staticBlocked[c] = true;
                    }
                }
                const float tp = std::min(1.8f, tPred), px = tr.worldPos.x + tr.worldVel.x * tp, pz = tr.worldPos.z + tr.worldVel.z * tp;
                float d = std::min(std::hypot(wpObb.x - px, wpObb.z - pz), std::hypot(wpFront.x - px, wpFront.z - pz));
                if (tr.semantic == SemanticClass::Vehicle) {
                    const float hzOff = tr.halfExtents.z * p.obbHullSampleScale, sxT = std::sin(tr.yaw), czT = std::cos(tr.yaw);
                    for (const float sgn : {-1.0f, 1.0f}) {
                        const float hxP = px + sxT * hzOff * sgn, hzP = pz + czT * hzOff * sgn;
                        d = std::min({d, std::hypot(wpObb.x - hxP, wpObb.z - hzP), std::hypot(wpFront.x - hxP, wpFront.z - hzP)});
                    }
                }
                const float baseR = (tr.semantic == SemanticClass::Pedestrian)
                    ? kTrackPedRadM : (ego.hx + tr.halfExtents.x + p.vehClearancePadM);
                float yawUncPad = kZeroHalfExtentM;
                if (tr.semantic == SemanticClass::Vehicle) {
                    const float sigForPad = safeHighEntropySigmaRad(tr.yawSigmaRad);
                    const float dYaw = headingUncertaintyAngleRad(
                        sigForPad, kAutoregYawPadSigScale, kAutoregYawPadMaxAngleRad);
                    yawUncPad = clampf(
                        kAutoregYawPadLenFrac * tr.halfExtents.z * std::sin(dYaw),
                        kZeroHalfExtentM, kAutoregYawPadMaxM);
                }
                const float r = baseR +
                    clampf(tr.posSigmaM * kPosSigmaPadScale, kZeroHalfExtentM, kPosSigmaPadMaxM) +
                    yawUncPad;
                if (d < r) {
                    obsCost += (r - d) * ((tr.semantic == SemanticClass::Pedestrian) ? kTrackPedCostGain : kTrackVehCostGain);
                    const float bumGap = std::max(0.0f, distAlong - ((tr.semantic == SemanticClass::Vehicle) ? tr.halfExtents.z : 0.0f));
                    candLeadGap[c] = std::min(candLeadGap[c], bumGap);
                }
            }
        }
        if (voxHits >= 2) obsCost += std::min(voxCost, kVoxelMaxCost);
        cost += obsCost;
        cmd.candidateBlocked[c] = (obsCost > kCandBlockedThresh);
        if (cost < bestScore) { bestScore = cost; bestIdx = c; }
    }
  cmd.bestCandIdx = bestIdx;
  const auto& chosenTraj = cmd.candidateTrajectories[bestIdx];
  cmd.optimalTrajectory.assign(chosenTraj.begin(), chosenTraj.end());
  const float excessSigma = std::max(0.0f, perc.forwardEpistemicSigma - kSigmaBase);
  const float rssDist = cfg.rssDBufferM + cfg.rssUncertaintyBufferGain * excessSigma +
                        std::max(0.0f, ego.speed) * cfg.rssTReactSec + (ego.speed * ego.speed) / (2.0f * cfg.rssABrakeMs2);
  cmd.rssSafeDist = rssDist;

  thread_local std::vector<Vec3> corrPts;
  thread_local std::vector<float> corrArc;
  corrPts.reserve(kScratchReserveCap);
  corrArc.reserve(kScratchReserveCap);
  const float corrLen = std::max(kCorridorMinM, rssDist + kCorridorExtraLenM);
  if (cfg.driveMode == "manual") {
    rss::buildRssCorridorPoints(ego, centerline, totalLoopLen, loopU,
                                lookaheadDist, currentLat, candOffsets[bestIdx],
                                cfg.wheelbaseM, true, corrLen, corrPts,
                                corrArc);
  } else {
    float bumpU = std::fmod(loopU + bumperFwd / totalLoopLen, 1.0f);
    if (bumpU < 0.0f) bumpU += 1.0f;
    const Vec3 bTan = centerline.getTangentAt(bumpU);
    const float bLat = (Vec3{frontBumperX, 0.0f, frontBumperZ} -
                        centerline.getPointAt(bumpU))
                         .dot({bTan.z, 0.0f, -bTan.x});
    float dummyK = 0.0f;
    rolloutMiddleOfLane(ego, centerline, bumpU, bLat, candOffsets[bestIdx],
                        kCorridorSteps, corrLen, corrPts, dummyK, p);
    corrPts[0] = {frontBumperX, kCorridorGroundYM, frontBumperZ};
    corrArc.resize(corrPts.size(), 0.0f);
    for (size_t i = 1; i < corrPts.size(); ++i) {
      corrPts[i].y = kCorridorGroundYM;
      corrArc[i] = corrArc[i - 1] + std::hypot(corrPts[i].x - corrPts[i - 1].x,
                                               corrPts[i].z - corrPts[i - 1].z);
    }
  }
  const float safeKappa = std::max(candKappa[bestIdx], kMinKappaFloor);
  const float curveCap =
    std::max(p.minCurveSpeedMs, std::sqrt(p.maxLatAccelMs2 / safeKappa));
  const float sigmaScale =
    clampf(1.0f - kSigmaCruiseGain * excessSigma, kMinSigmaSpeedScale, 1.0f);
  const float cruiseSpd =
    std::min(cfg.targetCruiseSpeedMs * sigmaScale, curveCap) *
    candSpeedScale[bestIdx] * sota::guidedSpeedScale(cfg, perc);
  const bool activelyCrossing =
    (bestIdx != curLane) ||
    (std::abs(std::abs(currentLat) - p.laneCenterAbsM) > p.crossingDevThreshM);
  const SafetyEvalNoAllocOutput safe = evaluateAutoregSafetyNoAlloc(
    world,
    {cfg, ego, perc, corrPts, corrArc, rssDist, candLeadGap[bestIdx], sirenYield,
     staticBlocked[0] && staticBlocked[1], &cmd.optimalTrajectory, &roadGaussians},
    activelyCrossing ? "LANE_CHANGE_OVERTAKE" : "CRUISING", cruiseSpd);

  cmd.gear = safe.gear;
  cmd.minObstacleDist = safe.minForwardObsDist;
  cmd.aebActive = cfg.aebEnabled && safe.aebTriggered;
  const char* finalBeh = cmd.aebActive
    ? (safe.forwardRedundancyLost ? "SENSOR_SOILED_MRM" : "AEB_EMERGENCY_BRAKE")
    : (ego.collisionHoldTimer > 0.0f
         ? "COLLISION_CONTACT"
         : (cfg.driveMode == "manual" ? "MANUAL_DRIVE" : safe.behavior));
  safety::assignBehaviorString(cmd.behaviorState, finalBeh);
  cmd.targetSpeed = cmd.aebActive ? 0.0f : safe.desiredSpeed;
  rss::resamplePolyline(corrPts, corrArc,
                        std::max(1.2f, std::min(rssDist, safe.minForwardObsDist + 0.5f)),
                        17, cmd.rssCarpetPoints);
  cmd.rssCarpetHalfWidth = ego.hx + 0.12f + clampf(excessSigma * 0.25f, 0.0f, 0.40f);
}

} // namespace cybercab::v15
