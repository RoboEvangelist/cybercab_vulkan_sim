#include "planning/pipeline/QuinticRssPolicy.hpp"
#include "perception/HeadingMath.hpp"
#include "planning/QuinticRssSafety.hpp"
#include "planning/SafetyCommon.hpp"
#include "planning/sota/WorldModelGuidance.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace cybercab::planning {
namespace {

constexpr float kPolicyYawFanScale = 0.35f;
constexpr float kPolicyYawFanMaxRad = 0.45f;
constexpr float kPolicyMinYawFanRad = 0.05f;
constexpr float kPolicyVehHullMaxHalfLenM = 2.9f;
constexpr float kPolicyVehHullSampleFrac = 0.60f;
constexpr float kNegSampleSign = -1.0f;
constexpr float kPosSampleSign = 1.0f;

float quinticLateralOffset(float d0, float d1, float tNorm) {
  const float t = clampf(tNorm, 0.0f, 1.0f);
  const float poly = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
  return d0 + (d1 - d0) * poly;
}

}  // namespace

void QuinticRssPolicy::init(const SimConfig& cfg) {
  corridorScratch_.reserve(40u);
  corridorArcScratch_.reserve(40u);
  candObsScratch_.reserve(256u);
  const size_t nPts = static_cast<size_t>(std::max(8, cfg.trajSteps));
  candCenterScratch_.reserve(nPts);
  candLeftScratch_.reserve(nPts);
}

void QuinticRssPolicy::reset() {
  corridorScratch_.clear();
  corridorArcScratch_.clear();
  candCenterScratch_.clear();
  candLeftScratch_.clear();
  candObsScratch_.clear();
}

void QuinticRssPolicy::plan(const SimConfig& cfg, WorldEngine& world,
                            const PerceptionFrameOutput& perc,
                            PlannerCommand& cmd) {
  const EgoState& ego = world.ego();
  const auto& centerline = world.centerline();
  const float totalLoopLen = centerline.getLength();
  float loopU = 0.0f;
  const float currentLat = safety::roadLateralOffsetM(world, ego.pos, &loopU);

  const float candidateOffsets[9] = {-2.5f, -1.9f, -1.3f, -0.6f, 0.0f, 0.6f, 1.3f, 1.9f, 2.5f};
  const int numCand = std::min(9, cfg.numPlannerCandidates);
  const int trajSteps = cfg.trajSteps;
  const float lookaheadDist = std::max(18.0f, ego.speed * 2.5f + 8.0f);

  float bestScore = std::numeric_limits<float>::infinity();
  int bestCandIdx = 1;
  float bestLeadGap = std::numeric_limits<float>::infinity();
  float bestTargetOffset = -1.9f;

  cmd.candidateTrajectories.resize(static_cast<size_t>(numCand));
  cmd.candidateBlocked.assign(static_cast<size_t>(numCand), false);

  candCenterScratch_.resize(static_cast<size_t>(trajSteps));
  candLeftScratch_.resize(static_cast<size_t>(trajSteps));
  for (int s = 0; s < trajSteps; ++s) {
    const float frac = static_cast<float>(s) / static_cast<float>(trajSteps - 1);
    const float distAlong = frac * lookaheadDist;
    float u = std::fmod(loopU + distAlong / totalLoopLen, 1.0f);
    if (u < 0.0f) u += 1.0f;
    candCenterScratch_[static_cast<size_t>(s)] = centerline.getPointAt(u);
    const Vec3 tan = centerline.getTangentAt(u);
    candLeftScratch_[static_cast<size_t>(s)] = {tan.z, 0.0f, -tan.x};
  }

  float maxRoadKappa = 0.0f;
  const float segDs = lookaheadDist / static_cast<float>(std::max(1, trajSteps - 1));
  for (int s = 1; s + 1 < trajSteps; ++s) {
    const Vec3 t0 = candCenterScratch_[static_cast<size_t>(s)] - candCenterScratch_[static_cast<size_t>(s - 1)];
    const Vec3 t1 = candCenterScratch_[static_cast<size_t>(s + 1)] - candCenterScratch_[static_cast<size_t>(s)];
    const float dYaw = std::abs(wrapAngle(std::atan2(t1.x, t1.z) - std::atan2(t0.x, t0.z)));
    maxRoadKappa = std::max(maxRoadKappa, dYaw / std::max(0.5f, segDs));
  }
  const int blindedFwdCams = safety::countSoiledForwardCameras(perc.soilCameras);
  const bool forwardRedundancyLost = (blindedFwdCams >= safety::kNumForwardCameras);
  const bool degradedSoilCaution =
    (blindedFwdCams == 2) && safety::isCameraBlinded(perc.soilCameras[5]);

  candObsScratch_.clear();
  const float candMaxRadSq = (lookaheadDist + 10.0f) * (lookaheadDist + 10.0f);
  spatial::forEachRoadObstacle(
    world, perc, 0.35f, 2.2f, 2u,
    [&](const spatial::RoadObstacleSample& obs) {
      const float dx = obs.wx - ego.pos.x;
      const float dz = obs.wz - ego.pos.z;
      if (dx * dx + dz * dz <= candMaxRadSq) candObsScratch_.push_back(obs);
    });

  for (int c = 0; c < numCand; ++c) {
    const float targetLat = candidateOffsets[c];
    auto& pts = cmd.candidateTrajectories[static_cast<size_t>(c)];
    pts.resize(static_cast<size_t>(trajSteps));
    float collisionCost = 0.0f;
    float minLeadDist = std::numeric_limits<float>::infinity();

    for (int s = 0; s < trajSteps; ++s) {
      const float frac = static_cast<float>(s) / static_cast<float>(trajSteps - 1);
      const float distAlong = frac * lookaheadDist;
      const float lat = quinticLateralOffset(currentLat, targetLat, std::min(1.0f, frac * 1.35f));
      Vec3 wp = candCenterScratch_[static_cast<size_t>(s)] + candLeftScratch_[static_cast<size_t>(s)] * lat;
      wp.y = 0.12f;
      pts[static_cast<size_t>(s)] = wp;

      if (s > 1) {
        const float tPred = distAlong / std::max(4.0f, ego.speed);
        for (const auto& obs : candObsScratch_) {
          const float predOx = obs.wx + obs.vx * std::min(1.8f, tPred);
          const float predOz = obs.wz + obs.vz * std::min(1.8f, tPred);
          const float dObs = std::hypot(wp.x - predOx, wp.z - predOz);
          const float safeRadius =
            ((obs.sem == SemanticClass::Pedestrian) ? 2.1f : 1.55f) +
            obs.radiusPadM + clampf(obs.sigma * 0.35f, 0.0f, 0.7f);
          if (dObs < safeRadius) {
            collisionCost += (safeRadius - dObs) * ((obs.sem == SemanticClass::Pedestrian) ? 650.0f : 340.0f);
            minLeadDist = std::min(minLeadDist, distAlong);
          }
        }
        for (const auto& tr : perc.tracks) {
          const float predTx = tr.worldPos.x + tr.worldVel.x * std::min(2.0f, tPred);
          const float predTz = tr.worldPos.z + tr.worldVel.z * std::min(2.0f, tPred);
          float dObs = std::hypot(wp.x - predTx, wp.z - predTz);
          if (tr.semantic == SemanticClass::Vehicle) {
            const float hzSample =
              std::min(tr.halfExtents.z, kPolicyVehHullMaxHalfLenM) * kPolicyVehHullSampleFrac;
            const float dYaw = headingUncertaintyAngleRad(
              tr.yawSigmaRad, kPolicyYawFanScale, kPolicyYawFanMaxRad);
            const float yawOffsets[kYawFanTripleSample] = {kZeroAngleRad, -dYaw, dYaw};
            const int nYaw =
              (dYaw > kPolicyMinYawFanRad) ? kYawFanTripleSample : kYawFanSingleSample;
            for (int yi = kZeroIndex; yi < nYaw; ++yi) {
              const float psi = tr.yaw + yawOffsets[yi];
              const float sx = std::sin(psi);
              const float cz = std::cos(psi);
              for (const float sign : {kNegSampleSign, kPosSampleSign}) {
                dObs = std::min(dObs, std::hypot(wp.x - (predTx + sx * hzSample * sign),
                                                 wp.z - (predTz + cz * hzSample * sign)));
              }
            }
          }
          const float safeRadius = ((tr.semantic == SemanticClass::Pedestrian) ? 2.15f : 1.75f) +
                                   clampf(tr.posSigmaM * 0.25f, 0.0f, 0.8f);
          if (dObs < safeRadius) {
            collisionCost += (safeRadius - dObs) * ((tr.semantic == SemanticClass::Pedestrian) ? 700.0f : 380.0f);
            minLeadDist = std::min(minLeadDist, distAlong);
          }
        }
      }
    }

    const float distToLane0 = std::abs(targetLat - (-1.9f));
    const float distToLane1 = std::abs(targetLat - 1.9f);
    const float laneCenterPenalty = std::min(distToLane0, distToLane1) * 14.0f + ((distToLane1 < 0.3f) ? 6.0f : 0.0f);
    const float lateralChangePenalty = std::abs(targetLat - currentLat) * 2.5f;
    const float soilOvertakePenalty =
      (degradedSoilCaution && currentLat < 0.0f && targetLat > 0.3f) ? 28.0f : 0.0f;
    const float wmGuide = sota::candidateGuidanceCost(
      cfg, perc, targetLat, (targetLat >= 0.0f) ? 1 : 0, (currentLat >= 0.0f) ? 1 : 0, false);
    const float totalCost =
      collisionCost + laneCenterPenalty + lateralChangePenalty + soilOvertakePenalty + wmGuide;
    cmd.candidateBlocked[static_cast<size_t>(c)] = (collisionCost > 40.0f);
    if (totalCost < bestScore) {
      bestScore = totalCost;
      bestCandIdx = c;
      bestLeadGap = minLeadDist;
      bestTargetOffset = targetLat;
    }
  }

  cmd.bestCandIdx = bestCandIdx;
  const auto& chosenTraj = cmd.candidateTrajectories[static_cast<size_t>(bestCandIdx)];
  cmd.optimalTrajectory.assign(chosenTraj.begin(), chosenTraj.end());
  const float excessSigma = std::max(0.0f, perc.forwardEpistemicSigma - 0.22f);

  QuinticRssSafety::evaluate(
    world,
    {cfg, ego, perc, centerline, totalLoopLen, loopU, lookaheadDist,
     currentLat, bestTargetOffset, bestLeadGap, maxRoadKappa, excessSigma,
     forwardRedundancyLost, degradedSoilCaution},
    corridorScratch_, corridorArcScratch_, cmd);
}

}  // namespace cybercab::planning
