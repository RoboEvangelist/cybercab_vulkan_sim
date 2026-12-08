#include "planning/TrajectoryPlanner.hpp"
#include "planning/QuinticRssSafety.hpp"
#include "planning/RssCorridor.hpp"
#include "planning/SafetyCommon.hpp"
#include "planning/sota/WorldModelGuidance.hpp"
#include "planning/v15/AutoregressivePolicy.hpp"
#include "planning/v15/StaticVoxelGuard.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace cybercab {

TrajectoryPlanner::TrajectoryPlanner(const SimConfig& cfg) : cfg_(cfg) {
    corridorScratch_.reserve(40);
    corridorArcScratch_.reserve(40);
    candObsScratch_.reserve(256);
}

void TrajectoryPlanner::buildRssCorridor(const EgoState& ego, const ClosedCatmullRomCurve3& centerline,
                                         float loopLen, float loopU, float lookaheadDist,
                                         float currentLat, float targetLat, float maxLen) const {
    rss::buildRssCorridorPoints(ego, centerline, loopLen, loopU, lookaheadDist,
                                currentLat, targetLat, cfg_.wheelbaseM,
                                cfg_.driveMode == "manual", maxLen,
                                corridorScratch_, corridorArcScratch_);
}

float TrajectoryPlanner::quinticLateralOffset(float d0, float d1, float tNorm) {
    const float t = clampf(tNorm, 0.0f, 1.0f);
    const float poly = t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
    return d0 + (d1 - d0) * poly;
}

void TrajectoryPlanner::plan(WorldEngine& world, const PerceptionFrameOutput& perc, PlannerCommand& cmd) const {
    if (cfg_.isV15()) {
        v15::AutoregressivePolicy::plan(cfg_, world, perc, cmd);
        return;
    }
  const EgoState& ego = world.ego();
  const auto& centerline = world.centerline();
  const float totalLoopLen = centerline.getLength();
  float loopU = 0.0f;
  const float currentLat = safety::roadLateralOffsetM(world, ego.pos, &loopU);

    const float candidateOffsets[9] = {-2.5f, -1.9f, -1.3f, -0.6f, 0.0f, 0.6f, 1.3f, 1.9f, 2.5f};
    const int numCand = std::min(9, cfg_.numPlannerCandidates);
    const int trajSteps = cfg_.trajSteps;
    const float lookaheadDist = std::max(18.0f, ego.speed * 2.5f + 8.0f);

    float bestScore = std::numeric_limits<float>::infinity();
    int bestCandIdx = 1;
    float bestLeadGap = std::numeric_limits<float>::infinity();
    float bestTargetOffset = -1.9f;

    cmd.candidateTrajectories.resize(static_cast<size_t>(numCand));
    cmd.candidateBlocked.assign(static_cast<size_t>(numCand), false);

    // Precompute shared centerline samples and coarse obstacle voxel slice once across all candidates.
    candCenterScratch_.resize(static_cast<size_t>(trajSteps));
    candLeftScratch_.resize(static_cast<size_t>(trajSteps));
    for (int s = 0; s < trajSteps; ++s) {
        const float frac = static_cast<float>(s) / static_cast<float>(trajSteps - 1);
        const float distAlong = frac * lookaheadDist;
        float u = std::fmod(loopU + distAlong / totalLoopLen, 1.0f);
        if (u < 0.0f) u += 1.0f;
        candCenterScratch_[s] = centerline.getPointAt(u);
        const Vec3 tan = centerline.getTangentAt(u);
        candLeftScratch_[s] = {tan.z, 0.0f, -tan.x};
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
        if (dx * dx + dz * dz <= candMaxRadSq) {
          candObsScratch_.push_back(obs);
        }
      });

    for (int c = 0; c < numCand; ++c) {
        const float targetLat = candidateOffsets[c];
        auto& pts = cmd.candidateTrajectories[c];
        pts.resize(static_cast<size_t>(trajSteps));
        float collisionCost = 0.0f;
        float minLeadDist = std::numeric_limits<float>::infinity();

        for (int s = 0; s < trajSteps; ++s) {
            const float frac = static_cast<float>(s) / static_cast<float>(trajSteps - 1);
            const float distAlong = frac * lookaheadDist;
            const float lat = quinticLateralOffset(currentLat, targetLat, std::min(1.0f, frac * 1.35f));
            Vec3 wp = candCenterScratch_[s] + candLeftScratch_[s] * lat;
            wp.y = 0.12f;
            pts[s] = wp;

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
                        const float hzSample = std::min(tr.halfExtents.z, 2.9f) * 0.60f;
                        const float sx = std::sin(tr.yaw), cz = std::cos(tr.yaw);
                        for (const float sign : {-1.0f, 1.0f}) {
                            dObs = std::min(dObs, std::hypot(wp.x - (predTx + sx * hzSample * sign),
                                                             wp.z - (predTz + cz * hzSample * sign)));
                        }
                    }
                    const float safeRadius = ((tr.semantic == SemanticClass::Pedestrian) ? 2.15f : 1.75f)
                                           + clampf(tr.posSigmaM * 0.25f, 0.0f, 0.8f);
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
            cfg_, perc, targetLat, (targetLat >= 0.0f) ? 1 : 0, (currentLat >= 0.0f) ? 1 : 0, false);
        const float totalCost =
          collisionCost + laneCenterPenalty + lateralChangePenalty + soilOvertakePenalty + wmGuide;
        cmd.candidateBlocked[c] = (collisionCost > 40.0f);
        if (totalCost < bestScore) {
            bestScore = totalCost;
            bestCandIdx = c;
            bestLeadGap = minLeadDist;
            bestTargetOffset = targetLat;
        }
    }

  cmd.bestCandIdx = bestCandIdx;
  const auto& chosenTraj = cmd.candidateTrajectories[bestCandIdx];
  cmd.optimalTrajectory.assign(chosenTraj.begin(), chosenTraj.end());

  // Uncertainty-aware Responsibility-Sensitive Safety (RSS) stopping envelope
  const float excessSigma = std::max(0.0f, perc.forwardEpistemicSigma - 0.22f);
  const planning::QuinticSafetyInput safetyIn{
    cfg_, ego, perc, centerline, totalLoopLen, loopU, lookaheadDist,
    currentLat, bestTargetOffset, bestLeadGap, maxRoadKappa, excessSigma,
    forwardRedundancyLost, degradedSoilCaution};
  planning::QuinticRssSafety::evaluate(
    world, safetyIn, corridorScratch_, corridorArcScratch_, cmd);
}

PlannerCommand TrajectoryPlanner::plan(WorldEngine& world, const PerceptionFrameOutput& perc) const {
    PlannerCommand cmd;
    plan(world, perc, cmd);
    return cmd;
}

} // namespace cybercab
