#include "planning/QuinticRssSafety.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include "planning/RssCorridor.hpp"
#include "planning/SafetyCommon.hpp"
#include "planning/sota/WorldModelGuidance.hpp"
#include <algorithm>
#include <cmath>

namespace cybercab::planning {

void QuinticRssSafety::evaluate(WorldEngine& world, const QuinticSafetyInput& in,
                                std::vector<Vec3>& corridorScratch,
                                std::vector<float>& corridorArcScratch,
                                PlannerCommand& cmd) {
  const SimConfig& cfg = in.cfg;
  const EgoState& ego = in.ego;
  const PerceptionFrameOutput& perc = in.perc;
  const float rssDist = cfg.rssDBufferM + cfg.rssUncertaintyBufferGain * in.excessSigma +
                        ego.speed * cfg.rssTReactSec +
                        (ego.speed * ego.speed) / (2.0f * cfg.rssABrakeMs2);
  cmd.rssSafeDist = rssDist;

  const float curveCap = std::max(3.6f, std::sqrt(3.2f / std::max(in.maxRoadKappa, 1e-4f)));
  float desiredSpeed = std::min(cfg.targetCruiseSpeedMs, curveCap) *
                       clampf(1.0f - 0.38f * in.excessSigma, 0.55f, 1.0f) *
                       sota::guidedSpeedScale(cfg, perc);
  if (in.degradedSoilCaution) desiredSpeed = std::min(desiredSpeed, cfg.targetCruiseSpeedMs * 0.78f);
  const char* behavior =
    (std::abs(in.bestTargetOffset - 1.9f) < 0.6f) ? "LANE_CHANGE_OVERTAKE" : "CRUISING";
  float minForwardObsDist = 45.0f;
  bool aebTriggered = false;
  if (in.forwardRedundancyLost) {
    desiredSpeed = 0.0f;
    behavior = "SENSOR_SOILED_MRM";
    if (ego.speed > 3.5f) aebTriggered = true;
  }

  const float sinEgo = std::sin(ego.yaw), cosEgo = std::cos(ego.yaw);
  const float bumperFwd = ego.hz + ego.centerOffsetForward;
  const float frontBumperX = ego.pos.x + sinEgo * bumperFwd;
  rss::buildRssCorridorPoints(
    ego, in.centerline, in.totalLoopLen, in.loopU, in.lookaheadDist,
    in.currentLat, in.bestTargetOffset, cfg.wheelbaseM,
    cfg.driveMode == "manual", std::max(32.0f, rssDist + 4.0f),
    corridorScratch, corridorArcScratch);

  for (const auto& tr : perc.tracks) {
    if (tr.semantic == SemanticClass::SignalSign || tr.semantic == SemanticClass::Curb ||
        tr.semantic == SemanticClass::Static || tr.semantic == SemanticClass::Overhang) {
      continue;
    }
    float sTr = 0.0f, dLatTr = 0.0f, tX = sinEgo, tZ = cosEgo;
    rss::projectOntoPolyline(corridorScratch, corridorArcScratch,
                             tr.worldPos.x, tr.worldPos.z, sTr, dLatTr, tX, tZ);
    const float sxTr = std::sin(tr.yaw), czTr = std::cos(tr.yaw);
    const bool isVeh = (tr.semantic == SemanticClass::Vehicle);
    const float longProj = isVeh
      ? (std::abs(sxTr * tX + czTr * tZ) * tr.halfExtents.z +
         std::abs(czTr * tX - sxTr * tZ) * tr.halfExtents.x)
      : 0.0f;
    const float latProj = isVeh
      ? (std::abs(-sxTr * tZ + czTr * tX) * tr.halfExtents.z +
         std::abs(czTr * tZ + sxTr * tX) * tr.halfExtents.x)
      : 0.0f;
    const float fwdDist = sTr - longProj;
    const float vAlong = safety::signedLongitudinalSpeed(tr.worldVel, tX, tZ);
    const float trSpd = std::hypot(tr.worldVel.x, tr.worldVel.z);
    float sFut = sTr, dLatFut = dLatTr, ftX = tX, ftZ = tZ;
    if (trSpd > 0.25f) {
      rss::projectOntoPolyline(corridorScratch, corridorArcScratch,
                               tr.worldPos.x + tr.worldVel.x * 1.50f,
                               tr.worldPos.z + tr.worldVel.z * 1.50f, sFut, dLatFut, ftX, ftZ);
    }
    const bool isPed = (tr.semantic == SemanticClass::Pedestrian);
    const float crossSin = std::abs(-sxTr * tZ + czTr * tX);
    const float latLimNow = isPed
      ? ((fwdDist < 12.0f) ? 1.72f : 1.55f)
      : ((crossSin > 0.65f) ? (ego.hx + latProj + 0.25f)
                            : (1.35f + clampf(latProj - 0.90f, 0.0f, 0.45f)));
    const float latLimFut = isPed
      ? 1.60f
      : ((crossSin > 0.65f) ? (ego.hx + latProj + 0.20f)
                            : (1.30f + clampf(latProj - 0.90f, 0.0f, 0.45f)));
    const bool approaching =
      (dLatFut < latLimFut && dLatFut < dLatTr - 0.08f && trSpd > 0.25f);
    if (fwdDist > -0.6f && fwdDist < 30.0f && (dLatTr < latLimNow || approaching)) {
      minForwardObsDist = std::min(minForwardObsDist, std::max(0.0f, fwdDist));
      if (isPed) {
        behavior = "YIELDING_PEDESTRIAN";
        desiredSpeed = (fwdDist <= rssDist + 1.5f) ? 0.0f
          : std::min(desiredSpeed, std::sqrt(5.0f * (fwdDist - rssDist)));
        if (fwdDist <= rssDist * 0.85f && ego.speed > 0.4f) aebTriggered = true;
      } else if (fwdDist <= rssDist) {
        const float latDist = std::max(
          0.0f, dLatTr - clampf(latProj - 0.90f, 0.0f, 0.45f));
        if (in.bestLeadGap < 12.0f || latDist < 1.25f || crossSin > 0.65f) {
          desiredSpeed = 0.0f;
          behavior = "FOLLOWING_LEAD";
          if ((fwdDist < rssDist * 0.72f && ego.speed > vAlong + 1.2f) ||
              (fwdDist < 1.85f && ego.speed > 0.15f)) {
            aebTriggered = true;
          }
        }
      } else if (in.bestLeadGap < 18.0f) {
        behavior = "FOLLOWING_LEAD";
        desiredSpeed = std::min(desiredSpeed, std::max(0.0f, vAlong) + (fwdDist - rssDist) * 0.45f);
      }
    }
  }

  const float maxVoxCorrRadSq = (rssDist + 10.0f) * (rssDist + 10.0f);
  spatial::forEachRoadObstacle(
    world, perc, 0.52f, 2.1f, 1u,
    [&](const spatial::RoadObstacleSample& obs) {
      if (obs.sem == SemanticClass::Static && !perc.activeVoxels.empty() &&
          in.bestLeadGap >= 12.0f) {
        return;
      }
      const float vdx = obs.wx - ego.pos.x, vdz = obs.wz - ego.pos.z;
      if (vdx * vdx + vdz * vdz > maxVoxCorrRadSq) return;
      float fwd = 0.0f, lat = 0.0f, vtX = sinEgo, vtZ = cosEgo;
      rss::projectOntoPolyline(corridorScratch, corridorArcScratch,
                               obs.wx, obs.wz, fwd, lat, vtX, vtZ);
      const float corr =
        ((obs.sem == SemanticClass::Pedestrian) ? 1.50f : 1.25f) + obs.radiusPadM;
      if (fwd > -0.15f && fwd < rssDist + 4.0f && lat < corr) {
        minForwardObsDist = std::min(minForwardObsDist, std::max(0.0f, fwd));
        if (fwd <= rssDist * 0.88f) {
          desiredSpeed = 0.0f;
          behavior = (obs.sem == SemanticClass::Pedestrian)
            ? "YIELDING_PEDESTRIAN" : "FOLLOWING_LEAD";
          if (ego.speed > 0.15f) aebTriggered = true;
        } else if (fwd <= rssDist + 1.5f) {
          desiredSpeed = std::min(desiredSpeed, 2.5f);
        }
      }
    });

  const int egoLane = (in.currentLat >= 0.0f) ? 1 : 0;
  const SignalPhase laneSig = world.signalPhaseForLane(egoLane);
  const float distToStopBar = WorldEngine::kStopLineX - frontBumperX;
  if (ego.pos.z > 36.0f && distToStopBar > -0.5f &&
      ego.pos.x > WorldEngine::kStopLineX - 36.0f &&
      (laneSig == SignalPhase::Red || laneSig == SignalPhase::Yellow)) {
    minForwardObsDist = std::min(minForwardObsDist, std::max(0.0f, distToStopBar));
    behavior = "RED_LIGHT_HOLD";
    desiredSpeed = (distToStopBar <= 2.4f) ? 0.0f
      : std::min(desiredSpeed, std::sqrt(4.8f * std::max(0.0f, distToStopBar - 1.5f)));
  }

  EgoState& mutEgo = world.mutableEgo();
  if (mutEgo.passedStopSignCooldown > 0.0f) mutEgo.passedStopSignCooldown -= 1.0f / cfg.controlHz;
  if (ego.pos.z < -36.0f && ego.pos.x > 13.0f && ego.pos.x < 40.0f &&
      mutEgo.passedStopSignCooldown <= 0.0f) {
    const float distToSign = frontBumperX - 14.5f;
    minForwardObsDist = std::min(minForwardObsDist, std::max(0.0f, distToSign));
    behavior = "STOP_SIGN_HOLD";
    if (distToSign <= 2.2f && ego.speed < 0.35f) {
      mutEgo.stopSignHoldTimer += 1.0f / cfg.controlHz;
      desiredSpeed = 0.0f;
      if (mutEgo.stopSignHoldTimer >= 1.2f) {
        mutEgo.stopSignHoldTimer = 0.0f; mutEgo.passedStopSignCooldown = 8.0f;
      }
    } else {
      desiredSpeed = std::min(desiredSpeed, (distToSign < 1.5f) ? 0.0f
        : std::sqrt(4.4f * std::max(0.0f, distToSign - 1.0f)));
    }
  }
  cmd.gear = 1; cmd.minObstacleDist = minForwardObsDist;
  cmd.aebActive = cfg.aebEnabled && aebTriggered;
  if (in.forwardRedundancyLost) { behavior = "SENSOR_SOILED_MRM"; desiredSpeed = 0.0f; }
  else if (cmd.aebActive) { behavior = "AEB_EMERGENCY_BRAKE"; desiredSpeed = 0.0f; }
  else if (ego.collisionHoldTimer > 0.0f) { behavior = "COLLISION_CONTACT"; }
  else if (cfg.driveMode == "manual") { behavior = "MANUAL_DRIVE"; }
  cmd.targetSpeed = desiredSpeed;
  safety::assignBehaviorString(cmd.behaviorState, behavior);
  rss::resamplePolyline(
    corridorScratch, corridorArcScratch,
    std::max(1.2f, std::min(rssDist, minForwardObsDist + 0.5f)), 17, cmd.rssCarpetPoints);
  cmd.rssCarpetHalfWidth = ego.hx + 0.12f + clampf(in.excessSigma * 0.25f, 0.0f, 0.40f);
}

}  // namespace cybercab::planning
