#include "perception/spatial/SpatialMetricsTracker.hpp"
#include "perception/spatial/SpatialContract.hpp"
#include <algorithm>
#include <cmath>

namespace cybercab::spatial {
namespace {

constexpr float kDefaultLaneCenterM = 1.90f;
constexpr float kGtObbPadM = 1.80f;

bool pointInsideObbXZ(const OBB& b, float wx, float wz, float pad) {
  const float c = std::cos(b.yaw);
  const float s = std::sin(b.yaw);
  const float dx = wx - b.cx;
  const float dz = wz - b.cz;
  const float lx = dx * c - dz * s;
  const float lz = dx * s + dz * c;
  return std::abs(lx) <= (b.hx + pad) && std::abs(lz) <= (b.hz + pad);
}

bool eqBehavior(const std::string& actual, const char* target) {
  return actual == target;
}

}  // namespace

SpatialMetricsTracker::SpatialMetricsTracker(size_t reserveFrames) {
  reserve(reserveFrames);
}

void SpatialMetricsTracker::reserve(size_t maxFrames) {
  wallSamplesMs_.reserve(maxFrames);
  gtDynScratch_.reserve(32u);
}

void SpatialMetricsTracker::reset() {
  wallSamplesMs_.clear();
  lastBackendId_ = "none";
  lastSoilId_ = "none"; lastFrontEndId_ = "none";
  lastDetectorId_ = "none"; lastTrackerId_ = "none";
  lastBevId_ = "none"; lastSpatialId_ = "none";
  lastWorldModelId_ = "none"; lastPlannerId_ = "none";
  stageRejectedOutputs_ = 0u; stageFmeaFallbacks_ = 0u;
  gpuSumMs_ = 0.0;
  occFlowGpuSumMs_ = 0.0;
  spatialCpuSumMs_ = 0.0;
  activeVoxelsSum_ = 0.0;
  gaussiansSum_ = 0.0;
  recallSum_ = 0.0;
  precisionSum_ = 0.0;
  rmseSum_ = 0.0;
  latJerkSum_ = 0.0;
  laneErrSum_ = 0.0;
  rssDistSum_ = 0.0;
  speedSumMs_ = 0.0;
  distTraveledM_ = 0.0;
  minClearanceM_ = 999.0;
  prevLatOffsetM_ = 0.0f;
  prevLatVelMs_ = 0.0f;
  prevLatAccelMs2_ = 0.0f;
  hasPrevLat_ = false;
  dynSpatialTotal_ = 0u;
  dynSpatialMatched_ = 0u;
  rejectedInvalid_ = 0u;
  steps_ = 0u;
  collisions_ = 0u;
  aebFrames_ = 0u;
  falseAebFrames_ = 0u;
  laneChangeFrames_ = 0u;
  yieldingFrames_ = 0u;
  followingFrames_ = 0u;
}

void SpatialMetricsTracker::recordFrame(const SpatialFrameSample& s) {
  if (!s.cfg || !s.world || !s.perc || !s.cmd) return;
  const PerceptionFrameOutput& perc = *s.perc;
  const PlannerCommand& cmd = *s.cmd;
  const EgoState& ego = s.world->ego();

  ++steps_;
  wallSamplesMs_.push_back(s.frameWallMs);
  if (perc.spatialBackend.active && perc.spatialBackend.backendId) {
    lastBackendId_ = perc.spatialBackend.backendId;
    lastSpatialId_ = perc.spatialBackend.backendId;
  }
  auto trackStage = [&](const pipeline::StageModuleTelemetry& m, const char*& dst) {
    if (m.active && m.backendId) dst = m.backendId;
    stageRejectedOutputs_ += m.rejectedInvalidCount;
    if (m.fmeaFallback) ++stageFmeaFallbacks_;
  };
  if (perc.pipelineModules.active) {
    trackStage(perc.pipelineModules.soil, lastSoilId_);
    trackStage(perc.pipelineModules.frontEnd, lastFrontEndId_);
    trackStage(perc.pipelineModules.detector, lastDetectorId_);
    trackStage(perc.pipelineModules.tracker, lastTrackerId_);
    trackStage(perc.pipelineModules.bev, lastBevId_);
    trackStage(perc.pipelineModules.spatial, lastSpatialId_);
    trackStage(perc.pipelineModules.worldModel, lastWorldModelId_);
  }
  if (cmd.plannerBackend.active) {
    if (cmd.plannerBackend.backendId) lastPlannerId_ = cmd.plannerBackend.backendId;
    if (cmd.plannerBackend.fmeaFallback) ++stageFmeaFallbacks_;
  }
  gpuSumMs_ += perc.eval.totalPipelineMs;
  const auto occIt = perc.gpuStageMs.find("6_occ_flow");
  if (occIt != perc.gpuStageMs.end()) occFlowGpuSumMs_ += occIt->second;
  spatialCpuSumMs_ += perc.spatialBackend.stageCpuMs;
  activeVoxelsSum_ += static_cast<double>(perc.activeVoxels.size());
  gaussiansSum_ += static_cast<double>(perc.spatialGaussians().size());
  rejectedInvalid_ += perc.spatialBackend.rejectedInvalidCount;

  recallSum_ += perc.eval.detRecall;
  precisionSum_ += perc.eval.detPrecision;
  rmseSum_ += perc.eval.trackPosRmseM;

  s.world->collectDynamicGroundTruthOBBs(gtDynScratch_);
  auto checkDynPoint = [&](float wx, float wz) {
    ++dynSpatialTotal_;
    for (const auto& b : gtDynScratch_) {
      if (pointInsideObbXZ(b, wx, wz, kGtObbPadM)) {
        ++dynSpatialMatched_;
        break;
      }
    }
  };
  if (!perc.activeVoxels.empty()) {
    for (const auto& v : perc.activeVoxels) {
      if (v.sem == SemanticClass::Vehicle || v.sem == SemanticClass::Pedestrian) {
        checkDynPoint(v.wx, v.wz);
      }
    }
  } else {
    for (const auto& g : perc.spatialGaussians()) {
      if (!isValidGaussianPrimitive(g) || g.velYaw.w <= 0.5f) continue;
      const int sem = static_cast<int>(std::lround(g.scaleSem.w));
      if (sem == static_cast<int>(SemanticClass::Vehicle) ||
          sem == static_cast<int>(SemanticClass::Pedestrian)) {
        checkDynPoint(g.meanOpacity.x, g.meanOpacity.z);
      }
    }
  }

  if (cmd.aebActive) {
    ++aebFrames_;
    if (!s.hasTrueHazard) ++falseAebFrames_;
  }
  if (eqBehavior(cmd.behaviorState, "LANE_CHANGE_OVERTAKE")) ++laneChangeFrames_;
  if (eqBehavior(cmd.behaviorState, "YIELDING_PEDESTRIAN") ||
      eqBehavior(cmd.behaviorState, "YIELDING_SIREN")) ++yieldingFrames_;
  if (eqBehavior(cmd.behaviorState, "FOLLOWING_LEAD") ||
      eqBehavior(cmd.behaviorState, "RED_LIGHT_HOLD") ||
      eqBehavior(cmd.behaviorState, "STOP_SIGN_HOLD")) ++followingFrames_;

  const float dt = std::max(1e-3f, s.dtSec);
  if (hasPrevLat_) {
    const float vLat = (ego.currentLateralOffset - prevLatOffsetM_) / dt;
    const float aLat = (vLat - prevLatVelMs_) / dt;
    latJerkSum_ += std::abs(aLat - prevLatAccelMs2_) / dt;
    prevLatVelMs_ = vLat;
    prevLatAccelMs2_ = aLat;
  }
  prevLatOffsetM_ = ego.currentLateralOffset;
  hasPrevLat_ = true;

  laneErrSum_ += std::abs(std::abs(ego.currentLateralOffset) - kDefaultLaneCenterM);
  rssDistSum_ += cmd.rssSafeDist;

  if (s.world->lastContact().occurred) ++collisions_;
  minClearanceM_ = std::min(minClearanceM_, static_cast<double>(s.minObstacleClearanceM));
  const double spd = std::max(0.0, static_cast<double>(ego.speed));
  speedSumMs_ += spd;
  distTraveledM_ += spd * static_cast<double>(s.dtSec);
}

}  // namespace cybercab::spatial
