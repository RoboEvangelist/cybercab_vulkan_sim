#include "perception/spatial/SpatialMetricsTracker.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace cybercab::spatial {
namespace {

constexpr double kBudget36HzMs = 1000.0 / 36.0;

}  // namespace

SpatialMetricsReport SpatialMetricsTracker::finalize(
    const std::string& label, const SimConfig& cfg,
    double vehicleAp, double vehicleMaxF1,
    uint64_t voxelBufferBytes, uint64_t steadyStateAllocs,
    bool missionCompleted) const {
  SpatialMetricsReport r{};
  r.label = label;
  r.backendId = lastBackendId_;
  r.spatialMode = cfg.spatialRepMode;
  r.pipelineVersion = cfg.pipelineVersion;
  r.perf.voxelBufferBytes = voxelBufferBytes;
  r.perf.steadyStateAllocs = steadyStateAllocs;
  r.precision.vehicleAp = vehicleAp;
  r.precision.vehicleMaxF1 = vehicleMaxF1;
  r.precision.rejectedInvalidPrimitives = rejectedInvalid_;
  r.mission.stepsRun = steps_;
  r.mission.collisions = collisions_;
  r.mission.missionCompleted = missionCompleted;
  r.stages = {
    lastSoilId_, lastFrontEndId_, lastDetectorId_, lastTrackerId_,
    lastBevId_, lastSpatialId_, lastWorldModelId_, lastPlannerId_,
    stageRejectedOutputs_, stageFmeaFallbacks_};
  if (steps_ == 0u) return r;

  std::vector<double> sorted = wallSamplesMs_;
  std::sort(sorted.begin(), sorted.end());
  double wallSum = 0.0;
  for (double w : sorted) wallSum += w;
  const double invN = 1.0 / static_cast<double>(steps_);
  const size_t p95Idx = std::min(sorted.size() - 1u,
    static_cast<size_t>(std::floor(0.95 * static_cast<double>(sorted.size()))));

  r.perf.meanFrameWallMs = wallSum * invN;
  r.perf.p95FrameWallMs = sorted[p95Idx];
  r.perf.maxFrameWallMs = sorted.back();
  r.perf.budget36HzPct = (r.perf.meanFrameWallMs / kBudget36HzMs) * 100.0;
  r.perf.meanGpuMs = gpuSumMs_ * invN;
  r.perf.meanOccFlowGpuMs = occFlowGpuSumMs_ * invN;
  r.perf.meanSpatialCpuMs = spatialCpuSumMs_ * invN;
  r.perf.meanActiveVoxels = activeVoxelsSum_ * invN;
  r.perf.meanGaussians = gaussiansSum_ * invN;

  r.precision.meanDetRecall = recallSum_ * invN;
  r.precision.meanDetPrecision = precisionSum_ * invN;
  r.precision.meanTrackRmseM = rmseSum_ * invN;
  r.precision.dynamicSpatialPrecision = (dynSpatialTotal_ > 0u)
    ? static_cast<double>(dynSpatialMatched_) / static_cast<double>(dynSpatialTotal_)
    : 0.0;

  r.decision.aebFrames = aebFrames_;
  r.decision.falseAebFrames = falseAebFrames_;
  r.decision.laneChangeFrames = laneChangeFrames_;
  r.decision.yieldingFrames = yieldingFrames_;
  r.decision.followingFrames = followingFrames_;
  r.decision.meanLateralJerkMs3 = latJerkSum_ * invN;
  r.decision.meanLaneCenterErrM = laneErrSum_ * invN;
  r.decision.meanRssSafeDistM = rssDistSum_ * invN;

  r.mission.minObstacleClearanceM = minClearanceM_;
  r.mission.distanceTraveledM = distTraveledM_;
  r.mission.meanSpeedMs = speedSumMs_ * invN;
  r.mission.speedEfficiencyPct = (cfg.targetCruiseSpeedMs > 0.0f)
    ? (r.mission.meanSpeedMs / static_cast<double>(cfg.targetCruiseSpeedMs)) * 100.0
    : 0.0;
  return r;
}

std::string SpatialMetricsReport::toJson() const {
  std::ostringstream o;
  o << std::fixed << std::setprecision(4)
    << "{\"label\":\"" << label << "\",\"backend_id\":\"" << backendId
    << "\",\"pipeline\":\"" << pipelineVersion << "\",\"spatial_mode\":\"" << spatialMode
    << "\",\"perf\":{\"mean_wall_ms\":" << perf.meanFrameWallMs
    << ",\"p95_wall_ms\":" << perf.p95FrameWallMs
    << ",\"mean_gpu_ms\":" << perf.meanGpuMs
    << ",\"occ_flow_ms\":" << perf.meanOccFlowGpuMs
    << ",\"active_voxels\":" << perf.meanActiveVoxels
    << ",\"gaussians\":" << perf.meanGaussians
    << ",\"voxel_bytes\":" << perf.voxelBufferBytes
    << ",\"allocs\":" << perf.steadyStateAllocs
    << "},\"precision\":{\"recall\":" << precision.meanDetRecall
    << ",\"precision\":" << precision.meanDetPrecision
    << ",\"veh_ap\":" << precision.vehicleAp
    << ",\"rmse_m\":" << precision.meanTrackRmseM
    << ",\"dyn_spatial_p\":" << precision.dynamicSpatialPrecision
    << ",\"rejected_invalid\":" << precision.rejectedInvalidPrimitives
    << "},\"decision\":{\"aeb_frames\":" << decision.aebFrames
    << ",\"false_aeb\":" << decision.falseAebFrames
    << ",\"lane_changes\":" << decision.laneChangeFrames
    << ",\"lat_jerk_ms3\":" << decision.meanLateralJerkMs3
    << ",\"lane_err_m\":" << decision.meanLaneCenterErrM
    << "},\"mission\":{\"steps\":" << mission.stepsRun
    << ",\"collisions\":" << mission.collisions
    << ",\"min_clear_m\":" << mission.minObstacleClearanceM
    << ",\"mean_speed_ms\":" << mission.meanSpeedMs
    << ",\"completed\":" << (mission.missionCompleted ? "true" : "false")
    << "},\"stages\":{\"soil\":\"" << stages.soil
    << "\",\"frontend\":\"" << stages.frontEnd
    << "\",\"detector\":\"" << stages.detector
    << "\",\"tracker\":\"" << stages.tracker
    << "\",\"bev\":\"" << stages.bev
    << "\",\"spatial\":\"" << stages.spatial
    << "\",\"world_model\":\"" << stages.worldModel
    << "\",\"planner\":\"" << stages.planner
    << "\",\"rejected\":" << stages.totalStageRejectedOutputs
    << ",\"fallbacks\":" << stages.stageFmeaFallbacks
    << "}}";
  return o.str();
}

std::string SpatialMetricsReport::toMarkdownRow() const {
  std::ostringstream o;
  o << std::fixed << std::setprecision(2)
    << "| `" << label << "` | `" << backendId << "` | "
    << perf.meanFrameWallMs << " | " << perf.meanGpuMs << " | "
    << perf.meanOccFlowGpuMs << " | " << (perf.voxelBufferBytes / 1024.0) << " KiB | "
    << std::setprecision(1) << perf.meanActiveVoxels << " | " << perf.meanGaussians << " | "
    << std::setprecision(3) << precision.vehicleAp << " | " << precision.dynamicSpatialPrecision << " | "
    << decision.falseAebFrames << " | " << std::setprecision(2) << mission.meanSpeedMs << " | "
    << mission.collisions << " | " << (mission.missionCompleted ? "PASS" : "FAIL") << " |";
  return o.str();
}

}  // namespace cybercab::spatial
