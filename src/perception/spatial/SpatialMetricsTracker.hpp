#pragma once
// Backend-agnostic longitudinal metrics tracker covering Performance, Precision,
// Decision Making, and Mission Completion across spatial algorithms & modules.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "world/WorldEngine.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace cybercab::spatial {

struct PerformanceMetrics {
  double meanFrameWallMs = 0.0;
  double p95FrameWallMs = 0.0;
  double maxFrameWallMs = 0.0;
  double budget36HzPct = 0.0;
  double meanGpuMs = 0.0;
  double meanOccFlowGpuMs = 0.0;
  double meanSpatialCpuMs = 0.0;
  double meanActiveVoxels = 0.0;
  double meanGaussians = 0.0;
  uint64_t voxelBufferBytes = 0u;
  uint64_t steadyStateAllocs = 0u;
};

struct PrecisionMetrics {
  double meanDetRecall = 0.0;
  double meanDetPrecision = 0.0;
  double vehicleAp = 0.0;
  double vehicleMaxF1 = 0.0;
  double meanTrackRmseM = 0.0;
  double dynamicSpatialPrecision = 0.0;
  uint64_t rejectedInvalidPrimitives = 0u;
};

struct DecisionMetrics {
  uint32_t aebFrames = 0u;
  uint32_t falseAebFrames = 0u;
  uint32_t laneChangeFrames = 0u;
  uint32_t yieldingFrames = 0u;
  uint32_t followingFrames = 0u;
  double meanLateralJerkMs3 = 0.0;
  double meanLaneCenterErrM = 0.0;
  double meanRssSafeDistM = 0.0;
};

struct MissionMetrics {
  uint32_t stepsRun = 0u;
  uint32_t collisions = 0u;
  double minObstacleClearanceM = 0.0;
  double distanceTraveledM = 0.0;
  double meanSpeedMs = 0.0;
  double speedEfficiencyPct = 0.0;
  bool missionCompleted = false;
};

struct PipelineStageManifest {
  std::string soil = "none";
  std::string frontEnd = "none";
  std::string detector = "none";
  std::string tracker = "none";
  std::string bev = "none";
  std::string spatial = "none";
  std::string worldModel = "none";
  std::string planner = "none";
  uint64_t totalStageRejectedOutputs = 0u;
  uint32_t stageFmeaFallbacks = 0u;
};

struct SpatialMetricsReport {
  std::string label;
  std::string backendId = "none";
  std::string spatialMode = "auto";
  std::string pipelineVersion = "v14";
  PerformanceMetrics perf{};
  PrecisionMetrics precision{};
  DecisionMetrics decision{};
  MissionMetrics mission{};
  PipelineStageManifest stages{};

  std::string toJson() const;
  std::string toMarkdownRow() const;
};

struct SpatialFrameSample {
  const SimConfig* cfg = nullptr;
  const WorldEngine* world = nullptr;
  const PerceptionFrameOutput* perc = nullptr;
  const PlannerCommand* cmd = nullptr;
  double frameWallMs = 0.0;
  float dtSec = 1.0f / 36.0f;
  float minObstacleClearanceM = 99.0f;
  bool hasTrueHazard = false;
};

class SpatialMetricsTracker {
public:
  explicit SpatialMetricsTracker(size_t reserveFrames = 256u);

  void reset();
  void reserve(size_t maxFrames);
  void recordFrame(const SpatialFrameSample& sample);

  SpatialMetricsReport finalize(
    const std::string& label, const SimConfig& cfg,
    double vehicleAp, double vehicleMaxF1,
    uint64_t voxelBufferBytes, uint64_t steadyStateAllocs,
    bool missionCompleted) const;

private:
  std::vector<double> wallSamplesMs_;
  std::vector<OBB> gtDynScratch_;
  std::string lastBackendId_ = "none";
  const char* lastSoilId_ = "none";
  const char* lastFrontEndId_ = "none";
  const char* lastDetectorId_ = "none";
  const char* lastTrackerId_ = "none";
  const char* lastBevId_ = "none";
  const char* lastSpatialId_ = "none";
  const char* lastWorldModelId_ = "none";
  const char* lastPlannerId_ = "none";
  uint64_t stageRejectedOutputs_ = 0u;
  uint32_t stageFmeaFallbacks_ = 0u;
  double gpuSumMs_ = 0.0;
  double occFlowGpuSumMs_ = 0.0;
  double spatialCpuSumMs_ = 0.0;
  double activeVoxelsSum_ = 0.0;
  double gaussiansSum_ = 0.0;
  double recallSum_ = 0.0;
  double precisionSum_ = 0.0;
  double rmseSum_ = 0.0;
  double latJerkSum_ = 0.0;
  double laneErrSum_ = 0.0;
  double rssDistSum_ = 0.0;
  double speedSumMs_ = 0.0;
  double distTraveledM_ = 0.0;
  double minClearanceM_ = 999.0;
  float prevLatOffsetM_ = 0.0f;
  float prevLatVelMs_ = 0.0f;
  float prevLatAccelMs2_ = 0.0f;
  bool hasPrevLat_ = false;
  uint64_t dynSpatialTotal_ = 0u;
  uint64_t dynSpatialMatched_ = 0u;
  uint64_t rejectedInvalid_ = 0u;
  uint32_t steps_ = 0u;
  uint32_t collisions_ = 0u;
  uint32_t aebFrames_ = 0u;
  uint32_t falseAebFrames_ = 0u;
  uint32_t laneChangeFrames_ = 0u;
  uint32_t yieldingFrames_ = 0u;
  uint32_t followingFrames_ = 0u;
};

}  // namespace cybercab::spatial
