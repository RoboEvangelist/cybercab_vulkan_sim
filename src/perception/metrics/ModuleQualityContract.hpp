#pragma once
// Quantitative per-module Input/Output quality contracts, lifecycle/ghost/pole
// metrics, and pass/fail SLA gates for Cybercab perception & planning modules.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cybercab::metrics {

inline constexpr size_t kNumGateModules = 6u;

struct SoilFrontEndQualityMetrics {
  uint32_t framesEvaluated = 0u;
  uint32_t preconditionViolations = 0u;
  uint32_t cleanCamObsCount = 0u;
  uint32_t soiledCamObsCount = 0u;
  double cleanCamMeanSoilProb = 0.0;
  double soiledCamMeanSoilProb = 0.0;
  double meanPatchEntropyBits = 0.0;
  double highEntropyPatchRatio = 0.0;
  uint32_t epistemicMonotonicityViolations = 0u;
  uint32_t sanitizedFieldCount = 0u;
};

struct ClassDetectionMetrics {
  uint32_t gtCount = 0u;
  uint32_t tp = 0u;
  uint32_t fpGhostCount = 0u;
  uint32_t fn = 0u;
  uint32_t classConfusions = 0u;
  double precision = 0.0;
  double recall = 0.0;
  double f1 = 0.0;
  double posRmseM = 0.0;
  double yawMaeRad = 0.0;
  double ece = 0.0;
  double highUncertaintyRatio = 0.0;
};

struct DetectorQualityMetrics {
  uint32_t preconditionViolations = 0u;
  ClassDetectionMetrics vehicle{};
  ClassDetectionMetrics pedestrian{};
  ClassDetectionMetrics signalSign{};
  uint32_t totalEmptySpaceGhosts = 0u;
};

struct TrackerLifecycleQualityMetrics {
  uint32_t preconditionViolations = 0u;
  uint32_t uniqueGtActorsSeen = 0u;
  uint32_t uniqueGtActorsDetected = 0u;
  uint32_t uniqueGtActorsConfirmed = 0u;
  double meanFirstDetectAgeFrames = 0.0;
  double maxFirstDetectAgeFrames = 0.0;
  double meanConfirmAgeFrames = 0.0;
  double existenceRecall = 0.0;
  double meanActiveTrackHits = 0.0;
  double maxLostCoastSec = 0.0;
  uint32_t ghostTrackFrames = 0u;
  uint32_t maxGhostTrackAgeFrames = 0u;
  double mota = 0.0;
  double motpM = 0.0;
  double velRmseMs = 0.0;
  double yawMaeRad = 0.0;
  double twoSigmaPosCoverage = 0.0;
  uint32_t idSwitches = 0u;
  uint32_t fragmentations = 0u;
  uint32_t classSwaps = 0u;
  uint32_t duplicateGtMatches = 0u;
};

struct SpatialStructureQualityMetrics {
  uint32_t preconditionViolations = 0u;
  uint32_t dynamicGtObs = 0u;
  uint32_t poleAndSignGtObs = 0u;
  uint32_t overhangGtObs = 0u;
  uint32_t totalSpatialPrimitives = 0u;
  double dynamicRoadUserRecall = 0.0;
  double dynamicRoadUserPrecision = 0.0;
  double poleAndSignRecall = 0.0;
  double overhangRecall = 0.0;
  double poleMeanPosErrM = 0.0;
  double emptySpaceGhostRate = 0.0;
  uint32_t emptySpaceVehicleGhosts = 0u;
  uint32_t emptySpacePedGhosts = 0u;
  uint32_t emptySpaceSignGhosts = 0u;
  double meanBevObservability = 0.0;
  double highEntropyVoxelRatio = 0.0;
};

struct WorldModelGhostQualityMetrics {
  uint32_t framesWithGhosts = 0u;
  uint32_t evaluatedHorizonPairs = 0u;
  double ghostRolloutRmseM = 0.0;
  double unmatchedGhostRate = 0.0;
  uint32_t fmeaFallbackFrames = 0u;
  uint32_t nonFiniteOutputCount = 0u;
};

struct PlannerMissionQualityMetrics {
  uint32_t stepsEvaluated = 0u;
  uint32_t preconditionViolations = 0u;
  uint32_t collisions = 0u;
  double minObstacleClearanceM = 0.0;
  uint32_t rssViolationFrames = 0u;
  uint32_t falseAebFrames = 0u;
  uint32_t redLightViolationFrames = 0u;
  double meanLateralJerkMs3 = 0.0;
  double laneCenterRmseM = 0.0;
  double distanceTraveledM = 0.0;
  bool missionCompleted = false;
};

struct ModuleQualitySla {
  static constexpr double kDefaultMaxCleanSoilProb = 0.30;
  static constexpr double kDefaultMinSoiledCamProb = 0.55;
  static constexpr double kDefaultMinVehicleRecall = 0.70;
  static constexpr double kDefaultMinVehiclePrecision = 0.75;
  static constexpr double kDefaultMinPedestrianRecall = 0.60;
  static constexpr double kDefaultMinPedestrianPrecision = 0.65;
  static constexpr double kDefaultMinSignalSignRecall = 0.50;
  static constexpr double kDefaultMaxDetectorPosRmseM = 1.60;
  static constexpr double kDefaultMaxDetectorEce = 0.25;
  static constexpr double kDefaultMaxFirstDetectAgeFrames = 6.0;
  static constexpr double kDefaultMaxConfirmAgeFrames = 8.0;
  static constexpr double kDefaultMinExistenceRecall = 0.65;
  static constexpr uint32_t kDefaultMaxGhostTrackAgeFrames = 5u;
  static constexpr double kDefaultMinTrackerMota = 0.45;
  static constexpr double kDefaultMaxTrackerMotpM = 1.50;
  static constexpr uint32_t kDefaultMaxIdSwitches = 3u;
  static constexpr double kDefaultMinPoleAndSignRecall = 0.50;
  static constexpr double kDefaultMaxEmptySpaceSpatialGhostRate = 0.12;
  static constexpr double kDefaultMaxWorldGhostRolloutRmseM = 3.00;
  static constexpr double kDefaultMaxUnmatchedWorldGhostRate = 0.45;
  static constexpr uint32_t kDefaultMaxCollisions = 0u;
  static constexpr uint32_t kDefaultMaxRedLightViolations = 0u;
  static constexpr double kDefaultMaxFalseAebRate = 0.10;

  double maxCleanSoilProb = kDefaultMaxCleanSoilProb;
  double minSoiledCamProb = kDefaultMinSoiledCamProb;
  double minVehicleRecall = kDefaultMinVehicleRecall;
  double minVehiclePrecision = kDefaultMinVehiclePrecision;
  double minPedestrianRecall = kDefaultMinPedestrianRecall;
  double minPedestrianPrecision = kDefaultMinPedestrianPrecision;
  double minSignalSignRecall = kDefaultMinSignalSignRecall;
  double maxDetectorPosRmseM = kDefaultMaxDetectorPosRmseM;
  double maxDetectorEce = kDefaultMaxDetectorEce;
  double maxFirstDetectAgeFrames = kDefaultMaxFirstDetectAgeFrames;
  double maxConfirmAgeFrames = kDefaultMaxConfirmAgeFrames;
  double minExistenceRecall = kDefaultMinExistenceRecall;
  uint32_t maxGhostTrackAgeFrames = kDefaultMaxGhostTrackAgeFrames;
  double minTrackerMota = kDefaultMinTrackerMota;
  double maxTrackerMotpM = kDefaultMaxTrackerMotpM;
  uint32_t maxIdSwitches = kDefaultMaxIdSwitches;
  double minPoleAndSignRecall = kDefaultMinPoleAndSignRecall;
  double maxEmptySpaceSpatialGhostRate = kDefaultMaxEmptySpaceSpatialGhostRate;
  double maxWorldGhostRolloutRmseM = kDefaultMaxWorldGhostRolloutRmseM;
  double maxUnmatchedWorldGhostRate = kDefaultMaxUnmatchedWorldGhostRate;
  uint32_t maxCollisions = kDefaultMaxCollisions;
  uint32_t maxRedLightViolations = kDefaultMaxRedLightViolations;
  double maxFalseAebRate = kDefaultMaxFalseAebRate;
  bool requireMissionCompleted = true;
};

struct ModuleGateVerdict {
  std::string moduleName;
  std::string backendId = "none";
  bool passed = true;
  uint32_t checksRun = 0u;
  uint32_t checksPassed = 0u;
  double worstNormalizedMargin = 1.0;
  std::vector<std::string> failedChecks;
};

struct PipelineQualityScorecard {
  SoilFrontEndQualityMetrics soil{};
  DetectorQualityMetrics detector{};
  TrackerLifecycleQualityMetrics tracker{};
  SpatialStructureQualityMetrics spatial{};
  WorldModelGhostQualityMetrics worldModel{};
  PlannerMissionQualityMetrics planner{};
  std::array<ModuleGateVerdict, kNumGateModules> verdicts{};
  bool allModulesPassed = true;

  std::string toJson() const;
  std::string toMarkdownTable() const;
};

}  // namespace cybercab::metrics
