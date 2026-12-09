#pragma once
// Per-module Input/Output observer validating detection/tracking precision,
// recall, ECE, existence & detection age, ghost persistence, pole/sign/gantry
// spatial accuracy, rollout ghosts, and planner mission completion SLAs.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/metrics/ModuleQualityContract.hpp"
#include "world/WorldEngine.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

namespace cybercab::metrics {

class ModuleQualityEvaluator {
public:
  static constexpr float kDefaultEvalRangeM = 40.0f;
  static constexpr float kVehicleMatchGateM = 5.0f;
  static constexpr float kPedMatchGateM = 3.5f;
  static constexpr float kSignMatchGateM = 5.5f;
  static constexpr float kTrackMatchPadM = 0.5f;
  static constexpr float kGhostTrackClearanceM = 5.5f;
  static constexpr float kSpatialMatchPadXZM = 1.6f;
  static constexpr float kSpatialMatchPadYM = 1.2f;
  static constexpr float kStaticPoleMatchPadXZM = 1.9f;
  static constexpr float kStaticPoleMatchPadYM = 1.6f;
  static constexpr float kHighEntropyPatchBits = 0.85f;
  static constexpr float kHighEntropyVoxelRatioThresh = 0.35f;
  static constexpr float kHighUncertaintyDetSigmaM = 0.65f;
  static constexpr int kEceBins = 5;

  ModuleQualityEvaluator() { reset(); }

  void reset();

  void recordFrame(const SimConfig& cfg,
                   const WorldEngine& world,
                   const PerceptionFrameOutput& perc,
                   const PlannerCommand& cmd,
                   float dtSec,
                   bool hasTrueHazard = false);

  PipelineQualityScorecard finalize(
      const SimConfig& cfg,
      bool missionCompleted,
      const ModuleQualitySla& sla = ModuleQualitySla{}) const;

  static PipelineQualityScorecard evaluateScorecardGates(
      PipelineQualityScorecard scorecard,
      const ModuleQualitySla& sla);

  /// Computes binary Shannon entropy in bits in [0.0, 1.0]. Non-finite returns 0.
  static float binaryEntropyBits(float prob) noexcept;

  /// Computes normalized multiclass Shannon entropy in [0.0, 1.0].
  static float multiclassNormalizedEntropy(const float* probs, size_t count) noexcept;

  /// Checks rotated 3D OBB containment in world XZ + Y with symmetric padding.
  static bool pointMatchesObb3D(const OBB& obb,
                                float wx, float wy, float wz,
                                float padXZ, float padY) noexcept;

private:
  struct ClassDetAccum {
    uint32_t gtObs = 0u;
    uint32_t tp = 0u;
    uint32_t fpGhost = 0u;
    uint32_t fn = 0u;
    uint32_t confusions = 0u;
    uint32_t totalDets = 0u;
    uint32_t highUncDets = 0u;
    double sqErrSum = 0.0;
    double yawErrSum = 0.0;
    uint32_t poseSamples = 0u;
    std::array<uint32_t, kEceBins> eceCnt{};
    std::array<double, kEceBins> eceConfSum{};
    std::array<uint32_t, kEceBins> eceCorrectSum{};
    uint32_t eceTotal = 0u;
  };

  struct ActorLifecycleState {
    uint32_t firstVisibleFrame = 0u;
    uint32_t firstDetectedFrame = 0u;
    uint32_t firstConfirmedFrame = 0u;
    bool everDetected = false;
    bool everConfirmed = false;
    uint32_t visibleFrames = 0u;
    uint32_t detectedFrames = 0u;
    uint32_t confirmedFrames = 0u;
    int lastTrackId = -1;
    SemanticClass lastSem = SemanticClass::Empty;
    bool wasTrackedLastFrame = false;
  };

  struct PendingGhostPred {
    float targetSimTimeSec = 0.0f;
    float wx = 0.0f;
    float wz = 0.0f;
  };

  uint32_t frameIdx_ = 0u;
  float simTimeSec_ = 0.0f;

  // Backend metadata
  const char* soilId_ = "none";
  const char* detectorId_ = "none";
  const char* trackerId_ = "none";
  const char* spatialId_ = "none";
  const char* worldModelId_ = "none";
  const char* plannerId_ = "none";

  // Soil accumulators
  uint32_t soilPrecondViol_ = 0u;
  double cleanSoilProbSum_ = 0.0;
  uint32_t cleanSoilCnt_ = 0u;
  double soiledSoilProbSum_ = 0.0;
  uint32_t soiledSoilCnt_ = 0u;
  double patchEntropySum_ = 0.0;
  uint32_t highEntropyPatches_ = 0u;
  uint32_t totalPatches_ = 0u;
  uint32_t epistemicMonoViol_ = 0u;
  uint32_t sanitizedFields_ = 0u;

  // Detector accumulators
  uint32_t detPrecondViol_ = 0u;
  ClassDetAccum detVeh_{};
  ClassDetAccum detPed_{};
  ClassDetAccum detSig_{};

  // Tracker accumulators
  uint32_t trkPrecondViol_ = 0u;
  std::unordered_map<std::string, ActorLifecycleState> actorLifecycle_;
  std::unordered_map<int, uint32_t> ghostTrackStreak_;
  uint32_t ghostTrackFrames_ = 0u;
  uint32_t maxGhostTrackAgeFrames_ = 0u;
  uint32_t trkGtObs_ = 0u;
  uint32_t trkTp_ = 0u;
  uint32_t trkFp_ = 0u;
  uint32_t trkFn_ = 0u;
  uint32_t trkIdsw_ = 0u;
  uint32_t trkFrag_ = 0u;
  uint32_t trkClsSwaps_ = 0u;
  uint32_t trkDupGt_ = 0u;
  double trkDistSumM_ = 0.0;
  double trkVelSqErrSum_ = 0.0;
  double trkYawErrSum_ = 0.0;
  double trkHitsSum_ = 0.0;
  uint32_t trkMatchedSamples_ = 0u;
  uint32_t trkTwoSigmaOk_ = 0u;
  float trkMaxLostSec_ = 0.0f;

  // Spatial accumulators
  uint32_t spaPrecondViol_ = 0u;
  uint32_t spaDynGtObs_ = 0u;
  uint32_t spaDynGtMatched_ = 0u;
  uint32_t spaPoleGtObs_ = 0u;
  uint32_t spaPoleGtMatched_ = 0u;
  uint32_t spaOverhangGtObs_ = 0u;
  uint32_t spaOverhangGtMatched_ = 0u;
  double spaPoleErrSumM_ = 0.0;
  uint32_t spaPoleErrCount_ = 0u;
  uint32_t spaDynPrimTotal_ = 0u;
  uint32_t spaDynPrimMatched_ = 0u;
  uint32_t spaPrimTotal_ = 0u;
  uint32_t spaGhostVeh_ = 0u;
  uint32_t spaGhostPed_ = 0u;
  uint32_t spaGhostSign_ = 0u;
  uint32_t spaHighEntVox_ = 0u;
  uint32_t spaVoxCount_ = 0u;
  double spaBevObsSum_ = 0.0;

  // World model ghosts accumulators
  std::deque<PendingGhostPred> pendingGhosts_;
  uint32_t wmFramesWithGhosts_ = 0u;
  uint32_t wmEvalPairs_ = 0u;
  uint32_t wmUnmatchedGhosts_ = 0u;
  double wmSqErrSumM_ = 0.0;
  uint32_t wmFmeaFallbacks_ = 0u;
  uint32_t wmNonFiniteOutputs_ = 0u;

  // Planner & mission accumulators
  uint32_t plnSteps_ = 0u;
  uint32_t plnPrecondViol_ = 0u;
  uint32_t plnCollisions_ = 0u;
  double plnMinClearanceM_ = 0.0;
  uint32_t plnRssViolFrames_ = 0u;
  uint32_t plnFalseAebFrames_ = 0u;
  uint32_t plnRedLightViolFrames_ = 0u;
  double plnLatJerkSum_ = 0.0;
  double plnLaneSqErrSum_ = 0.0;
  double plnDistTraveledM_ = 0.0;
  float prevEgoPosX_ = 0.0f;
  bool hasPrevEgoPos_ = false;
  float prevLatOffsetM_ = 0.0f;
  float prevLatVelMs_ = 0.0f;
  float prevLatAccelMs2_ = 0.0f;
  bool hasPrevLat_ = false;

  static ClassDetectionMetrics finalizeClassMetrics(const ClassDetAccum& acc);
};

}  // namespace cybercab::metrics
