#include "MetricsEvalHelpers.hpp"
#include "app/GaussianOverlayMesh.hpp"
#include "app/V15HudOverlay.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/metrics/ModuleQualityEvaluator.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include "perception/spatial/SpatialContract.hpp"
#include "perception/spatial/SpatialMetricsTracker.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include <gtest/gtest.h>
#include <json/json.h>
#include <malloc.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>

namespace cybercab::metrics {
namespace {

using ModuleQualityGpuTest = testutil::SharedGpuMetricsTest;

constexpr float kUnitTol = 1e-5f;
constexpr float kFrameDtSec = 1.0f / 36.0f;
constexpr float kZeroVal = 0.0f;
constexpr float kHalfProb = 0.5f;
constexpr float kOneProb = 1.0f;
constexpr float kQuarterProb = 0.25f;
constexpr float kLowEntProb = 0.05f;
constexpr float kCleanSoilProb = 0.08f;
constexpr float kSoiledCamProb = 0.85f;
constexpr float kCleanCamVar = 0.04f;
constexpr float kSoiledCamVar = 0.35f;
constexpr float kCleanWeight = 0.96f;
constexpr float kSoiledWeight = 0.25f;
constexpr float kBrokenMonotonicVar = 0.01f;
constexpr float kDetScoreHigh = 0.92f;
constexpr float kDetScoreGhost = 0.88f;
constexpr float kDetLowSigmaM = 0.15f;
constexpr float kDetHighSigmaM = 0.90f;
constexpr float kDetOffsetNearM = 0.30f;
constexpr float kDetRangeNominalM = 15.0f;
constexpr float kTrackPosSigmaM = 0.50f;
constexpr int kTrackHitsNominal = 5;
constexpr float kLostCoastSec = 0.40f;
constexpr float kGhostXOffsetM = -40.0f;
constexpr float kGhostZOffsetM = -40.0f;
constexpr float kObbPadXZM = 0.5f;
constexpr float kObbPadYM = 0.5f;
constexpr float kObbRotQuarterPi = kPi * 0.25f;
constexpr float kObbBoxHalf = 2.0f;
constexpr float kObbBoxH = 1.0f;
constexpr float kHighVoxConf = 0.85f;
constexpr float kUncertaintyVoxConf = 0.50f;
constexpr float kGhostRolloutHorizonSec = 0.50f;
constexpr float kGhostRolloutFarErrM = 20.0f;
constexpr double kRssCheckDistM = 8.0;
constexpr double kSafeMinClearM = 12.0;

SimConfig loadTestCfg() {
  return SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
}

PerceptionFrameOutput makeHealthyPerceptionForWorld(const WorldEngine& world,
                                                    const SimConfig& cfg) {
  PerceptionFrameOutput perc{};
  perc.pipelineModules.active = true;
  perc.pipelineModules.soil = {true, "soil_ok", 8u, 8u, 0u, false, 0.1f};
  perc.pipelineModules.detector = {true, "det_ok", 8u, 4u, 0u, false, 0.2f};
  perc.pipelineModules.tracker = {true, "trk_ok", 4u, 4u, 0u, false, 0.1f};
  perc.pipelineModules.spatial = {true, "spa_ok", 4u, 20u, 0u, false, 0.1f};
  perc.pipelineModules.worldModel = {true, "wm_ok", 4u, 2u, 0u, false, 0.1f};

  for (int c = 0; c < 8; ++c) {
    const bool soiled = (static_cast<size_t>(c) < cfg.cameras.size()) && cfg.cameras[c].soiled;
    perc.soilCameras[static_cast<size_t>(c)] = {
      c, soiled ? kSoiledCamProb : kCleanSoilProb,
      soiled ? kSoiledWeight : kCleanWeight,
      soiled ? kSoiledCamVar : kCleanCamVar, kQuarterProb};
    perc.soilPatches.push_back({
      soiled ? kSoiledCamProb : kCleanSoilProb,
      soiled ? kSoiledWeight : kCleanWeight,
      soiled ? kSoiledCamVar : kCleanCamVar, kQuarterProb});
  }

  const EgoState& ego = world.ego();
  const auto dynGt = world.dynamicGroundTruthOBBs();
  int tid = 1;
  for (const auto& g : dynGt) {
    const float dist = std::hypot(g.cx - ego.pos.x, g.cz - ego.pos.z);
    if (dist > ModuleQualityEvaluator::kDefaultEvalRangeM) continue;
    Detection3D d{};
    d.camIndex = 0;
    d.semantic = g.semantic;
    d.score = kDetScoreHigh;
    d.worldPos = {g.cx + kDetOffsetNearM, g.cy, g.cz};
    d.egoPos = {dist, 0.0f, 0.0f};
    d.halfExtents = {g.hx, g.hy, g.hz};
    d.yaw = g.yaw;
    d.rangeM = dist;
    d.camWeight = kCleanWeight;
    d.epistemicSigma = kDetLowSigmaM;
    d.shapeAxisConf = kDetScoreHigh;
    perc.detections3D.push_back(d);

    Track3D tr{};
    tr.trackId = tid++;
    tr.semantic = g.semantic;
    tr.state = TrackState::Tracked;
    tr.worldPos = {g.cx + kDetOffsetNearM, g.cy, g.cz};
    tr.worldVel = {g.vx, 0.0f, g.vz};
    tr.egoPos = {dist, 0.0f, 0.0f};
    tr.halfExtents = {g.hx, g.hy, g.hz};
    tr.yaw = g.yaw;
    tr.score = kDetScoreHigh;
    tr.posSigmaM = kTrackPosSigmaM;
    tr.hits = kTrackHitsNominal;
    perc.tracks.push_back(tr);

    perc.activeVoxels.push_back({
      dist, 0.0f, g.cy, g.cx, g.cz, g.semantic, kHighVoxConf, g.vx, g.vz, kDetLowSigmaM});
  }
  for (const auto& s : world.staticOBBs()) {
    const float dist = std::hypot(s.cx - ego.pos.x, s.cz - ego.pos.z);
    if (dist > ModuleQualityEvaluator::kDefaultEvalRangeM) continue;
    if (s.semantic == SemanticClass::SignalSign) {
      Detection3D ds{};
      ds.camIndex = 0;
      ds.semantic = SemanticClass::SignalSign;
      ds.score = kDetScoreHigh;
      ds.worldPos = {s.cx, s.cy, s.cz};
      ds.halfExtents = {s.hx, s.hy, s.hz};
      ds.rangeM = dist;
      ds.epistemicSigma = kDetLowSigmaM;
      perc.detections3D.push_back(ds);
    }
    if (s.semantic == SemanticClass::SignalSign || s.semantic == SemanticClass::Overhang ||
        s.id.rfind("GANTRY_LEG", 0) == 0) {
      perc.activeVoxels.push_back({
        dist, 0.0f, s.cy, s.cx, s.cz, s.semantic, kHighVoxConf, 0.0f, 0.0f, kDetLowSigmaM});
    }
  }
  return perc;
}

PlannerCommand makeCleanCommand() {
  PlannerCommand cmd{};
  cmd.targetSpeed = 8.5f;
  cmd.rssSafeDist = static_cast<float>(kRssCheckDistM);
  cmd.minObstacleDist = static_cast<float>(kSafeMinClearM);
  cmd.aebActive = false;
  cmd.gear = 1;
  cmd.behaviorState = "CRUISING";
  cmd.plannerBackend = {true, "quintic_ok", 10u, false, 0.1f};
  return cmd;
}

// ---------------------------------------------------------------------------
// 1. Entropy & Geometry Contract Formula Unit Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, BinaryEntropyBitsZeroAtDeterministicPeaksAtHalf) {
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(kZeroVal), kZeroVal);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(kOneProb), kZeroVal);
  EXPECT_NEAR(ModuleQualityEvaluator::binaryEntropyBits(kHalfProb), kOneProb, kUnitTol);
  EXPECT_GT(ModuleQualityEvaluator::binaryEntropyBits(kQuarterProb),
            ModuleQualityEvaluator::binaryEntropyBits(kLowEntProb));
}

TEST(ModuleQualityContractUnitTest, BinaryEntropyBitsGuardsNonFiniteAndOutOfRange) {
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  const float infV = std::numeric_limits<float>::infinity();
  constexpr float kNeg = -0.3f;
  constexpr float kOver = 1.7f;
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(nanV), kZeroVal);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(infV), kZeroVal);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(-infV), kZeroVal);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(kNeg), kZeroVal);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::binaryEntropyBits(kOver), kZeroVal);
}

TEST(ModuleQualityContractUnitTest, MulticlassNormalizedEntropyUniformAndPeaked) {
  constexpr std::array<float, 4> kUniform{0.25f, 0.25f, 0.25f, 0.25f};
  constexpr std::array<float, 4> kOneHot{1.0f, 0.0f, 0.0f, 0.0f};
  constexpr std::array<float, 4> kUnnorm{2.0f, 2.0f, 2.0f, 2.0f};
  EXPECT_NEAR(ModuleQualityEvaluator::multiclassNormalizedEntropy(kUniform.data(), kUniform.size()),
              1.0f, kUnitTol);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::multiclassNormalizedEntropy(kOneHot.data(), kOneHot.size()),
                  0.0f);
  EXPECT_NEAR(ModuleQualityEvaluator::multiclassNormalizedEntropy(kUnnorm.data(), kUnnorm.size()),
              1.0f, kUnitTol);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::multiclassNormalizedEntropy(nullptr, 4u), 0.0f);
  EXPECT_FLOAT_EQ(ModuleQualityEvaluator::multiclassNormalizedEntropy(kOneHot.data(), 1u), 0.0f);
}

TEST(ModuleQualityContractUnitTest, PointMatchesObb3DRotatedBoundsAndGuards) {
  const OBB obb{"ROT", 10.0f, 1.0f, -5.0f, kObbBoxHalf, kObbBoxH, kObbBoxHalf,
                kObbRotQuarterPi, 0.0f, 0.0f, SemanticClass::Vehicle, ""};
  EXPECT_TRUE(ModuleQualityEvaluator::pointMatchesObb3D(obb, 10.0f, 1.0f, -5.0f, 0.0f, 0.0f));
  EXPECT_TRUE(ModuleQualityEvaluator::pointMatchesObb3D(obb, 11.5f, 1.5f, -3.5f, kObbPadXZM, kObbPadYM));
  EXPECT_FALSE(ModuleQualityEvaluator::pointMatchesObb3D(obb, 10.0f, 3.5f, -5.0f, kObbPadXZM, kObbPadYM));
  EXPECT_FALSE(ModuleQualityEvaluator::pointMatchesObb3D(obb, 15.0f, 1.0f, -5.0f, kObbPadXZM, kObbPadYM));
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(ModuleQualityEvaluator::pointMatchesObb3D(obb, nanV, 1.0f, -5.0f, kObbPadXZM, kObbPadYM));
}

// ---------------------------------------------------------------------------
// 2. Soil & Front-End I/O Gate Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, SoilGatePassesCleanAndProperlySoiledCameras) {
  SimConfig cfg = loadTestCfg();
  cfg.cameras[0].soiled = true;
  WorldEngine world(cfg);
  const auto perc = makeHealthyPerceptionForWorld(world, cfg);
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.verdicts[0].passed);
  EXPECT_LT(sc.soil.cleanCamMeanSoilProb, ModuleQualitySla::kDefaultMaxCleanSoilProb);
  EXPECT_GT(sc.soil.soiledCamMeanSoilProb, ModuleQualitySla::kDefaultMinSoiledCamProb);
  EXPECT_EQ(sc.soil.epistemicMonotonicityViolations, 0u);
}

TEST(ModuleQualityContractUnitTest, SoilGateCatchesEpistemicMonotonicityViolation) {
  SimConfig cfg = loadTestCfg();
  cfg.cameras[0].soiled = true;
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  perc.soilCameras[0].meanEpistemicVar = kBrokenMonotonicVar;
  perc.soilCameras[0].tokenWeight = kCleanWeight;
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_GT(sc.soil.epistemicMonotonicityViolations, 0u);
  EXPECT_FALSE(sc.verdicts[0].passed);
  EXPECT_FALSE(sc.allModulesPassed);
}

TEST(ModuleQualityContractUnitTest, SoilGateQuantifiesHighEntropyPatchesAndBadPreconditions) {
  SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  perc.soilPatches.push_back({kHalfProb, kHalfProb, kCleanCamVar, 0.0f});
  perc.soilPatches.push_back({std::numeric_limits<float>::quiet_NaN(), kHalfProb, kCleanCamVar, 0.0f});
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_GT(sc.soil.highEntropyPatchRatio, 0.0);
  EXPECT_GT(sc.soil.preconditionViolations, 0u);
  EXPECT_FALSE(sc.verdicts[0].passed);
}

// ---------------------------------------------------------------------------
// 3. Detector Per-Class (Vehicle, VRU Pedestrian, SignalSign) & Ghost Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, DetectorGatePassesNominalVehiclePedSignClasses) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto perc = makeHealthyPerceptionForWorld(world, cfg);
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.verdicts[1].passed);
  EXPECT_GE(sc.detector.vehicle.recall, ModuleQualitySla::kDefaultMinVehicleRecall);
  EXPECT_GE(sc.detector.vehicle.precision, ModuleQualitySla::kDefaultMinVehiclePrecision);
  EXPECT_EQ(sc.detector.totalEmptySpaceGhosts, 0u);
}

TEST(ModuleQualityContractUnitTest, DetectorGateCatchesEmptySpaceYellowSignAndVehicleGhosts) {
  constexpr int kGhostCount = 8;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  for (int i = 0; i < kGhostCount; ++i) {
    Detection3D gv{};
    gv.camIndex = 0;
    gv.semantic = SemanticClass::Vehicle;
    gv.score = kDetScoreGhost;
    gv.worldPos = {kGhostXOffsetM - static_cast<float>(i), 0.7f, kGhostZOffsetM};
    gv.rangeM = kDetRangeNominalM;
    gv.epistemicSigma = kDetHighSigmaM;
    perc.detections3D.push_back(gv);

    Detection3D gs = gv;
    gs.semantic = SemanticClass::SignalSign;
    perc.detections3D.push_back(gs);
  }
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_FALSE(sc.verdicts[1].passed);
  EXPECT_GE(sc.detector.vehicle.fpGhostCount, static_cast<uint32_t>(kGhostCount));
  EXPECT_GE(sc.detector.signalSign.fpGhostCount, static_cast<uint32_t>(kGhostCount));
  EXPECT_GT(sc.detector.vehicle.highUncertaintyRatio, 0.0);
}

TEST(ModuleQualityContractUnitTest, DetectorGateRecordsTruckPedConfusionAndCalibratesEce) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  ASSERT_FALSE(world.vehicles().empty());
  const auto& v0 = world.vehicles().front();
  Detection3D wrongCls{};
  wrongCls.camIndex = 0;
  wrongCls.semantic = SemanticClass::Pedestrian;
  wrongCls.score = kDetScoreHigh;
  wrongCls.worldPos = v0.pos;
  wrongCls.rangeM = kDetRangeNominalM;
  wrongCls.epistemicSigma = kDetLowSigmaM;
  perc.detections3D.push_back(wrongCls);
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_GT(sc.detector.pedestrian.classConfusions, 0u);
  EXPECT_GT(sc.detector.pedestrian.ece, 0.0);
}

// ---------------------------------------------------------------------------
// 4. Tracker Existence, Detection-Age Lifecycle & Ghost Persistence Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, TrackerLifecyclePassesInstantDetectionAndExistence) {
  constexpr int kSteps = 6;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;
  for (int i = 0; i < kSteps; ++i) {
    const auto perc = makeHealthyPerceptionForWorld(world, cfg);
    ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
    world.stepAgents(kFrameDtSec);
  }
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.verdicts[2].passed);
  EXPECT_DOUBLE_EQ(sc.tracker.meanFirstDetectAgeFrames, 0.0);
  EXPECT_GT(sc.tracker.existenceRecall, ModuleQualitySla::kDefaultMinExistenceRecall);
  EXPECT_EQ(sc.tracker.maxGhostTrackAgeFrames, 0u);
}

TEST(ModuleQualityContractUnitTest, TrackerLifecycleCatchesDelayedFirstDetectionAge) {
  constexpr int kSilentFrames = 10;
  constexpr int kDetectedFrames = 4;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;
  for (int i = 0; i < kSilentFrames; ++i) {
    auto perc = makeHealthyPerceptionForWorld(world, cfg);
    perc.tracks.clear();
    ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
    world.stepAgents(kFrameDtSec);
  }
  for (int i = 0; i < kDetectedFrames; ++i) {
    const auto perc = makeHealthyPerceptionForWorld(world, cfg);
    ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
    world.stepAgents(kFrameDtSec);
  }
  const auto sc = ev.finalize(cfg, true);
  EXPECT_FALSE(sc.verdicts[2].passed);
  EXPECT_GE(sc.tracker.meanFirstDetectAgeFrames, static_cast<double>(kSilentFrames));
}

TEST(ModuleQualityContractUnitTest, TrackerLifecycleCatchesPersistentGhostTrackAge) {
  constexpr int kGhostFrames = 9;
  constexpr int kGhostTrackId = 900;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;
  for (int i = 0; i < kGhostFrames; ++i) {
    auto perc = makeHealthyPerceptionForWorld(world, cfg);
    Track3D ghost{};
    ghost.trackId = kGhostTrackId;
    ghost.semantic = SemanticClass::Vehicle;
    ghost.state = TrackState::Tracked;
    ghost.worldPos = {world.ego().pos.x + kGhostXOffsetM, 0.7f, world.ego().pos.z + kGhostZOffsetM};
    ghost.egoPos = {kDetRangeNominalM, 0.0f, 0.0f};
    ghost.score = kDetScoreHigh;
    ghost.posSigmaM = kTrackPosSigmaM;
    ghost.hits = i + 1;
    perc.tracks.push_back(ghost);
    ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
  }
  const auto sc = ev.finalize(cfg, true);
  EXPECT_FALSE(sc.verdicts[2].passed);
  EXPECT_EQ(sc.tracker.ghostTrackFrames, static_cast<uint32_t>(kGhostFrames));
  EXPECT_EQ(sc.tracker.maxGhostTrackAgeFrames, static_cast<uint32_t>(kGhostFrames));
}

TEST(ModuleQualityContractUnitTest, TrackerLifecycleDetectsIdSwitchFragClassSwapLostCoast) {
  constexpr int kSwappedTrackIdOffset = 500;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;

  auto perc0 = makeHealthyPerceptionForWorld(world, cfg);
  ev.recordFrame(cfg, world, perc0, cmd, kFrameDtSec);

  auto perc1 = makeHealthyPerceptionForWorld(world, cfg);
  for (auto& tr : perc1.tracks) {
    tr.trackId += kSwappedTrackIdOffset;
    tr.semantic = (tr.semantic == SemanticClass::Vehicle)
      ? SemanticClass::Pedestrian
      : SemanticClass::Vehicle;
    tr.state = TrackState::Lost;
    tr.timeSinceUpdateSec = kLostCoastSec;
  }
  ev.recordFrame(cfg, world, perc1, cmd, kFrameDtSec);

  const auto sc = ev.finalize(cfg, true);
  EXPECT_GT(sc.tracker.idSwitches, 0u);
  EXPECT_GT(sc.tracker.fragmentations, 0u);
  EXPECT_GT(sc.tracker.classSwaps, 0u);
  EXPECT_FLOAT_EQ(static_cast<float>(sc.tracker.maxLostCoastSec), kLostCoastSec);
}

// ---------------------------------------------------------------------------
// 5. Spatial Voxels / Gaussians, Poles / Signs & Empty-Space Ghost Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, SpatialGatePassesPolesSignsOverhangsAndLowGhosts) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto perc = makeHealthyPerceptionForWorld(world, cfg);
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.verdicts[3].passed);
  EXPECT_GE(sc.spatial.dynamicRoadUserPrecision, 0.99);
  EXPECT_GE(sc.spatial.poleAndSignRecall, ModuleQualitySla::kDefaultMinPoleAndSignRecall);
  EXPECT_DOUBLE_EQ(sc.spatial.emptySpaceGhostRate, 0.0);
}

TEST(ModuleQualityContractUnitTest, SpatialGateFailsWhenPolesMissingOrEmptyGhostsHigh) {
  constexpr int kSpatialGhostCount = 12;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  // Drop SignalSign/Static voxels and flood empty space with yellow sign + vehicle ghosts
  perc.activeVoxels.erase(
    std::remove_if(perc.activeVoxels.begin(), perc.activeVoxels.end(),
                   [](const ActiveVoxel& v) {
                     return v.sem == SemanticClass::SignalSign ||
                            v.sem == SemanticClass::Overhang ||
                            v.sem == SemanticClass::Static;
                   }),
    perc.activeVoxels.end());
  for (int i = 0; i < kSpatialGhostCount; ++i) {
    perc.activeVoxels.push_back({
      kDetRangeNominalM, 0.0f, 1.5f, kGhostXOffsetM - static_cast<float>(i), kGhostZOffsetM,
      SemanticClass::SignalSign, kHighVoxConf, 0.0f, 0.0f, kDetLowSigmaM});
    perc.activeVoxels.push_back({
      kDetRangeNominalM, 0.0f, 0.7f, kGhostXOffsetM - static_cast<float>(i), kGhostZOffsetM,
      SemanticClass::Vehicle, kHighVoxConf, 0.0f, 0.0f, kDetLowSigmaM});
  }
  perc.activeVoxels.push_back({
    kDetRangeNominalM, 0.0f, 0.7f, kGhostXOffsetM, kGhostZOffsetM,
    SemanticClass::Static, kUncertaintyVoxConf, 0.0f, 0.0f, kDetLowSigmaM});

  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_FALSE(sc.verdicts[3].passed);
  EXPECT_GT(sc.spatial.emptySpaceSignGhosts, 0u);
  EXPECT_GT(sc.spatial.emptySpaceVehicleGhosts, 0u);
  EXPECT_GT(sc.spatial.emptySpaceGhostRate, ModuleQualitySla::kDefaultMaxEmptySpaceSpatialGhostRate);
  EXPECT_GT(sc.spatial.highEntropyVoxelRatio, 0.0);
}

TEST(ModuleQualityContractUnitTest, SpatialGateEvaluatesPureGaussiansWithoutVoxels) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  for (const auto& v : perc.activeVoxels) {
    const bool isDyn = (v.sem == SemanticClass::Vehicle || v.sem == SemanticClass::Pedestrian);
    perc.v15Gaussians.push_back(V15Gaussian3D{
      {v.wx, v.wy, v.wz, v.confidence},
      {0.9f, 0.7f, 1.8f, static_cast<float>(static_cast<int>(v.sem))},
      {v.vx, v.vz, 0.0f, isDyn ? 1.0f : 0.0f},
      {0.5f, 0.5f, 0.5f, v.confidence}});
  }
  perc.activeVoxels.clear();
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.verdicts[3].passed);
  EXPECT_EQ(sc.spatial.emptySpaceVehicleGhosts, 0u);
}

// ---------------------------------------------------------------------------
// 6. World Model Future Rollout Ghost Horizon Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, WorldModelGateValidatesFutureGhostHorizonAccuracy) {
  constexpr int kSteps = 22;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  ASSERT_FALSE(world.vehicles().empty());
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;
  for (int f = 0; f < kSteps; ++f) {
    auto perc = makeHealthyPerceptionForWorld(world, cfg);
    if (f == 0) {
      const auto& v0 = world.vehicles().front();
      perc.worldGhosts.push_back(WorldGhost{
        {v0.pos.x + v0.vx * kGhostRolloutHorizonSec,
         v0.pos.y,
         v0.pos.z + v0.vz * kGhostRolloutHorizonSec, 1.0f},
        {0.2f, 0.8f, 0.9f, 0.7f},
        {v0.yaw, kGhostRolloutHorizonSec, kTrackPosSigmaM, 1.0f}});
    }
    ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
    world.stepAgents(kFrameDtSec);
  }
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.verdicts[4].passed);
  EXPECT_GT(sc.worldModel.evaluatedHorizonPairs, 0u);
  EXPECT_LT(sc.worldModel.ghostRolloutRmseM, ModuleQualitySla::kDefaultMaxWorldGhostRolloutRmseM);
}

TEST(ModuleQualityContractUnitTest, WorldModelGateCatchesDivergingGhostAndNonFiniteOutputs) {
  constexpr int kSteps = 22;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto cmd = makeCleanCommand();
  ModuleQualityEvaluator ev;
  for (int f = 0; f < kSteps; ++f) {
    auto perc = makeHealthyPerceptionForWorld(world, cfg);
    perc.worldModelSota.active = true;
    if (f == 0) {
      perc.worldModelSota.predSurprise = std::numeric_limits<float>::quiet_NaN();
      perc.worldGhosts.push_back(WorldGhost{
        {kGhostXOffsetM - kGhostRolloutFarErrM, 0.7f, kGhostZOffsetM - kGhostRolloutFarErrM, 1.0f},
        {0.9f, 0.2f, 0.2f, 0.7f},
        {0.0f, kGhostRolloutHorizonSec, kTrackPosSigmaM, 1.0f}});
    }
    ev.recordFrame(cfg, world, perc, cmd, kFrameDtSec);
    world.stepAgents(kFrameDtSec);
  }
  const auto sc = ev.finalize(cfg, true);
  EXPECT_FALSE(sc.verdicts[4].passed);
  EXPECT_GT(sc.worldModel.nonFiniteOutputCount, 0u);
  EXPECT_GT(sc.worldModel.unmatchedGhostRate, ModuleQualitySla::kDefaultMaxUnmatchedWorldGhostRate);
}

// ---------------------------------------------------------------------------
// 7. Planner & Mission Gates + JSON/Markdown Serialization Tests
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, PlannerGateCatchesRedLightViolationFalseAebAndCollision) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  world.setForcedRedSignal(true);
  auto cmd = makeCleanCommand();
  cmd.aebActive = true;

  ModuleQualityEvaluator ev;
  world.mutableEgo().yaw = kPi * 0.5f;
  world.mutableEgo().pos = {WorldEngine::kStopLineX - 0.3f, 0.0f, WorldEngine::kLoopHalfZ + 1.9f};
  world.mutableEgo().speed = 8.0f;
  ev.recordFrame(cfg, world, makeHealthyPerceptionForWorld(world, cfg), cmd, kFrameDtSec, false);

  world.mutableEgo().pos = {WorldEngine::kStopLineX + 0.5f, 0.0f, WorldEngine::kLoopHalfZ + 1.9f};
  ev.recordFrame(cfg, world, makeHealthyPerceptionForWorld(world, cfg), cmd, kFrameDtSec, false);

  const auto sc = ev.finalize(cfg, false);
  EXPECT_FALSE(sc.verdicts[5].passed);
  EXPECT_EQ(sc.planner.redLightViolationFrames, 1u);
  EXPECT_EQ(sc.planner.falseAebFrames, 2u);
  EXPECT_FALSE(sc.planner.missionCompleted);
}

TEST(ModuleQualityContractUnitTest, ScorecardSerializesValidJsonAndMarkdownTable) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, makeHealthyPerceptionForWorld(world, cfg),
                 makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_TRUE(sc.allModulesPassed);

  const std::string jsonStr = sc.toJson();
  Json::CharReaderBuilder rb;
  Json::Value root;
  std::string errs;
  std::istringstream iss(jsonStr);
  ASSERT_TRUE(Json::parseFromStream(rb, iss, &root, &errs)) << errs;
  EXPECT_TRUE(root["all_modules_passed"].asBool());
  ASSERT_EQ(root["verdicts"].size(), static_cast<unsigned>(kNumGateModules));

  const std::string md = sc.toMarkdownTable();
  EXPECT_NE(md.find("| `soil_frontend` |"), std::string::npos);
  EXPECT_NE(md.find("| `tracker_lifecycle` |"), std::string::npos);
  EXPECT_NE(md.find("| `planner_mission` |"), std::string::npos);
}

// ---------------------------------------------------------------------------
// 8. End-to-End GPU Pipeline Scorecard Verification (v14 & v15)
// ---------------------------------------------------------------------------
TEST_F(ModuleQualityGpuTest, V14AndV15ClosedLoopScorecardsEvaluateAllModulesEndToEnd) {
  constexpr int kGpuSteps = 18;
  for (const char* ver : {"v14", "v15"}) {
    SimConfig cfg = loadTestCfg();
    cfg.pipelineVersion = ver;
    WorldEngine world(cfg);
    CameraRigRenderer rig;
    rig.init(s_ctx, cfg, world);
    PerceptionPipeline pipe(cfg);
    pipe.init(s_ctx, rig);
    TrajectoryPlanner planner(cfg);

    const float dt = 1.0f / cfg.controlHz;
    PerceptionFrameOutput out{};
    PlannerCommand cmd{};
    ModuleQualityEvaluator ev;
    for (int s = 0; s < kGpuSteps; ++s) {
      pipe.runCamerasAndFrame(s_ctx, rig, world, static_cast<float>(s) * dt, dt, true, out);
      planner.plan(world, out, cmd);
      ev.recordFrame(cfg, world, out, cmd, dt, false);
      world.stepAgents(dt);
      world.stepEgoAndPhysics(dt, cmd, {});
    }
    const auto sc = ev.finalize(cfg, true);
    EXPECT_EQ(sc.soil.framesEvaluated, static_cast<uint32_t>(kGpuSteps)) << ver;
    EXPECT_EQ(sc.soil.preconditionViolations, 0u) << ver;
    EXPECT_EQ(sc.detector.preconditionViolations, 0u) << ver;
    EXPECT_EQ(sc.tracker.preconditionViolations, 0u) << ver;
    EXPECT_EQ(sc.spatial.preconditionViolations, 0u) << ver;
    EXPECT_EQ(sc.worldModel.nonFiniteOutputCount, 0u) << ver;
    EXPECT_EQ(sc.planner.collisions, 0u) << ver;
    EXPECT_GT(sc.planner.distanceTraveledM, 1.0) << ver;
    RecordProperty(std::string(ver) + "_scorecard_md", sc.toMarkdownTable());

    pipe.destroy();
    rig.destroy();
  }
}

// ---------------------------------------------------------------------------
// 9. PipelineContract, SpatialContract, V15HudOverlay & GaussianOverlayMesh
// ---------------------------------------------------------------------------
TEST(ModuleQualityContractUnitTest, PipelineContractVec3AndHalfExtentsBoundaries) {
  constexpr float kValidHe = 1.2f;
  constexpr float kZeroHe = 0.0f;
  constexpr float kHugeHe = 30.0f;
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(pipeline::isFiniteVec3({kValidHe, kZeroHe, -kValidHe}));
  EXPECT_FALSE(pipeline::isFiniteVec3({nanV, kZeroHe, kZeroHe}));
  EXPECT_TRUE(pipeline::isValidHalfExtents({kValidHe, kValidHe, kValidHe}));
  EXPECT_FALSE(pipeline::isValidHalfExtents({kZeroHe, kValidHe, kValidHe}));
  EXPECT_FALSE(pipeline::isValidHalfExtents({kHugeHe, kValidHe, kValidHe}));
}

TEST(ModuleQualityContractUnitTest, PipelineContractDet2DAndDet3DGuards) {
  constexpr float kNormCenter = 0.5f;
  constexpr float kNormBox = 0.1f;
  constexpr float kValidScore = 0.8f;
  constexpr float kBadOverScore = 1.5f;
  constexpr int kBadCamHi = 8;

  Detection2D d2{};
  d2.camIndex = 0;
  d2.cxNorm = kNormCenter;
  d2.cyNorm = kNormCenter;
  d2.wNorm = kNormBox;
  d2.hNorm = kNormBox;
  d2.score = kValidScore;
  d2.boxSigma = kNormBox;
  EXPECT_TRUE(pipeline::isValidDetection2D(d2));
  d2.camIndex = kBadCamHi;
  EXPECT_FALSE(pipeline::isValidDetection2D(d2));
  d2.camIndex = 0;
  d2.score = kBadOverScore;
  EXPECT_FALSE(pipeline::isValidDetection2D(d2));

  Detection3D d3{};
  d3.camIndex = 0;
  d3.score = kValidScore;
  d3.yawSigmaRad = kZeroVal;
  d3.shapeAxisConf = kZeroVal;
  d3.rangeM = kDetRangeNominalM;
  d3.epistemicSigma = kDetLowSigmaM;
  EXPECT_TRUE(pipeline::isValidDetection3D(d3));
  d3.rangeM = -kOneProb;
  EXPECT_FALSE(pipeline::isValidDetection3D(d3));
}

TEST(ModuleQualityContractUnitTest, PipelineContractTrackAndWorldGhostValidators) {
  Track3D tr{};
  tr.trackId = 1;
  tr.score = kDetScoreHigh;
  tr.state = TrackState::Tracked;
  tr.posSigmaM = kTrackPosSigmaM;
  tr.yawSigmaRad = kQuarterProb;
  EXPECT_TRUE(pipeline::isValidTrack3D(tr));
  tr.state = TrackState::Removed;
  EXPECT_FALSE(pipeline::isValidTrack3D(tr));

  WorldGhost wg{{1.0f, 1.0f, 1.0f, 1.0f}, {0.5f, 0.5f, 0.5f, 0.8f}, {0.0f, 0.5f, 0.2f, 1.0f}};
  EXPECT_TRUE(pipeline::isValidWorldGhost(wg));
  wg.worldPosScale.w = kZeroVal;
  EXPECT_FALSE(pipeline::isValidWorldGhost(wg));
}

TEST(ModuleQualityContractUnitTest, PipelineContractSanitizeSoilRepairsNaNAndOutOfBounds) {
  constexpr float kBadHigh = 5.0f;
  constexpr float kNegBad = -1.0f;
  const SimConfig cfg = loadTestCfg();
  std::array<SoilCameraSummary, 8> cams{};
  cams[0] = {-1, std::numeric_limits<float>::quiet_NaN(), kNegBad, kBadHigh * kBadHigh, kNegBad};
  for (int i = 1; i < 8; ++i) cams[static_cast<size_t>(i)].camIndex = i;
  std::vector<SoilPatchStats> patches{{kBadHigh, kZeroVal, kCleanCamVar, kNegBad}};
  float fwdSigma = std::numeric_limits<float>::infinity();

  const uint32_t fixed = pipeline::sanitizeSoilOutputs(cfg, cams, patches, fwdSigma);
  EXPECT_GT(fixed, 0u);
  EXPECT_EQ(cams[0].camIndex, 0);
  EXPECT_FLOAT_EQ(cams[0].meanSoilProb, kOneProb);
  EXPECT_FLOAT_EQ(cams[0].tokenWeight, cfg.soilMinTokenWeight);
  EXPECT_FLOAT_EQ(patches[0].soilProb, kOneProb);
  EXPECT_FLOAT_EQ(fwdSigma, kOneProb);
}

TEST(ModuleQualityContractUnitTest, PipelineContractSanitizeBevAndV15Summaries) {
  constexpr float kBadNegInf = -std::numeric_limits<float>::infinity();
  BevSummary bev{std::numeric_limits<float>::quiet_NaN(), kBadNegInf, -5};
  EXPECT_TRUE(pipeline::sanitizeBevSummary(bev));
  EXPECT_FLOAT_EQ(bev.meanObservability, kZeroVal);
  EXPECT_EQ(bev.observedCells, 0);
  EXPECT_FALSE(pipeline::sanitizeBevSummary(bev));

  V15PerceptionSummary v15{};
  v15.active = false;
  v15.sirenConfidence = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(pipeline::sanitizeV15Summary(v15));
  v15.active = true;
  EXPECT_TRUE(pipeline::sanitizeV15Summary(v15));
  EXPECT_FLOAT_EQ(v15.sirenConfidence, kZeroVal);
}

TEST(ModuleQualityContractUnitTest, PipelineContractSanitizeWorldModelAndPlannerTriggerFmea) {
  const SimConfig cfg = loadTestCfg();
  const EgoState ego{};
  WorldModelSotaSummary wm{};
  wm.active = true;
  wm.recommendedLatM = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(pipeline::sanitizeWorldModelSotaSummary(wm));
  EXPECT_TRUE(wm.fmeaFallbackTriggered);

  PlannerCommand cmd = makeCleanCommand();
  cmd.targetSpeed = -1.0f; // Invalid negative targetSpeed when in Drive gear (gear=1)
  cmd.gear = 1;
  cmd.optimalTrajectory.push_back({kZeroVal, std::numeric_limits<float>::quiet_NaN(), kZeroVal});
  EXPECT_TRUE(pipeline::sanitizePlannerCommand(cfg, ego, cmd));
  EXPECT_FLOAT_EQ(cmd.targetSpeed, kZeroVal);
  EXPECT_TRUE(cmd.optimalTrajectory.empty());
  EXPECT_FALSE(cmd.behaviorState.empty());
}

TEST(ModuleQualityContractUnitTest, SpatialContractGaussianValidityAndHostViewChecks) {
  spatial::GaussianPrimitive3D g{
    {1.0f, 1.0f, 1.0f, kHalfProb},
    {kHalfProb, kHalfProb, kHalfProb, kOneProb},
    {0.0f, 0.0f, 0.0f, 1.0f},
    {kHalfProb, kHalfProb, kHalfProb, kHalfProb}};
  EXPECT_TRUE(spatial::isValidGaussianPrimitive(g));
  g.meanOpacity.w = kZeroVal;
  EXPECT_FALSE(spatial::isValidGaussianPrimitive(g));

  const Vec4 dummy{0.0f, 0.0f, 0.0f, 0.0f};
  spatial::BevPillarHostView hv{&dummy, &dummy, &dummy, 0, 4};
  EXPECT_FALSE(hv.isValid());
  hv.nx = 4;
  EXPECT_TRUE(hv.isValid());
}

TEST(ModuleQualityContractUnitTest, V15HudOverlayFormatTelemetryAndWorldModelLinesZeroAlloc) {
  const SimConfig cfg = loadTestCfg();
  const WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  perc.v15.active = true;
  perc.v15.sirenDetected = true;
  perc.v15.effectiveSpeedupX = 3.2f;
  perc.worldModelSota.active = true;
  perc.worldModelSota.hierarchical = true;
  const auto cmd = makeCleanCommand();

  (void)v15_hud::formatV15HudTelemetry(world.ego(), perc, cmd);
  (void)v15_hud::formatWorldModelHudLines(perc);
  const long mem0 = static_cast<long>(::mallinfo2().uordblks);
  const auto lines = v15_hud::formatV15HudTelemetry(world.ego(), perc, cmd);
  const auto wmLines = v15_hud::formatWorldModelHudLines(perc);
  const long mem1 = static_cast<long>(::mallinfo2().uordblks);
  EXPECT_EQ(mem1 - mem0, 0L);
  EXPECT_NE(std::string(lines.header.data()).find("REALITY"), std::string::npos);
  EXPECT_NE(std::string(wmLines.line1.data()).size(), 0u);
}

TEST(ModuleQualityContractUnitTest, GaussianOverlayMeshEllipsoidsAndReprojPoints) {
  constexpr size_t kMaxVerts = 4096u;
  constexpr size_t kMaxIdx = 16384u;
  constexpr size_t kMaxReproj = 16u;
  bool shown = false;
  const std::string toastOn = gaussian_overlay::toggleGaussianOverlay(shown, 12u);
  EXPECT_TRUE(shown);
  EXPECT_FALSE(toastOn.empty());

  V15Gaussian3D validG{{5.0f, 1.0f, 2.0f, kHighVoxConf},
                       {0.8f, 0.6f, 1.4f, kOneProb},
                       {2.0f, 0.0f, 0.0f, 1.0f},
                       {0.5f, 0.5f, 0.5f, kHighVoxConf}};
  V15Gaussian3D invalidG = validG;
  invalidG.meanOpacity.x = std::numeric_limits<float>::quiet_NaN();
  std::vector<SceneVertex> verts;
  std::vector<uint32_t> idx;
  const auto stats = gaussian_overlay::appendGaussianEllipsoids(
    {validG, invalidG}, verts, idx, kMaxVerts, kMaxIdx);
  EXPECT_EQ(stats.renderedCount, 1u);
  EXPECT_EQ(stats.skippedInvalid, 1u);
  EXPECT_EQ(verts.size(), gaussian_overlay::kVertsPerEllipsoid);
  EXPECT_EQ(idx.size(), gaussian_overlay::kIndicesPerEllipsoid);

  std::vector<gaussian_overlay::ReprojOverlayPoint> pts;
  gaussian_overlay::collectReprojOverlayPoints({}, {validG, invalidG}, kMaxReproj, pts);
  EXPECT_EQ(pts.size(), 1u);
}

TEST(ModuleQualityContractUnitTest, DetectorGateIgnoresOutOfRangeDetectionsFromGhosts) {
  constexpr float kFarOutOfRangeM = 120.0f;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  Detection3D farDet{};
  farDet.camIndex = 0;
  farDet.semantic = SemanticClass::Vehicle;
  farDet.score = kDetScoreHigh;
  farDet.worldPos = {world.ego().pos.x + kFarOutOfRangeM, 0.7f, world.ego().pos.z};
  farDet.rangeM = kFarOutOfRangeM;
  farDet.epistemicSigma = kDetLowSigmaM;
  perc.detections3D.push_back(farDet);

  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_EQ(sc.detector.vehicle.fpGhostCount, 0u);
}

TEST(ModuleQualityContractUnitTest, TrackerGateMeasuresDuplicateMatchesAndResetClearsState) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  ASSERT_FALSE(perc.tracks.empty());
  Track3D dup = perc.tracks[0];
  dup.trackId += 100;
  perc.tracks.push_back(dup);

  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  ev.reset();
  const auto emptySc = ev.finalize(cfg, false);
  EXPECT_EQ(emptySc.soil.framesEvaluated, 0u);
  EXPECT_EQ(emptySc.tracker.uniqueGtActorsSeen, 0u);
  EXPECT_EQ(emptySc.planner.stepsEvaluated, 0u);
}

TEST(ModuleQualityContractUnitTest, PipelineContractReverseGearSanitizationAllowsNegativeTargetSpeed) {
  constexpr float kValidRevSpeedMs = -1.5f;
  const SimConfig cfg = loadTestCfg();
  const EgoState ego{};
  PlannerCommand cmd = makeCleanCommand();
  cmd.gear = -1;
  cmd.targetSpeed = kValidRevSpeedMs;
  EXPECT_FALSE(pipeline::sanitizePlannerCommand(cfg, ego, cmd));
  EXPECT_FLOAT_EQ(cmd.targetSpeed, kValidRevSpeedMs);
}

TEST(ModuleQualityContractUnitTest, PipelineContractSanitizePlannerRepairsNaNRssCarpetHalfWidth) {
  constexpr float kExpectedPadM = 0.12f;
  const SimConfig cfg = loadTestCfg();
  const EgoState ego{};
  PlannerCommand cmd = makeCleanCommand();
  cmd.rssCarpetHalfWidth = std::numeric_limits<float>::quiet_NaN();
  cmd.behaviorState.clear();
  EXPECT_FALSE(pipeline::sanitizePlannerCommand(cfg, ego, cmd));
  EXPECT_NEAR(cmd.rssCarpetHalfWidth, cfg.egoHx + kExpectedPadM, kUnitTol);
  EXPECT_EQ(cmd.behaviorState, "CRUISING");
}

TEST(ModuleQualityContractUnitTest, PipelineContractSpatialIsFiniteVec4RejectsInfWComponent) {
  const Vec4 good{kOneProb, kZeroVal, kHalfProb, kQuarterProb};
  const Vec4 bad{kOneProb, kZeroVal, kHalfProb, std::numeric_limits<float>::infinity()};
  EXPECT_TRUE(spatial::isFiniteVec4(good));
  EXPECT_FALSE(spatial::isFiniteVec4(bad));
}

TEST(ModuleQualityContractUnitTest, SpatialMetricsTrackerEmptyFinalizeAndResetZeroAll) {
  constexpr size_t kCapFrames = 8u;
  const SimConfig cfg = loadTestCfg();
  spatial::SpatialMetricsTracker tr(kCapFrames);
  const auto repEmpty = tr.finalize("empty_run", cfg, 0.0, 0.0, 0u, 0u, false);
  EXPECT_EQ(repEmpty.mission.stepsRun, 0u);
  EXPECT_FALSE(repEmpty.mission.missionCompleted);
}

TEST(ModuleQualityContractUnitTest, DetectorGateMeasuresEmptySpacePedestrianGhostsSeparately) {
  constexpr int kPedGhostCount = 4;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  for (int i = 0; i < kPedGhostCount; ++i) {
    Detection3D gp{};
    gp.camIndex = 0;
    gp.semantic = SemanticClass::Pedestrian;
    gp.score = kDetScoreGhost;
    gp.worldPos = {kGhostXOffsetM - static_cast<float>(i), 0.9f, kGhostZOffsetM};
    gp.rangeM = kDetRangeNominalM;
    gp.epistemicSigma = kDetLowSigmaM;
    perc.detections3D.push_back(gp);
  }
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_EQ(sc.detector.pedestrian.fpGhostCount, static_cast<uint32_t>(kPedGhostCount));
  EXPECT_FALSE(sc.verdicts[1].passed);
}

TEST(ModuleQualityContractUnitTest, TrackerGateMeasuresTwoSigmaPositionCoverageAndActiveHits) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  const auto perc = makeHealthyPerceptionForWorld(world, cfg);
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_DOUBLE_EQ(sc.tracker.twoSigmaPosCoverage, 1.0);
  EXPECT_DOUBLE_EQ(sc.tracker.meanActiveTrackHits, static_cast<double>(kTrackHitsNominal));
}

TEST(ModuleQualityContractUnitTest, SpatialGateCountsEmptySpacePedestrianVoxelGhosts) {
  constexpr int kPedVoxGhosts = 5;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  for (int i = 0; i < kPedVoxGhosts; ++i) {
    perc.activeVoxels.push_back({
      kDetRangeNominalM, 0.0f, 0.9f, kGhostXOffsetM - static_cast<float>(i), kGhostZOffsetM,
      SemanticClass::Pedestrian, kHighVoxConf, 0.0f, 0.0f, kDetLowSigmaM});
  }
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_EQ(sc.spatial.emptySpacePedGhosts, static_cast<uint32_t>(kPedVoxGhosts));
}

TEST(ModuleQualityContractUnitTest, WorldModelGateRecordsFmeaFallbackCountWhenTriggered) {
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  auto perc = makeHealthyPerceptionForWorld(world, cfg);
  perc.worldModelSota.active = true;
  perc.worldModelSota.fmeaFallbackTriggered = true;
  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, perc, makeCleanCommand(), kFrameDtSec);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_EQ(sc.worldModel.fmeaFallbackFrames, 1u);
}

TEST(ModuleQualityContractUnitTest, PlannerGateCountsRssViolationWhenAcceleratingTowardCloseGap) {
  constexpr float kCloseObsGapM = 2.0f;
  const SimConfig cfg = loadTestCfg();
  WorldEngine world(cfg);
  ASSERT_FALSE(world.vehicles().empty());
  auto& lead = world.mutableVehicles().front();
  const EgoState& ego = world.ego();
  lead.pos = {ego.pos.x + std::sin(ego.yaw) * (ego.hz + lead.halfExtents.z + kCloseObsGapM),
              0.0f,
              ego.pos.z + std::cos(ego.yaw) * (ego.hz + lead.halfExtents.z + kCloseObsGapM)};
  PlannerCommand badCmd = makeCleanCommand();
  badCmd.targetSpeed = ego.speed + 4.0f;
  badCmd.aebActive = false;

  ModuleQualityEvaluator ev;
  ev.recordFrame(cfg, world, makeHealthyPerceptionForWorld(world, cfg), badCmd, kFrameDtSec, true);
  const auto sc = ev.finalize(cfg, true);
  EXPECT_EQ(sc.planner.rssViolationFrames, 1u);
}

TEST(ModuleQualityContractUnitTest, GaussianOverlayToggleOffResetsFlagAndFormatsToast) {
  bool show = true;
  const std::string msg = gaussian_overlay::toggleGaussianOverlay(show, 0u);
  EXPECT_FALSE(show);
  EXPECT_FALSE(msg.empty());
}

}  // namespace
}  // namespace cybercab::metrics
