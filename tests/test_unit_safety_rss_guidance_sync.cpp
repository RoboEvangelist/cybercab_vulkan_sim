#include "core/VulkanPipeline.hpp"
#include "core/VulkanUtils.hpp"
#include "planning/RssCorridor.hpp"
#include "planning/SafetyCommon.hpp"
#include "planning/SimulationSync.hpp"
#include "planning/sota/WorldModelGuidance.hpp"
#include "planning/v15/AutoregSafety.hpp"
#include <gtest/gtest.h>
#include <malloc.h>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace cybercab {
namespace {

constexpr float kTol = 1e-4f;
constexpr float kLooseTol = 0.05f;
constexpr float kBlindSoilProb = 0.85f;
constexpr float kBlindSoilWt = 0.20f;
constexpr float kCleanSoilProb = 0.05f;
constexpr float kCleanSoilWt = 0.96f;
constexpr float kSpeedVal = 10.0f;
constexpr float kLatOffsetTestM = -1.9f;
constexpr float kCorrLookaheadM = 24.0f;
constexpr float kCorrMaxLenM = 20.0f;
constexpr float kWheelbaseM = 2.65f;
constexpr float kSteerAngleTestRad = 0.25f;
constexpr float kSteerLeftTargetLat = 1.9f;
constexpr float kSteerRightTargetLat = -1.9f;
constexpr float kLineLenM = 10.0f;
constexpr float kProjBeforeX = -3.0f;
constexpr float kProjPastZ = 14.0f;
constexpr float kProjLatOffsetX = 2.5f;
constexpr size_t kResampleCount = 11u;
constexpr float kSubDt = 1.0f / 36.0f;
constexpr float kMaxFrameDt = 0.05f;
constexpr float kHalfSubDt = kSubDt * 0.5f;
constexpr float kMultiStepRawDt = 0.06f;
constexpr float kVehHx = 1.0f;
constexpr float kVehHz = 2.0f;
constexpr float kLongSpeedRef = 10.5f;
constexpr float kHighRevGap = 30.0f;
constexpr float kTinyGapM = 2.0f;
constexpr float kHighSurpriseVal = 2.5f;
constexpr float kZeroVal = 0.0f;

long heapBytes() { return static_cast<long>(::mallinfo2().uordblks); }

SimConfig loadCfg() {
  return SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
}

// ---------------------------------------------------------------------------
// 1. SafetyCommon.hpp
// ---------------------------------------------------------------------------
TEST(UnitSafetyRssGuidanceSyncTest, SoilCameraBlindedAndForwardRedundancyLost) {
  std::array<SoilCameraSummary, 8> cams{};
  for (int c = 0; c < 8; ++c) {
    cams[static_cast<size_t>(c)] = {c, kCleanSoilProb, kCleanSoilWt, 0.04f, 0.0f};
  }
  EXPECT_FALSE(safety::isCameraBlinded(cams[0]));
  cams[3].meanSoilProb = kBlindSoilProb;
  cams[3].tokenWeight = kBlindSoilWt;
  cams[4].meanSoilProb = kBlindSoilProb;
  cams[4].tokenWeight = kBlindSoilWt;
  EXPECT_EQ(safety::countSoiledForwardCameras(cams), 0);
  EXPECT_FALSE(safety::isForwardSoilRedundancyLost(cams));

  cams[0].meanSoilProb = kBlindSoilProb;
  cams[0].tokenWeight = kBlindSoilWt;
  cams[1].meanSoilProb = kBlindSoilProb;
  cams[1].tokenWeight = kBlindSoilWt;
  EXPECT_EQ(safety::countSoiledForwardCameras(cams), 2);
  EXPECT_FALSE(safety::isForwardSoilRedundancyLost(cams));

  cams[2].meanSoilProb = kBlindSoilProb;
  cams[2].tokenWeight = kBlindSoilWt;
  EXPECT_EQ(safety::countSoiledForwardCameras(cams), 3);
  EXPECT_TRUE(safety::isForwardSoilRedundancyLost(cams));
}

TEST(UnitSafetyRssGuidanceSyncTest, LongitudinalSpeedLateralOffsetAndAssignBehaviorZeroAlloc) {
  const Vec3 vel{kSpeedVal, 0.0f, 0.0f};
  EXPECT_FLOAT_EQ(safety::signedLongitudinalSpeed(vel, 1.0f, 0.0f), kSpeedVal);
  EXPECT_FLOAT_EQ(safety::signedLongitudinalSpeed(vel, -1.0f, 0.0f), -kSpeedVal);

  const SimConfig cfg = loadCfg();
  const WorldEngine world(cfg);
  float uOut = 0.0f;
  Vec3 tanOut{};
  const float lat = safety::roadLateralOffsetM(world, world.ego().pos, &uOut, &tanOut);
  EXPECT_NEAR(lat, kLatOffsetTestM, kLooseTol * 4.0f);
  EXPECT_GT(tanOut.norm(), 0.99f);

  std::string behavior = "CRUISING";
  behavior.reserve(32u);
  const long m0 = heapBytes();
  safety::assignBehaviorString(behavior, "VERY_LONG_YIELDING_PEDESTRIAN_MUD_MRM_STATE");
  safety::assignBehaviorString(behavior, nullptr);
  const long m1 = heapBytes();
  EXPECT_EQ(behavior, "CRUISING");
  EXPECT_EQ(m1 - m0, 0L);
}

// ---------------------------------------------------------------------------
// 2. RssCorridor.hpp
// ---------------------------------------------------------------------------
TEST(UnitSafetyRssGuidanceSyncTest, SampleAndBuildRssCorridorAutoVsManualBicycleArc) {
  const SimConfig cfg = loadCfg();
  const WorldEngine world(cfg);
  const EgoState& ego = world.ego();
  const auto& cl = world.centerline();
  const float loopLen = cl.getLength();

  const Vec3 pStart = rss::sampleRoadCorridorPoint(
    cl, loopLen, ego.loopProgressU, kCorrLookaheadM,
    kSteerRightTargetLat, kSteerLeftTargetLat, 0.0f, 0.0f);
  const Vec3 pEnd = rss::sampleRoadCorridorPoint(
    cl, loopLen, ego.loopProgressU, kCorrLookaheadM,
    kSteerRightTargetLat, kSteerLeftTargetLat, kCorrLookaheadM, kCorrLookaheadM);
  EXPECT_GT((pEnd - pStart).norm(), kCorrMaxLenM);

  std::vector<Vec3> ptsAuto, ptsMan;
  std::vector<float> cumAuto, cumMan;
  rss::buildRssCorridorPoints(
    ego, cl, loopLen, ego.loopProgressU, kCorrLookaheadM,
    kSteerRightTargetLat, kSteerLeftTargetLat, kWheelbaseM, false,
    kCorrMaxLenM, ptsAuto, cumAuto);
  EXPECT_EQ(ptsAuto.size(), cumAuto.size());
  ASSERT_GE(cumAuto.size(), 4u);
  for (size_t i = 1u; i < cumAuto.size(); ++i) {
    EXPECT_GE(cumAuto[i], cumAuto[i - 1u]);
  }

  EgoState steered = ego;
  steered.steerAngle = kSteerAngleTestRad;
  rss::buildRssCorridorPoints(
    steered, cl, loopLen, ego.loopProgressU, kCorrLookaheadM,
    kSteerRightTargetLat, kSteerLeftTargetLat, kWheelbaseM, true,
    kCorrMaxLenM, ptsMan, cumMan);
  EXPECT_EQ(ptsMan.size(), cumMan.size());
  EXPECT_NE(ptsMan.back().x, ptsAuto.back().x);
}

TEST(UnitSafetyRssGuidanceSyncTest, ProjectOntoPolylineAndResampleEdgeCases) {
  const std::vector<Vec3> segs{{0.0f, 0.08f, 0.0f}, {0.0f, 0.08f, kLineLenM}};
  const std::vector<float> cumS{0.0f, kLineLenM};
  float s = 0.0f, lat = 0.0f, tx = 0.0f, tz = 0.0f;

  // Before start -> negative longitudinal arc-length
  rss::projectOntoPolyline(segs, cumS, 0.0f, kProjBeforeX, s, lat, tx, tz);
  EXPECT_NEAR(s, kProjBeforeX, kTol);
  EXPECT_NEAR(lat, std::abs(kProjBeforeX), kTol);

  // Mid-segment with lateral offset
  rss::projectOntoPolyline(segs, cumS, kProjLatOffsetX, kLineLenM * 0.5f, s, lat, tx, tz);
  EXPECT_NEAR(s, kLineLenM * 0.5f, kTol);
  EXPECT_NEAR(lat, kProjLatOffsetX, kTol);

  // Past end -> s > cumS.back()
  rss::projectOntoPolyline(segs, cumS, 0.0f, kProjPastZ, s, lat, tx, tz);
  EXPECT_NEAR(s, kProjPastZ, kTol);

  // < 2 points guard
  const std::vector<Vec3> single{{0.0f, 0.0f, 0.0f}};
  const std::vector<float> singleS{0.0f};
  rss::projectOntoPolyline(single, singleS, 1.0f, 1.0f, s, lat, tx, tz);
  EXPECT_GT(s, kLineLenM);

  std::vector<Vec3> resampled;
  rss::resamplePolyline(segs, cumS, kLineLenM, kResampleCount, resampled);
  ASSERT_EQ(resampled.size(), kResampleCount);
  EXPECT_NEAR(resampled.front().z, 0.0f, kTol);
  EXPECT_NEAR(resampled.back().z, kLineLenM, kTol);
}

// ---------------------------------------------------------------------------
// 3. WorldModelGuidance.hpp
// ---------------------------------------------------------------------------
TEST(UnitSafetyRssGuidanceSyncTest, WorldModelGuidanceSafetyGatesAndHJepaPenalties) {
  SimConfig cfg = loadCfg();
  cfg.worldModelMode = "hjepa";
  PerceptionFrameOutput perc{};
  perc.worldModelSota.active = true;
  perc.worldModelSota.hierarchical = true;
  perc.worldModelSota.recommendedLatM = kSteerLeftTargetLat;
  perc.worldModelSota.recommendedSpeedScale = 0.8f;
  perc.worldModelSota.macroSubgoalCode = static_cast<int>(sota::MacroSubgoal::OvertakeLeft);

  // Guarded when sirenYield == true, FMEA triggered, 3 cams soiled, or NaN
  EXPECT_FLOAT_EQ(sota::candidateGuidanceCost(cfg, perc, kSteerRightTargetLat, 0, 0, true), kZeroVal);
  perc.worldModelSota.fmeaFallbackTriggered = true;
  EXPECT_FLOAT_EQ(sota::candidateGuidanceCost(cfg, perc, kSteerRightTargetLat, 0, 0, false), kZeroVal);
  EXPECT_FLOAT_EQ(sota::guidedSpeedScale(cfg, perc), 1.0f);

  perc.worldModelSota.fmeaFallbackTriggered = false;
  const float stayRightPenalty =
    sota::candidateGuidanceCost(cfg, perc, kSteerRightTargetLat, 0, 0, false);
  const float overtakeLeftReward =
    sota::candidateGuidanceCost(cfg, perc, kSteerLeftTargetLat, 1, 0, false);
  EXPECT_GT(stayRightPenalty, overtakeLeftReward);
  EXPECT_FLOAT_EQ(overtakeLeftReward, kZeroVal);

  // High predSurprise attenuates guidance weight
  perc.worldModelSota.predSurprise = kHighSurpriseVal;
  const float attenCost =
    sota::candidateGuidanceCost(cfg, perc, kSteerRightTargetLat, 0, 0, false);
  EXPECT_LT(attenCost, stayRightPenalty);
  EXPECT_FLOAT_EQ(sota::guidedSpeedScale(cfg, perc), 0.8f);

  perc.worldModelSota.recommendedSpeedScale = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FLOAT_EQ(sota::guidedSpeedScale(cfg, perc), 1.0f);
}

// ---------------------------------------------------------------------------
// 4. AutoregSafety.hpp
// ---------------------------------------------------------------------------
TEST(UnitSafetyRssGuidanceSyncTest, ProjectVehicleExtentsAndAutoregSafetyNoAlloc) {
  constexpr float kUnitDirVal = 1.0f;
  constexpr float kHalfYExtentM = 0.7f;
  constexpr int kReverseGear = -1;
  constexpr int kNumAllocIters = 8;
  Track3D tr{};
  tr.semantic = SemanticClass::Vehicle;
  tr.halfExtents = {kVehHx, kHalfYExtentM, kVehHz};
  tr.yaw = kZeroVal;
  tr.yawSigmaRad = kZeroVal;
  const auto aligned = v15::projectVehicleExtents(tr, kZeroVal, kUnitDirVal);
  EXPECT_NEAR(aligned.longProj, kVehHz, kTol);
  EXPECT_NEAR(aligned.latProj, kVehHx, kTol);

  const auto perp = v15::projectVehicleExtents(tr, kUnitDirVal, kZeroVal);
  EXPECT_NEAR(perp.longProj, kVehHx, kTol);
  EXPECT_NEAR(perp.latProj, kVehHz, kTol);

  Track3D trUncert = tr;
  trUncert.yawSigmaRad = kUnobservableYawSigmaRad;
  EXPECT_GT(v15::projectVehicleExtents(trUncert, kZeroVal, kUnitDirVal).longProj, kVehHz);

  SimConfig cfg = loadCfg();
  cfg.pipelineVersion = "v15";
  WorldEngine world(cfg);
  std::vector<Vec3> corrPts;
  std::vector<float> corrArc;
  rss::buildRssCorridorPoints(
    world.ego(), world.centerline(), world.centerline().getLength(),
    world.ego().loopProgressU, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM,
    cfg.wheelbaseM, false, kCorrMaxLenM, corrPts, corrArc);

  PerceptionFrameOutput percMrm{};
  // 1) All 3 front cameras blinded -> SENSOR_SOILED_MRM
  for (int c = 0; c < safety::kNumForwardCameras; ++c) {
    percMrm.soilCameras[static_cast<size_t>(c)] = {
      c, kBlindSoilProb, kBlindSoilWt, kCleanSoilWt - kCleanSoilProb, kZeroVal};
  }
  const v15::SafetyEvalInput inMrm{
    cfg, world.ego(), percMrm, corrPts, corrArc,
    kHighRevGap, kHighRevGap, false, false, nullptr, nullptr};
  const auto resMrm = v15::evaluateAutoregSafetyNoAlloc(world, inMrm, "CRUISING", kLongSpeedRef);
  EXPECT_TRUE(resMrm.forwardRedundancyLost);
  EXPECT_FLOAT_EQ(resMrm.desiredSpeed, kZeroVal);
  EXPECT_STREQ(resMrm.behavior, "SENSOR_SOILED_MRM");

  // 2) Both lanes static-blocked with clean cameras and rear clearance -> Autoshift Reverse
  world.mutableEgo().speed = kZeroVal;
  PerceptionFrameOutput percRev{};
  percRev.v15.active = true;
  percRev.v15.rearClearanceM = kHighRevGap;
  const v15::SafetyEvalInput inRev{
    cfg, world.ego(), percRev, corrPts, corrArc,
    kTinyGapM, kTinyGapM, false, true, nullptr, nullptr};
  const auto resRev = v15::evaluateAutoregSafetyNoAlloc(world, inRev, "CRUISING", kLongSpeedRef);
  EXPECT_EQ(resRev.gear, kReverseGear);

  // Zero-allocation guarantee across repeat evaluations
  const long m0 = heapBytes();
  for (int i = 0; i < kNumAllocIters; ++i) {
    const auto r = v15::evaluateAutoregSafetyNoAlloc(world, inMrm, "CRUISING", kLongSpeedRef);
    EXPECT_TRUE(r.forwardRedundancyLost);
  }
  const long m1 = heapBytes();
  EXPECT_EQ(m1 - m0, 0L);
}

// ---------------------------------------------------------------------------
// 5. SimulationSync.hpp
// ---------------------------------------------------------------------------
TEST(UnitSafetyRssGuidanceSyncTest, SimulationSyncClockStepOrderingClampAndGuards) {
  SimulationSyncClock clk;
  clk.reset();
  EXPECT_FLOAT_EQ(clk.perceptionDt(kSubDt), kSubDt);

  int percCalls = 0;
  int physCalls = 0;
  // Invalid dtControl or NaN rawDt executes 0 steps safely
  EXPECT_EQ(clk.stepFrame(std::numeric_limits<float>::quiet_NaN(), kSubDt, kMaxFrameDt,
                          [&](float, float) { ++percCalls; },
                          [&](int, float, float) { ++physCalls; }),
            0);
  EXPECT_EQ(clk.stepFrame(kSubDt, kZeroVal, kMaxFrameDt,
                          [&](float, float) { ++percCalls; },
                          [&](int, float, float) { ++physCalls; }),
            0);

  // Half-step rawDt accumulates without stepping yet
  EXPECT_EQ(clk.stepFrame(kHalfSubDt, kSubDt, kMaxFrameDt,
                          [&](float, float) { ++percCalls; },
                          [&](int, float, float) { ++physCalls; }),
            0);
  EXPECT_EQ(percCalls, 0);

  // Spiral-of-death clamped dt >= 2 * dtControl runs perception ONCE before multiple physics substeps!
  const int ran = clk.stepFrame(
    kMultiStepRawDt, kSubDt, kMaxFrameDt,
    [&](float, float pDt) {
      ++percCalls;
      EXPECT_GT(pDt, kZeroVal);
    },
    [&](int, float, float) { ++physCalls; });
  EXPECT_EQ(ran, 2);
  EXPECT_EQ(percCalls, 1);
  EXPECT_EQ(physCalls, 2);
}

// ---------------------------------------------------------------------------
// 6. Additional Focused Safety, Corridor & Sync Boundary Tests
// ---------------------------------------------------------------------------
TEST(UnitSafetyRssGuidanceSyncTest, CameraBlindedUsesStrictGreaterThanAndLessThan) {
  const SoilCameraSummary atBoundary{
    0, safety::kSoilBlindProbThresh, safety::kSoilBlindWeightMax, 0.1f, 0.0f};
  EXPECT_FALSE(safety::isCameraBlinded(atBoundary));
}

TEST(UnitSafetyRssGuidanceSyncTest, ProjectVehicleExtentsDiagonalQuarterPiExpandsProjection) {
  constexpr float kHalfYExtentM = 0.7f;
  constexpr float kQuarterPiScale = 0.25f;
  constexpr float kUnitDirVal = 1.0f;
  Track3D tr{};
  tr.semantic = SemanticClass::Vehicle;
  tr.halfExtents = {kVehHx, kHalfYExtentM, kVehHz};
  tr.yaw = kPi * kQuarterPiScale;
  tr.yawSigmaRad = kZeroVal;
  const auto diag = v15::projectVehicleExtents(tr, kZeroVal, kUnitDirVal);
  const float s = std::sin(tr.yaw);
  const float expected = s * kVehHz + s * kVehHx;
  EXPECT_NEAR(diag.longProj, expected, kTol);
}

TEST(UnitSafetyRssGuidanceSyncTest, AutoregSafetySirenYieldAndForcedRedLightHold) {
  constexpr float kRedStopApproachOffsetM = 4.0f;
  constexpr float kRightLaneOffsetM = 1.9f;
  constexpr float kHalfPiScale = 0.5f;
  SimConfig cfg = loadCfg();
  cfg.pipelineVersion = "v15";
  WorldEngine world(cfg);
  std::vector<Vec3> corrPts;
  std::vector<float> corrArc;
  rss::buildRssCorridorPoints(
    world.ego(), world.centerline(), world.centerline().getLength(),
    world.ego().loopProgressU, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM,
    cfg.wheelbaseM, false, kCorrMaxLenM, corrPts, corrArc);

  PerceptionFrameOutput perc{};
  const v15::SafetyEvalInput inSiren{
    cfg, world.ego(), perc, corrPts, corrArc,
    kHighRevGap, kHighRevGap, true, false, nullptr, nullptr};
  const auto resSiren = v15::evaluateAutoregSafetyNoAlloc(world, inSiren, "CRUISING", kLongSpeedRef);
  EXPECT_STREQ(resSiren.behavior, "YIELDING_SIREN");
  EXPECT_LT(resSiren.desiredSpeed, kLongSpeedRef);

  world.setForcedRedSignal(true);
  world.mutableEgo().pos = {
    WorldEngine::kStopLineX - kRedStopApproachOffsetM,
    kZeroVal,
    WorldEngine::kLoopHalfZ + kRightLaneOffsetM};
  world.mutableEgo().yaw = kPi * kHalfPiScale;
  const v15::SafetyEvalInput inRed{
    cfg, world.ego(), perc, corrPts, corrArc,
    kHighRevGap, kHighRevGap, false, false, nullptr, nullptr};
  const auto resRed = v15::evaluateAutoregSafetyNoAlloc(world, inRed, "CRUISING", kLongSpeedRef);
  EXPECT_STREQ(resRed.behavior, "RED_LIGHT_HOLD");
  EXPECT_FLOAT_EQ(resRed.desiredSpeed, kZeroVal);
}

TEST(UnitSafetyRssGuidanceSyncTest, GuidedSpeedScaleClampsLowAndUpperBounds) {
  SimConfig cfg = loadCfg();
  cfg.worldModelMode = "hjepa";
  PerceptionFrameOutput perc{};
  perc.worldModelSota.active = true;
  perc.worldModelSota.recommendedSpeedScale = 0.05f;
  EXPECT_FLOAT_EQ(sota::guidedSpeedScale(cfg, perc), 0.45f);
  perc.worldModelSota.recommendedSpeedScale = 3.0f;
  EXPECT_FLOAT_EQ(sota::guidedSpeedScale(cfg, perc), 1.0f);
}

TEST(UnitSafetyRssGuidanceSyncTest, SimulationSyncClockNegativeAndMaxFrameZeroGuards) {
  SimulationSyncClock clk;
  int percCalls = 0;
  int physCalls = 0;
  EXPECT_EQ(clk.stepFrame(-kSubDt, kSubDt, kMaxFrameDt,
                          [&](float, float) { ++percCalls; },
                          [&](int, float, float) { ++physCalls; }),
            0);
  EXPECT_EQ(clk.stepFrame(kSubDt, kSubDt, kZeroVal,
                          [&](float, float) { ++percCalls; },
                          [&](int, float, float) { ++physCalls; }),
            0);
  EXPECT_EQ(percCalls, 0);
  EXPECT_EQ(physCalls, 0);
}

TEST(UnitSafetyRssGuidanceSyncTest, ResamplePolylineSingleSampleGuardAndLengthClamp) {
  const std::vector<Vec3> segs{{0.0f, 0.08f, 0.0f}, {0.0f, 0.08f, kLineLenM}};
  const std::vector<float> cumS{0.0f, kLineLenM};
  std::vector<Vec3> dst;
  rss::resamplePolyline(segs, cumS, kZeroVal, 1u, dst);
  ASSERT_EQ(dst.size(), 1u);
  EXPECT_NEAR(dst[0].z, 0.0f, kTol);
}

TEST(UnitSafetyRssGuidanceSyncTest, SignedLongitudinalSpeedPerpendicularMotionIsZero) {
  const Vec3 vel{0.0f, 0.0f, kSpeedVal};
  EXPECT_NEAR(safety::signedLongitudinalSpeed(vel, 1.0f, 0.0f), kZeroVal, kTol);
}

TEST(UnitSafetyRssGuidanceSyncTest, SampleRoadCorridorNegativeLoopUWrapsPeriodically) {
  const SimConfig cfg = loadCfg();
  const WorldEngine world(cfg);
  const auto& cl = world.centerline();
  const Vec3 a = rss::sampleRoadCorridorPoint(
    cl, cl.getLength(), -0.1f, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM, 0.0f, 0.0f);
  const Vec3 b = rss::sampleRoadCorridorPoint(
    cl, cl.getLength(), 0.9f, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM, 0.0f, 0.0f);
  EXPECT_NEAR((a - b).norm(), 0.0f, kTol * 10.0f);
}

TEST(UnitSafetyRssGuidanceSyncTest, BuildRssCorridorManualSmallSteerAlignedFallsBackToCenterline) {
  const SimConfig cfg = loadCfg();
  const WorldEngine world(cfg);
  std::vector<Vec3> ptsMan, ptsAuto;
  std::vector<float> cumMan, cumAuto;
  rss::buildRssCorridorPoints(
    world.ego(), world.centerline(), world.centerline().getLength(),
    world.ego().loopProgressU, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM,
    kWheelbaseM, true, kCorrMaxLenM, ptsMan, cumMan);
  rss::buildRssCorridorPoints(
    world.ego(), world.centerline(), world.centerline().getLength(),
    world.ego().loopProgressU, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM,
    kWheelbaseM, false, kCorrMaxLenM, ptsAuto, cumAuto);
  EXPECT_EQ(ptsMan.size(), ptsAuto.size());
  EXPECT_NEAR((ptsMan.back() - ptsAuto.back()).norm(), 0.0f, kLooseTol);
}

TEST(UnitSafetyRssGuidanceSyncTest, WorldModelGuidanceInactiveWorldModelReturnsZeroCost) {
  SimConfig cfg = loadCfg();
  cfg.worldModelMode = "legacy";
  PerceptionFrameOutput perc{};
  perc.worldModelSota.active = false;
  EXPECT_FLOAT_EQ(sota::candidateGuidanceCost(cfg, perc, kSteerLeftTargetLat, 0, 0, false), kZeroVal);
  EXPECT_FLOAT_EQ(sota::guidedSpeedScale(cfg, perc), 1.0f);
}

TEST(UnitSafetyRssGuidanceSyncTest, WorldModelGuidanceReturnRightSubgoalPenalizesStayingLeft) {
  SimConfig cfg = loadCfg();
  cfg.worldModelMode = "hjepa";
  PerceptionFrameOutput perc{};
  perc.worldModelSota.active = true;
  perc.worldModelSota.hierarchical = true;
  perc.worldModelSota.recommendedLatM = kSteerRightTargetLat;
  perc.worldModelSota.macroSubgoalCode = static_cast<int>(sota::MacroSubgoal::ReturnRight);

  const float stayLeft =
    sota::candidateGuidanceCost(cfg, perc, kSteerRightTargetLat, 1, 1, false);
  const float returnRight =
    sota::candidateGuidanceCost(cfg, perc, kSteerRightTargetLat, 0, 1, false);
  EXPECT_GT(stayLeft, returnRight);
}

TEST(UnitSafetyRssGuidanceSyncTest, AutoregSafetyNominalCleanCruiseMaintainsDesiredSpeed) {
  SimConfig cfg = loadCfg();
  cfg.pipelineVersion = "v15";
  WorldEngine world(cfg);
  std::vector<Vec3> corrPts;
  std::vector<float> corrArc;
  rss::buildRssCorridorPoints(
    world.ego(), world.centerline(), world.centerline().getLength(),
    world.ego().loopProgressU, kCorrLookaheadM, kLatOffsetTestM, kLatOffsetTestM,
    cfg.wheelbaseM, false, kCorrMaxLenM, corrPts, corrArc);
  PerceptionFrameOutput perc{};
  const v15::SafetyEvalInput in{
    cfg, world.ego(), perc, corrPts, corrArc,
    kHighRevGap, kHighRevGap, false, false, nullptr, nullptr};
  const auto res = v15::evaluateAutoregSafetyNoAlloc(world, in, "CRUISING", kLongSpeedRef);
  EXPECT_FALSE(res.aebTriggered);
  EXPECT_FALSE(res.forwardRedundancyLost);
  EXPECT_FLOAT_EQ(res.desiredSpeed, kLongSpeedRef);
  EXPECT_EQ(res.gear, 1);
}

TEST(UnitSafetyRssGuidanceSyncTest, SimulationSyncClockUsesFallbackDtUntilFirstPerception) {
  SimulationSyncClock clk;
  clk.simTimeSec = 1.0f;
  EXPECT_FLOAT_EQ(clk.perceptionDt(kSubDt), kSubDt);
  clk.markPerceptionExecuted();
  clk.simTimeSec += kSubDt * 2.0f;
  EXPECT_NEAR(clk.perceptionDt(kSubDt), kSubDt * 2.0f, kTol);
}

TEST(UnitSafetyRssGuidanceSyncTest, AssignBehaviorStringHandlesEmptyTargetSafely) {
  std::string behavior = "FOLLOWING_LEAD";
  safety::assignBehaviorString(behavior, "");
  EXPECT_TRUE(behavior.empty());
}

TEST(UnitSafetyRssGuidanceSyncTest, PerceptionFrameOutputReserveScratchAllocatesExactCapacities) {
  constexpr size_t kSoilCap = 64u;
  constexpr size_t kTrkCap = 32u;
  constexpr size_t kGhostCap = 48u;
  constexpr size_t kGaussCap = 256u;
  constexpr size_t kRealBytes = 1024u;
  PerceptionFrameOutput out{};
  out.reserveCoreScratch(kSoilCap, kTrkCap, kGhostCap);
  out.reserveV15Scratch(kGaussCap, kRealBytes);
  EXPECT_GE(out.soilPatches.capacity(), kSoilCap);
  EXPECT_GE(out.tracks.capacity(), kTrkCap);
  EXPECT_GE(out.worldGhosts.capacity(), kGhostCap);
  EXPECT_GE(out.v15Gaussians.capacity(), kGaussCap);
  EXPECT_GE(out.v15RealityRgba.capacity(), kRealBytes);
}

TEST(UnitSafetyRssGuidanceSyncTest, CountSoiledForwardCamerasRespectsStrictThresholds) {
  std::array<SoilCameraSummary, 8> cams{};
  for (int i = 0; i < 8; ++i) cams[static_cast<size_t>(i)].camIndex = i;
  cams[0] = {0, kBlindSoilProb, safety::kSoilBlindWeightMax, 0.2f, 0.0f};
  EXPECT_EQ(safety::countSoiledForwardCameras(cams), 0);
}

TEST(UnitSafetyRssGuidanceSyncTest, SimulationSyncClockHandlesInfiniteRawDtSafely) {
  SimulationSyncClock clk;
  int percCalls = 0;
  int physCalls = 0;
  const int steps = clk.stepFrame(std::numeric_limits<float>::infinity(), kSubDt, kMaxFrameDt,
                                  [&](float, float) { ++percCalls; },
                                  [&](int, float, float) { ++physCalls; });
  EXPECT_EQ(steps, 0);
  EXPECT_EQ(percCalls, 0);
  EXPECT_EQ(physCalls, 0);
}

TEST(UnitSafetyRssGuidanceSyncTest, WorldModelGuidanceClampsAboveUpperCostBound) {
  constexpr float kHugeLatOffsetM = 12.0f;
  constexpr float kMaxBoundedCost = 34.0f;
  SimConfig cfg = loadCfg();
  cfg.worldModelMode = "lewm";
  PerceptionFrameOutput perc{};
  perc.worldModelSota.active = true;
  perc.worldModelSota.recommendedLatM = kHugeLatOffsetM;
  const float cost = sota::candidateGuidanceCost(cfg, perc, -kHugeLatOffsetM, 0, 0, false);
  EXPECT_LE(cost, kMaxBoundedCost);
  EXPECT_GT(cost, kZeroVal);
}

}  // namespace
}  // namespace cybercab
