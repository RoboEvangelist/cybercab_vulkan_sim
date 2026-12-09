#include "perception/ConfidenceCalibrator.hpp"
#include "perception/GaussianSpatialFilter.hpp"
#include "perception/MultiCamCorroboration.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include "perception/spatial/SpatialStaticGuard.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace cybercab {
namespace {

constexpr float kTol = 1e-4f;
constexpr float kMidProb = 0.5f;
constexpr float kHighProb = 0.85f;
constexpr float kLowProb = 0.25f;
constexpr float kNegZ = -2.5f;
constexpr float kPosZ = 2.5f;
constexpr float kNegOutOfRange = -0.5f;
constexpr float kOverOutOfRange = 1.5f;
constexpr float kTrueCalibTemp = 2.5f;
constexpr float kTrueCalibBias = 0.2f;
constexpr float kFitTempTol = 0.35f;
constexpr float kFitBiasTol = 0.25f;
constexpr float kFullSoilProb = 0.90f;
constexpr float kMildSoilProb = 0.35f;
constexpr int kThreeCorrobCams = 3;
constexpr int kFiveCorrobCams = 5;
constexpr float kRawDetScore = 0.72f;
constexpr float kZeroSoil = 0.0f;
constexpr float kOneScore = 1.0f;
constexpr float kSignNearEgoX = 12.0f;
constexpr float kSignNearEgoY = 0.5f;
constexpr float kSignFarBleedX = 24.0f;
constexpr float kSignFarBleedY = 1.0f;
constexpr float kSignOtherSectorX = 12.0f;
constexpr float kSignOtherSectorY = 14.0f;
constexpr float kSignValidConf = 0.75f;
constexpr float kZeroHeightY = 1.5f;
constexpr float kStaticLowConf = 0.20f;
constexpr float kStaticValidConf = 0.85f;
constexpr float kCorridorX = 10.0f;
constexpr float kCorridorY = 1.5f;
constexpr float kCorridorHeightY = 0.8f;
constexpr float kOffRoadY = 12.0f;
constexpr float kBeyondHorizonX = 58.0f;
constexpr float kRearReflX = -10.0f;
constexpr float kLowScore = 0.45f;
constexpr int kLowHits = 2;
constexpr int kHighHits = 12;
constexpr float kLongLostSec = 0.90f;
constexpr float kShortLostSec = 0.10f;
constexpr float kHighSigmaM = 1.80f;
constexpr float kLowSigmaM = 0.30f;
constexpr float kMaxVoxelSpeed = 0.0f;
constexpr float kStaticSigma = 0.25f;
constexpr int kBevNx = 60;
constexpr int kBevNy = 40;
constexpr float kSideHostY = 3.5f;
constexpr float kBlindMaxLat = 2.0f;
constexpr float kBlindMinS = 0.0f;
constexpr float kBlindMaxS = 18.0f;
constexpr float kBlindMaxH = 2.5f;
constexpr float kBlindMinConf = 0.4f;
constexpr float kRoadObsLatM = 1.5f;
constexpr float kOffRoadStaticX = -25.0f;
constexpr float kOffRoadStaticZ = -25.0f;
constexpr float kSmallStep = 0.05f;
constexpr int kCam0 = 0;
constexpr int kCam1 = 1;
constexpr int kCam2 = 2;
constexpr int kInvalidCamLo = -1;
constexpr int kInvalidCamHi = 8;
constexpr uint8_t kFullMask = 0xFFu;
constexpr uint8_t kThreeBitMask = 0x0Du;

SimConfig loadCfg() {
  return SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
}

// ---------------------------------------------------------------------------
// 1. ConfidenceCalibrator.hpp
// ---------------------------------------------------------------------------
TEST(UnitCalibCorrobSpatialTest, LogitAndSigmoidSymmetryAndClamping) {
  EXPECT_NEAR(calib::logit(kMidProb), 0.0f, kTol);
  EXPECT_LT(calib::logit(kNegOutOfRange), 0.0f);
  EXPECT_GT(calib::logit(kOverOutOfRange), 0.0f);
  EXPECT_NEAR(calib::sigmoid(kZeroSoil), kMidProb, kTol);
  EXPECT_NEAR(calib::sigmoid(kPosZ) + calib::sigmoid(kNegZ), kOneScore, kTol);
}

TEST(UnitCalibCorrobSpatialTest, CalibrateScoreMonotonicityAndTempFloor) {
  const calib::CalibParams p{0.01f, 0.0f};
  const float a = calib::calibrateScore(kLowProb, p);
  const float b = calib::calibrateScore(kHighProb, p);
  EXPECT_GE(a, calib::kMinCalibOut);
  EXPECT_LE(b, calib::kMaxCalibOut);
  EXPECT_LT(a, b);
}

TEST(UnitCalibCorrobSpatialTest, EvalNllEmptyAndFitTemperatureNllRecovery) {
  constexpr double kEmptyNll = 0.0;
  constexpr float kDefaultTemp = 1.0f;
  constexpr float kZeroBias = 0.0f;
  constexpr int kSampleCount = 40;
  constexpr int kTrialsPerPoint = 40;
  EXPECT_DOUBLE_EQ(calib::evalNll({}, calib::CalibParams{}), kEmptyNll);

  std::vector<calib::CalibSample> samples;
  samples.reserve(static_cast<size_t>(kSampleCount * kTrialsPerPoint));
  for (int i = 0; i < kSampleCount; ++i) {
    const float raw = static_cast<float>(i + 1) / static_cast<float>(kSampleCount + 1);
    const float cal = calib::calibrateScore(raw, {kTrueCalibTemp, kTrueCalibBias});
    const int posCount = static_cast<int>(std::round(cal * static_cast<float>(kTrialsPerPoint)));
    for (int t = 0; t < kTrialsPerPoint; ++t) {
      samples.push_back({raw, t < posCount});
    }
  }
  const calib::CalibParams uncal{kDefaultTemp, kZeroBias};
  const calib::CalibParams fit = calib::fitTemperatureNll(samples);
  EXPECT_LE(calib::evalNll(samples, fit), calib::evalNll(samples, uncal));
  EXPECT_NEAR(fit.temperature, kTrueCalibTemp, kFitTempTol);
  EXPECT_NEAR(fit.bias, kTrueCalibBias, kFitBiasTol);
  EXPECT_FLOAT_EQ(calib::fitTemperatureNll({}).temperature, kDefaultTemp);
}

TEST(UnitCalibCorrobSpatialTest, ParamsForConditionBlendsSoilAndCapsCorrobBonus) {
  const auto cleanDay = calib::paramsForCondition(false, kZeroSoil, 1);
  const auto soiledDay = calib::paramsForCondition(false, kFullSoilProb, 1);
  const auto multi3 = calib::paramsForCondition(false, kZeroSoil, kThreeCorrobCams);
  const auto multi5 = calib::paramsForCondition(false, kZeroSoil, kFiveCorrobCams);
  const auto nightDay = calib::paramsForCondition(true, kZeroSoil, 1);
  EXPECT_GT(soiledDay.temperature, cleanDay.temperature);
  EXPECT_LT(soiledDay.bias, cleanDay.bias);
  EXPECT_GT(nightDay.temperature, cleanDay.temperature);
  EXPECT_GT(multi3.bias, cleanDay.bias);
  EXPECT_FLOAT_EQ(multi3.bias, multi5.bias);
}

TEST(UnitCalibCorrobSpatialTest, TrackMinSoilProbAndCalibrateFrameModeGating) {
  std::array<SoilCameraSummary, calib::kNumCams> cams{};
  for (int c = 0; c < calib::kNumCams; ++c) {
    cams[static_cast<size_t>(c)] = {c, (c == kCam2) ? kMildSoilProb : kFullSoilProb, 1.0f, 0.1f, 0.0f};
  }
  Track3D tr{};
  tr.corroboratingCamMask = 0u;
  EXPECT_FLOAT_EQ(calib::trackMinSoilProb(tr, cams), kFullSoilProb);
  tr.corroboratingCamMask = static_cast<uint8_t>((1u << kCam0) | (1u << kCam2));
  EXPECT_FLOAT_EQ(calib::trackMinSoilProb(tr, cams), kMildSoilProb);

  SimConfig cfg = loadCfg();
  cfg.pipelineVersion = "v14";
  PerceptionFrameOutput outV14{};
  outV14.soilCameras = cams;
  outV14.detections3D.push_back({kCam0, SemanticClass::Vehicle, kRawDetScore});
  outV14.tracks.push_back({1, SemanticClass::Vehicle, TrackState::Tracked});
  outV14.tracks[0].score = kRawDetScore;
  calib::calibrateFrame(cfg, outV14);
  EXPECT_FLOAT_EQ(outV14.detections3D[0].score, kRawDetScore);

  cfg.pipelineVersion = "v15";
  calib::calibrateFrame(cfg, outV14);
  EXPECT_NE(outV14.detections3D[0].score, kRawDetScore);
  EXPECT_NE(outV14.tracks[0].score, kRawDetScore);
}

// ---------------------------------------------------------------------------
// 2. MultiCamCorroboration.hpp
// ---------------------------------------------------------------------------
TEST(UnitCalibCorrobSpatialTest, CamBitPopcountResolveMaskAndNoiseScale) {
  EXPECT_EQ(multicam::camBit(kInvalidCamLo), 0u);
  EXPECT_EQ(multicam::camBit(kInvalidCamHi), 0u);
  EXPECT_EQ(multicam::camBit(kCam2), static_cast<uint8_t>(1u << kCam2));
  EXPECT_EQ(multicam::popcountMask(0u), 0);
  EXPECT_EQ(multicam::popcountMask(kFullMask), calib::kNumCams);
  EXPECT_EQ(multicam::popcountMask(kThreeBitMask), kThreeCorrobCams);
  EXPECT_EQ(multicam::resolveCamMask(0u, kCam1), multicam::camBit(kCam1));
  EXPECT_FLOAT_EQ(multicam::corroborationNoiseScale(1), 1.0f);
  EXPECT_FLOAT_EQ(multicam::corroborationNoiseScale(10), multicam::kMinCorrobSigmaFloor);
}

TEST(UnitCalibCorrobSpatialTest, ApplyDetectionAndTrackCorroborationLogic) {
  Detection3D keep{};
  keep.camIndex = kCam0;
  keep.semantic = SemanticClass::Vehicle;
  keep.score = kRawDetScore;
  keep.epistemicSigma = kHighSigmaM;
  keep.yaw = kZeroSoil;
  keep.yawSigmaRad = kLowProb;
  keep.shapeAxisConf = kLowProb;
  keep.camWeight = kOneScore;

  Detection3D mismatch = keep;
  mismatch.camIndex = kCam1;
  mismatch.semantic = SemanticClass::Pedestrian;
  multicam::applyDetectionCorroboration(keep, mismatch);
  EXPECT_EQ(keep.corroboratingCamCount, 1);

  Detection3D lowWt = keep;
  lowWt.camIndex = kCam1;
  lowWt.camWeight = kZeroSoil;
  multicam::applyDetectionCorroboration(keep, lowWt);
  EXPECT_EQ(keep.corroboratingCamCount, 1);

  Detection3D betterYaw = keep;
  betterYaw.camIndex = kCam2;
  betterYaw.yaw = kMildSoilProb;
  betterYaw.shapeAxisConf = kHighProb;
  multicam::applyDetectionCorroboration(keep, betterYaw);
  EXPECT_EQ(keep.corroboratingCamCount, 2);
  EXPECT_GT(keep.score, kRawDetScore);
  EXPECT_LT(keep.epistemicSigma, kHighSigmaM);
  EXPECT_FLOAT_EQ(keep.yaw, kMildSoilProb);

  constexpr int kSingleCamCount = 1;
  constexpr int kDualCamCount = 2;
  Track3D tr{};
  tr.semantic = SemanticClass::Vehicle;
  tr.corroboratingCamMask = multicam::camBit(kCam0);
  tr.corroboratingCamCount = kSingleCamCount;
  tr.score = kRawDetScore;
  multicam::applyTrackCorroboration(tr, betterYaw);
  EXPECT_EQ(tr.corroboratingCamCount, kDualCamCount);
  EXPECT_GT(tr.score, kRawDetScore);
}

// ---------------------------------------------------------------------------
// 3. GaussianSpatialFilter.hpp
// ---------------------------------------------------------------------------
TEST(UnitCalibCorrobSpatialTest, ForegroundSignConeFilterBlocksBleedAndWraps360) {
  ForegroundSignConeFilter filter;
  std::vector<ActiveVoxel> voxels;
  voxels.push_back({kSignNearEgoX, kSignNearEgoY, kZeroHeightY, 0.0f, 0.0f,
                    SemanticClass::SignalSign, kSignValidConf, 0.0f, 0.0f, 0.1f});
  filter.build(voxels);

  EXPECT_FALSE(filter.isRadialSignBleed(voxels[0]));
  ActiveVoxel bleed{kSignFarBleedX, kSignFarBleedY, kZeroHeightY, 0.0f, 0.0f,
                    SemanticClass::SignalSign, kSignValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_TRUE(filter.isRadialSignBleed(bleed));

  ActiveVoxel otherAz{kSignOtherSectorX, kSignOtherSectorY, kZeroHeightY, 0.0f, 0.0f,
                      SemanticClass::SignalSign, kSignValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(filter.isRadialSignBleed(otherAz));

  ActiveVoxel vehBleed = bleed;
  vehBleed.sem = SemanticClass::Vehicle;
  EXPECT_FALSE(filter.isRadialSignBleed(vehBleed));

  ActiveVoxel nanVox = bleed;
  nanVox.egoX = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(filter.isRadialSignBleed(nanVox));
}

TEST(UnitCalibCorrobSpatialTest, HousingOriginAndShouldSeedVoxelCoverAllClasses) {
  const Vec2 front = physicalHousingOriginIso(kZeroSoil);
  const Vec2 leftSide = physicalHousingOriginIso(kSideHostY);
  const Vec2 rightSide = physicalHousingOriginIso(-kSideHostY);
  EXPECT_FLOAT_EQ(front.x, kFrontHousingOriginXM);
  EXPECT_FLOAT_EQ(leftSide.x, kSideHousingOriginXM);
  EXPECT_FLOAT_EQ(leftSide.y, kSideHousingOriginAbsYM);
  EXPECT_FLOAT_EQ(rightSide.y, -kSideHousingOriginAbsYM);

  const ActiveVoxel emptyVox{kCorridorX, kCorridorY, kCorridorHeightY, 0.0f, 0.0f,
                             SemanticClass::Empty, kStaticValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(emptyVox, kStaticLowConf));

  const ActiveVoxel nearStatic{kCorridorX, kCorridorY, kCorridorHeightY, 0.0f, 0.0f,
                               SemanticClass::Static, kLowScore, 0.0f, 0.0f, 0.1f};
  EXPECT_TRUE(shouldSeedVoxelForGaussian(nearStatic, kLowScore));

  const ActiveVoxel offRoadStatic{kCorridorX, kOffRoadY, kCorridorHeightY, 0.0f, 0.0f,
                                  SemanticClass::Static, kLowScore, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(offRoadStatic, kLowScore));

  const ActiveVoxel farVehLat{kCorridorX, kOffRoadY, kCorridorHeightY, 0.0f, 0.0f,
                              SemanticClass::Vehicle, kStaticValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(farVehLat, kStaticLowConf));

  const ActiveVoxel nanVox{std::numeric_limits<float>::quiet_NaN(), kCorridorY, kCorridorHeightY,
                           0.0f, 0.0f, SemanticClass::Static, kStaticValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(nanVox, kStaticLowConf));
}

TEST(UnitCalibCorrobSpatialTest, OffRoadVehicleGhostAndSkipTrackGates) {
  const EgoState ego{};
  const Mat4 worldFromIso = BEVFormer::worldFromIsoEgo(ego);
  const Mat4 isoFromWorld = worldFromIso.inverseRigid();

  Track3D pedTr{};
  pedTr.semantic = SemanticClass::Pedestrian;
  EXPECT_FALSE(isUnconfirmedOffRoadVehicleTrack(isoFromWorld, pedTr));

  Track3D tentOff{};
  tentOff.semantic = SemanticClass::Vehicle;
  tentOff.state = TrackState::Tentative;
  tentOff.worldPos = worldFromIso.transformPoint({kCorridorX, kOffRoadY, kCorridorHeightY});
  EXPECT_TRUE(isUnconfirmedOffRoadVehicleTrack(isoFromWorld, tentOff));

  Track3D horizonGhost{};
  horizonGhost.semantic = SemanticClass::Vehicle;
  horizonGhost.state = TrackState::Tracked;
  horizonGhost.hits = kLowHits;
  horizonGhost.worldPos = worldFromIso.transformPoint({kBeyondHorizonX, kCorridorY, kCorridorHeightY});
  EXPECT_TRUE(isUnconfirmedOffRoadVehicleTrack(isoFromWorld, horizonGhost));

  Track3D rearGlare{};
  rearGlare.semantic = SemanticClass::Vehicle;
  rearGlare.state = TrackState::Tracked;
  rearGlare.hits = kHighHits;
  rearGlare.corroboratingCamCount = 1;
  rearGlare.score = kLowScore;
  rearGlare.worldPos = worldFromIso.transformPoint({kRearReflX, kOffRoadY, kCorridorHeightY});
  EXPECT_TRUE(isUnconfirmedOffRoadVehicleTrack(isoFromWorld, rearGlare));

  Track3D lostCorridor{};
  lostCorridor.semantic = SemanticClass::Vehicle;
  lostCorridor.state = TrackState::Lost;
  lostCorridor.corroboratingCamCount = 2;
  lostCorridor.worldPos = worldFromIso.transformPoint({kCorridorX, kCorridorY, kCorridorHeightY});
  lostCorridor.timeSinceUpdateSec = kShortLostSec;
  lostCorridor.posSigmaM = kLowSigmaM;
  EXPECT_FALSE(shouldSkipTrackForGaussian(isoFromWorld, lostCorridor));
  lostCorridor.timeSinceUpdateSec = kLongLostSec;
  lostCorridor.posSigmaM = kHighSigmaM;
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromWorld, lostCorridor));
}

TEST(UnitCalibCorrobSpatialTest, TrackedVehicleRayFilterAndBevSupportMask) {
  const EgoState ego{};
  const Mat4 worldFromIso = BEVFormer::worldFromIsoEgo(ego);
  Track3D veh{};
  veh.semantic = SemanticClass::Vehicle;
  veh.state = TrackState::Tracked;
  veh.worldPos = worldFromIso.transformPoint({kCorridorX, 0.0f, kCorridorHeightY});
  veh.halfExtents = {1.0f, 0.8f, 2.2f};

  TrackedVehicleRayFilter rayFilter;
  rayFilter.build(ego, {veh});
  const ActiveVoxel smear{kSignFarBleedX, 0.0f, kCorridorHeightY, 0.0f, 0.0f,
                          SemanticClass::Vehicle, kStaticValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_TRUE(rayFilter.isVehicleRaySmear(smear));
  ActiveVoxel staticVox = smear;
  staticVox.sem = SemanticClass::Static;
  EXPECT_FALSE(rayFilter.isVehicleRaySmear(staticVox));

  BevSupportMask mask;
  mask.markCell(5, 5, kBevNx, kBevNy, 1);
  EXPECT_TRUE(mask.hasSupport(4, 5, kBevNx, kBevNy));
  EXPECT_TRUE(mask.hasSupport(6, 6, kBevNx, kBevNy));
  EXPECT_FALSE(mask.hasSupport(-1, 5, kBevNx, kBevNy));
}

// ---------------------------------------------------------------------------
// 4. SpatialStaticGuard.hpp & SpatialObstacleView.hpp
// ---------------------------------------------------------------------------
TEST(UnitCalibCorrobSpatialTest, StaticGuardsFilterVoxelsAndGaussiansByHeightConfAndRoad) {
  const SimConfig cfg = loadCfg();
  WorldEngine world(cfg);
  const Vec3 lanePt = world.centerline().getPointAt(kSmallStep);

  ActiveVoxel onRoadStatic{
    kCorridorX, 0.0f, kCorridorHeightY, lanePt.x, lanePt.z,
    SemanticClass::Static, kStaticValidConf, kMaxVoxelSpeed, kMaxVoxelSpeed, kStaticSigma};
  EXPECT_TRUE(spatial::isGroundedStaticVoxel(onRoadStatic));
  EXPECT_TRUE(spatial::isOnRoadBlockingStaticVoxel(world, onRoadStatic));

  ActiveVoxel offRoadStatic = onRoadStatic;
  offRoadStatic.wx = kOffRoadStaticX;
  offRoadStatic.wz = kOffRoadStaticZ;
  EXPECT_FALSE(spatial::isOnRoadBlockingStaticVoxel(world, offRoadStatic));

  spatial::GaussianPrimitive3D g{};
  g.meanOpacity = {lanePt.x, kCorridorHeightY, lanePt.z, kHighProb};
  g.scaleSem = {kMidProb, kMidProb, kMidProb, static_cast<float>(static_cast<int>(SemanticClass::Static))};
  g.velYaw = {0.0f, 0.0f, 0.0f, 0.0f};
  g.colorConf = {kMidProb, kMidProb, kMidProb, kStaticValidConf};
  EXPECT_TRUE(spatial::isGroundedStaticGaussian(g));
  EXPECT_TRUE(spatial::isOnRoadBlockingStaticGaussian(world, g));

  g.velYaw.w = 1.0f;
  EXPECT_FALSE(spatial::isGroundedStaticGaussian(g));
}

TEST(UnitCalibCorrobSpatialTest, ForEachRoadObstacleAndBlindSpotCheckVoxelsVsGaussians) {
  const SimConfig cfg = loadCfg();
  WorldEngine world(cfg);
  const EgoState& ego = world.ego();
  const float sinE = std::sin(ego.yaw);
  const float cosE = std::cos(ego.yaw);
  const float sAhead = kCorridorX;
  const float wx = ego.pos.x + sinE * sAhead + cosE * kRoadObsLatM;
  const float wz = ego.pos.z + cosE * sAhead - sinE * kRoadObsLatM;

  PerceptionFrameOutput perc{};
  perc.activeVoxels.push_back({sAhead, kRoadObsLatM, kCorridorHeightY, wx, wz,
                               SemanticClass::Vehicle, kHighProb, 0.0f, 0.0f, kStaticSigma});
  perc.activeVoxels.push_back({sAhead, kRoadObsLatM, kCorridorHeightY, wx, wz,
                               SemanticClass::Overhang, kHighProb, 0.0f, 0.0f, kStaticSigma});
  int obsCount = 0;
  spatial::forEachRoadObstacle(world, perc, kBlindMinConf, kBlindMaxH, 1u,
                               [&](const spatial::RoadObstacleSample& s) {
                                 EXPECT_EQ(s.sem, SemanticClass::Vehicle);
                                 ++obsCount;
                               });
  EXPECT_EQ(obsCount, 1);

  // Voxel blind spot requires >=3 vehicle hits; 1 voxel is false, 3 voxels is true.
  EXPECT_FALSE(spatial::hasBlindSpotVehicleObstacle(
    perc, ego, ego.pos.x, ego.pos.z, kRoadObsLatM, kBlindMinS, kBlindMaxS,
    kBlindMaxLat, kBlindMaxH, kBlindMinConf));
  perc.activeVoxels.push_back(perc.activeVoxels[0]);
  perc.activeVoxels.push_back(perc.activeVoxels[0]);
  EXPECT_TRUE(spatial::hasBlindSpotVehicleObstacle(
    perc, ego, ego.pos.x, ego.pos.z, kRoadObsLatM, kBlindMinS, kBlindMaxS,
    kBlindMaxLat, kBlindMaxH, kBlindMinConf));

  // Pure-Gaussian mode requires >=1 valid vehicle Gaussian primitive.
  perc.activeVoxels.clear();
  perc.v15Gaussians.push_back(V15Gaussian3D{
    {wx, kCorridorHeightY, wz, kHighProb},
    {0.9f, 0.7f, 1.8f, static_cast<float>(static_cast<int>(SemanticClass::Vehicle))},
    {2.0f, 0.0f, 0.0f, 1.0f},
    {0.5f, 0.5f, 0.5f, kHighProb}});
  EXPECT_TRUE(spatial::hasBlindSpotVehicleObstacle(
    perc, ego, ego.pos.x, ego.pos.z, kRoadObsLatM, kBlindMinS, kBlindMaxS,
    kBlindMaxLat, kBlindMaxH, kBlindMinConf));
}

// ---------------------------------------------------------------------------
// 5. Additional Focused Boundary & Filter Tests
// ---------------------------------------------------------------------------
TEST(UnitCalibCorrobSpatialTest, CalibrateScoreClampsInfiniteAndExtremeInputs) {
  constexpr float kExtremeLow = 0.0f;
  constexpr float kExtremeHigh = 1.0f;
  const calib::CalibParams p{1.0f, 0.0f};
  EXPECT_GE(calib::calibrateScore(kExtremeLow, p), calib::kMinCalibOut);
  EXPECT_LE(calib::calibrateScore(kExtremeHigh, p), calib::kMaxCalibOut);
}

TEST(UnitCalibCorrobSpatialTest, ApplyDetectionCorroborationSameCameraIsIdempotent) {
  Detection3D det{};
  det.camIndex = kCam1;
  det.semantic = SemanticClass::Vehicle;
  det.score = kRawDetScore;
  det.camWeight = kOneScore;
  det.epistemicSigma = kHighSigmaM;
  multicam::applyDetectionCorroboration(det, det);
  EXPECT_EQ(det.corroboratingCamCount, 1);
  EXPECT_FLOAT_EQ(det.score, kRawDetScore);
}

TEST(UnitCalibCorrobSpatialTest, ApplyTrackCorroborationIgnoresWrongSemanticAndLowWeight) {
  Track3D tr{};
  tr.semantic = SemanticClass::Pedestrian;
  tr.score = kRawDetScore;
  Detection3D wrongDet{};
  wrongDet.camIndex = kCam0;
  wrongDet.semantic = SemanticClass::Vehicle;
  wrongDet.camWeight = kOneScore;
  multicam::applyTrackCorroboration(tr, wrongDet);
  EXPECT_EQ(tr.corroboratingCamCount, 1);
  EXPECT_FLOAT_EQ(tr.score, kRawDetScore);
}

TEST(UnitCalibCorrobSpatialTest, ForegroundSignConeResetRestoresCleanAcceptance) {
  ForegroundSignConeFilter f;
  const ActiveVoxel nearSign{kSignNearEgoX, kSignNearEgoY, kZeroHeightY, 0.0f, 0.0f,
                             SemanticClass::SignalSign, kSignValidConf, 0.0f, 0.0f, 0.1f};
  const ActiveVoxel bleedSign{kSignFarBleedX, kSignFarBleedY, kZeroHeightY, 0.0f, 0.0f,
                              SemanticClass::SignalSign, kSignValidConf, 0.0f, 0.0f, 0.1f};
  f.build({nearSign});
  EXPECT_TRUE(f.isRadialSignBleed(bleedSign));
  f.reset();
  EXPECT_FALSE(f.isRadialSignBleed(bleedSign));
}

TEST(UnitCalibCorrobSpatialTest, ShouldSeedVoxelRejectsOccShadowAndLowConfOverhang) {
  const ActiveVoxel shadow{kCorridorX, kCorridorY, kCorridorHeightY, 0.0f, 0.0f,
                           SemanticClass::OccShadow, kStaticValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(shadow, kStaticLowConf));

  const ActiveVoxel lowOverhang{kCorridorX, kCorridorY, kZeroHeightY * 2.0f, 0.0f, 0.0f,
                                SemanticClass::Overhang, kStaticLowConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(lowOverhang, kStaticLowConf * 0.5f));
}

TEST(UnitCalibCorrobSpatialTest, MultiCamOffRoadVehicleIsExemptFromSingleCamGlarePruning) {
  const EgoState ego{};
  const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
  Track3D multiCam{};
  multiCam.semantic = SemanticClass::Vehicle;
  multiCam.state = TrackState::Tracked;
  multiCam.hits = kHighHits;
  multiCam.corroboratingCamCount = kThreeCorrobCams;
  multiCam.score = kLowScore;
  multiCam.worldPos = BEVFormer::worldFromIsoEgo(ego).transformPoint({kRearReflX, kOffRoadY, kCorridorHeightY});
  EXPECT_FALSE(isUnconfirmedOffRoadVehicleTrack(isoFromWorld, multiCam));
}

TEST(UnitCalibCorrobSpatialTest, RemovedTrackIsAlwaysSkippedForGaussianEmission) {
  const EgoState ego{};
  const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
  Track3D rem{};
  rem.semantic = SemanticClass::Vehicle;
  rem.state = TrackState::Removed;
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromWorld, rem));
}

TEST(UnitCalibCorrobSpatialTest, StaticVoxelRejectsCeilingOverhangAboveMaxHeight) {
  const ActiveVoxel highStatic{kCorridorX, 0.0f, spatial::kStaticVoxMaxYM + 1.0f,
                               kCorridorX, 0.0f, SemanticClass::Static,
                               kStaticValidConf, 0.0f, 0.0f, kStaticSigma};
  EXPECT_FALSE(spatial::isGroundedStaticVoxel(highStatic));
}

TEST(UnitCalibCorrobSpatialTest, BevSupportMaskHasSupportOutOfBoundsAndClear) {
  BevSupportMask mask;
  mask.markCell(2, 2, kBevNx, kBevNy, 0);
  EXPECT_TRUE(mask.hasSupport(2, 2, kBevNx, kBevNy));
  EXPECT_FALSE(mask.hasSupport(kBevNx + 1, 2, kBevNx, kBevNy));
  mask.clear();
  EXPECT_FALSE(mask.hasSupport(2, 2, kBevNx, kBevNy));
}

TEST(UnitCalibCorrobSpatialTest, CalibDefaultParamsMatchExpectedBaselines) {
  EXPECT_GT(calib::kNightCalib.temperature, calib::kDayCalib.temperature);
  EXPECT_GT(calib::kSoiledCalib.temperature, calib::kDayCalib.temperature);
}

TEST(UnitCalibCorrobSpatialTest, TrackMinSoilProbIgnoresZeroMaskFallbackToCam0) {
  std::array<SoilCameraSummary, calib::kNumCams> cams{};
  cams[0] = {0, kMildSoilProb, 1.0f, 0.1f, 0.0f};
  for (int i = 1; i < calib::kNumCams; ++i) {
    cams[static_cast<size_t>(i)] = {i, kFullSoilProb, 1.0f, 0.1f, 0.0f};
  }
  Track3D tr{};
  tr.corroboratingCamMask = 0u;
  EXPECT_FLOAT_EQ(calib::trackMinSoilProb(tr, cams), kMildSoilProb);
}

TEST(UnitCalibCorrobSpatialTest, CamBitValidRangeProducesDistinctPowersOfTwo) {
  for (int c = 0; c < calib::kNumCams; ++c) {
    EXPECT_EQ(multicam::popcountMask(multicam::camBit(c)), 1);
  }
}

TEST(UnitCalibCorrobSpatialTest, ShouldSeedVoxelSignalSignEnforcesMinConfidence) {
  const ActiveVoxel weakSign{kCorridorX, kOffRoadY, kZeroHeightY, 0.0f, 0.0f,
                             SemanticClass::SignalSign, kLowProb, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(shouldSeedVoxelForGaussian(weakSign, kLowProb));
}

TEST(UnitCalibCorrobSpatialTest, ShouldSkipTrackLostPedestrianTimeAndSigmaGates) {
  const EgoState ego{};
  const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
  Track3D lostPed{};
  lostPed.semantic = SemanticClass::Pedestrian;
  lostPed.state = TrackState::Lost;
  lostPed.timeSinceUpdateSec = kLongLostSec;
  lostPed.posSigmaM = kHighSigmaM;
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromWorld, lostPed));
}

TEST(UnitCalibCorrobSpatialTest, TrackedVehicleRayFilterPreservesForegroundVehicleAtCloserRange) {
  const EgoState ego{};
  const Mat4 worldFromIso = BEVFormer::worldFromIsoEgo(ego);
  Track3D veh{};
  veh.semantic = SemanticClass::Vehicle;
  veh.state = TrackState::Tracked;
  veh.worldPos = worldFromIso.transformPoint({kSignFarBleedX, 0.0f, kCorridorHeightY});
  veh.halfExtents = {1.0f, 0.8f, 2.2f};

  TrackedVehicleRayFilter rf;
  rf.build(ego, {veh});
  const ActiveVoxel fg{kSignNearEgoX * 0.4f, 0.0f, kCorridorHeightY, 0.0f, 0.0f,
                       SemanticClass::Vehicle, kStaticValidConf, 0.0f, 0.0f, 0.1f};
  EXPECT_FALSE(rf.isVehicleRaySmear(fg));
}

TEST(UnitCalibCorrobSpatialTest, IsGroundedStaticGaussianRejectsTooLowOpacityAndZeroHeight) {
  spatial::GaussianPrimitive3D g{};
  g.meanOpacity = {kCorridorX, 0.05f, 0.0f, 0.10f};
  g.scaleSem = {kMidProb, kMidProb, kMidProb, static_cast<float>(static_cast<int>(SemanticClass::Static))};
  g.colorConf = {kMidProb, kMidProb, kMidProb, kStaticValidConf};
  EXPECT_FALSE(spatial::isGroundedStaticGaussian(g));
}

TEST(UnitCalibCorrobSpatialTest, ForEachRoadObstaclePureGaussianFiltersOverhangsAndCarriesVelocity) {
  const SimConfig cfg = loadCfg();
  WorldEngine world(cfg);
  const EgoState& ego = world.ego();
  const Vec3 pAhead = ego.pos + Vec3{std::sin(ego.yaw) * kCorridorX, kCorridorHeightY,
                                     std::cos(ego.yaw) * kCorridorX};
  PerceptionFrameOutput perc{};
  perc.v15Gaussians.push_back(V15Gaussian3D{
    {pAhead.x, pAhead.y, pAhead.z, kHighProb},
    {0.9f, 0.7f, 1.8f, static_cast<float>(static_cast<int>(SemanticClass::Vehicle))},
    {3.0f, 0.0f, 0.0f, 1.0f},
    {0.5f, 0.5f, 0.5f, kHighProb}});
  perc.v15Gaussians.push_back(V15Gaussian3D{
    {pAhead.x, pAhead.y, pAhead.z, kHighProb},
    {0.9f, 0.7f, 1.8f, static_cast<float>(static_cast<int>(SemanticClass::Overhang))},
    {0.0f, 0.0f, 0.0f, 0.0f},
    {0.5f, 0.5f, 0.5f, kHighProb}});
  int cnt = 0;
  spatial::forEachRoadObstacle(world, perc, kBlindMinConf, kBlindMaxH, 1u,
                               [&](const spatial::RoadObstacleSample& obs) {
                                 EXPECT_FLOAT_EQ(obs.vx, 3.0f);
                                 ++cnt;
                               });
  EXPECT_EQ(cnt, 1);
}

TEST(UnitCalibCorrobSpatialTest, BevSupportMaskZeroDimensionGridDoesNotCrashOrMark) {
  BevSupportMask mask;
  mask.markCell(0, 0, 0, kBevNy, 0);
  EXPECT_FALSE(mask.hasSupport(0, 0, 0, kBevNy));
}

}  // namespace
}  // namespace cybercab
