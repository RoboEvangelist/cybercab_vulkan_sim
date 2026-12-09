#include "MetricsEvalHelpers.hpp"
#include "TestPerceptionHelpers.hpp"
#include "config/SimConfig.hpp"
#include "core/Math.hpp"
#include "core/TraceLogger.hpp"
#include "perception/ByteTrack.hpp"
#include "perception/HeadingEstimator.hpp"
#include "perception/HeadingMath.hpp"
#include "perception/MultiCamCorroboration.hpp"
#include "perception/OccupancyFlowNet.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include "perception/sota/VoxelToGaussianInit.hpp"
#include "perception/v15/GaussianWorldModel.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include "planning/v15/AutoregSafety.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"
#include <gtest/gtest.h>
#include <json/json.h>
#include <malloc.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <vector>

namespace cybercab {
namespace {

using StaticHeadingGpuTest = testutil::SharedGpuMetricsTest;

constexpr float kControlStepSec = 1.0f / 36.0f;
constexpr float kQuarterTurnRad = kPi * 0.5f;
constexpr float kObliqueTurnRad = kPi * 0.25f;
constexpr float kDegHalfCircle = 180.0f;
constexpr int kCamW = 640;
constexpr int kCamH = 384;
constexpr int kZeroPixels = 0;
constexpr int kMainCamIdx = 0;
constexpr int kWideLeftCamIdx = 2;
constexpr float kMainCamHfovDeg = 50.0f;
constexpr float kUltrawideCamHfovDeg = 120.0f;
constexpr float kMainFocalPx = 680.0f;
constexpr float kHalfSpanFactor = 0.5f;
constexpr float kZeroFloat = 0.0f;
constexpr float kUnitFloat = 1.0f;
constexpr float kNegativeSign = -1.0f;
constexpr float kPositiveSign = 1.0f;
constexpr int kZeroInt = 0;
constexpr int kOneInt = 1;
constexpr int kTwoInt = 2;
constexpr int kModuloFour = 4;
constexpr size_t kZeroIdx = 0u;
constexpr size_t kExpectedSingleTrack = 1u;
constexpr long kZeroHeapDeltaBytes = 0L;

long heapAllocatedBytes() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
  return static_cast<long>(::mallinfo2().uordblks);
#else
  return static_cast<long>(::mallinfo().uordblks);
#endif
}

float absYawDiffRad(float a, float b) {
  return std::abs(wrapAngle(a - b));
}

float axisDiffRad(float a, float b) {
  const float d = absYawDiffRad(a, b);
  return std::min(d, kPi - d);
}

CameraIntrinsics makeIntrinsics(int w, int h, float f) {
  const float hfovRad = degToRad(kMainCamHfovDeg);
  return {f, f, static_cast<float>(w) * kHalfSpanFactor,
          static_cast<float>(h) * kHalfSpanFactor, hfovRad, hfovRad,
          kMainCamHfovDeg, w, h};
}

TEST(StaticHeadingUnitTest, FormulaUnitTests_MotionObservabilityAndEntropyMonotonicity) {
  constexpr float kRayDistZ = 20.0f;
  constexpr float kTestSpeedMs = 4.0f;
  constexpr float kTestDispM = 2.0f;
  constexpr float kExpectedRadialVelWeight = 0.35f;
  constexpr float kExpectedRadialDispWeight = 0.28f;
  constexpr float kDiagonalScale = 0.70710678f;
  constexpr float kMidSigA = 0.20f;
  constexpr float kMidSigB = 0.65f;
  constexpr float kMidSigC = 1.15f;
  constexpr float kLowMovingSig = 0.12f;
  constexpr float kNegativeSig = -0.15f;
  constexpr float kFormulaTol = 1e-3f;
  constexpr float kStrictTol = 1e-4f;

  // 1. Pure tangential motion at (0, 0, Z) along +X -> tangentialFrac == 1.0; plus ray-rotated displacement
  const Vec3 targetPos{kZeroFloat, kZeroFloat, kRayDistZ};
  const Vec3 egoPos{kZeroFloat, kZeroFloat, kZeroFloat};
  const Vec3 anchorOrigin{kZeroFloat, kZeroFloat, kRayDistZ};
  const MotionObservabilityStats tangVelOnly = HeadingEstimator::computeMotionObservability(
    targetPos, {kTestSpeedMs, kZeroFloat, kZeroFloat}, egoPos, anchorOrigin);
  EXPECT_NEAR(tangVelOnly.speedMs, kTestSpeedMs, kFormulaTol);
  EXPECT_NEAR(tangVelOnly.tangentialFrac, kUnitFloat, kFormulaTol);
  EXPECT_NEAR(tangVelOnly.effectiveSpeedMs, kTestSpeedMs, kFormulaTol);
  EXPECT_NEAR(tangVelOnly.effectiveDispM, kZeroFloat, kStrictTol);

  const float offsetHypot = std::hypot(kTestDispM, kRayDistZ);
  const float expectedTangFrac = kRayDistZ / offsetHypot;
  const float expectedTangDisp = (kTestDispM * kRayDistZ) / offsetHypot;
  const float expectedRadDisp = (kTestDispM * kTestDispM) / offsetHypot;
  const float expectedEffDisp =
    std::hypot(expectedTangDisp, kExpectedRadialDispWeight * expectedRadDisp);
  const MotionObservabilityStats tangDispStats = HeadingEstimator::computeMotionObservability(
    {kTestDispM, kZeroFloat, kRayDistZ}, {kTestSpeedMs, kZeroFloat, kZeroFloat},
    egoPos, anchorOrigin);
  EXPECT_NEAR(tangDispStats.tangentialFrac, expectedTangFrac, kFormulaTol);
  EXPECT_NEAR(tangDispStats.tangentialDispM, expectedTangDisp, kFormulaTol);
  EXPECT_NEAR(tangDispStats.radialDispM, expectedRadDisp, kFormulaTol);
  EXPECT_NEAR(tangDispStats.effectiveDispM, expectedEffDisp, kFormulaTol);

  // 2. Pure radial motion along +Z -> attenuated weight (0.35 vel, 0.28 disp)
  const MotionObservabilityStats radStats = HeadingEstimator::computeMotionObservability(
    {kZeroFloat, kZeroFloat, kRayDistZ + kTestDispM},
    {kZeroFloat, kZeroFloat, kTestSpeedMs}, egoPos, anchorOrigin);
  EXPECT_NEAR(radStats.speedMs, kTestSpeedMs, kFormulaTol);
  EXPECT_NEAR(radStats.tangentialFrac, kZeroFloat, kFormulaTol);
  EXPECT_NEAR(radStats.effectiveSpeedMs, kTestSpeedMs * kExpectedRadialVelWeight, kFormulaTol);
  EXPECT_NEAR(radStats.radialDispM, kTestDispM, kFormulaTol);
  EXPECT_NEAR(radStats.effectiveDispM, kTestDispM * kExpectedRadialDispWeight, kFormulaTol);

  // 3. 45-degree diagonal motion + zero-range + zero-speed edge cases
  const MotionObservabilityStats diagStats = HeadingEstimator::computeMotionObservability(
    targetPos, {kTestSpeedMs * kDiagonalScale, kZeroFloat, kTestSpeedMs * kDiagonalScale},
    egoPos, anchorOrigin);
  EXPECT_NEAR(diagStats.tangentialFrac, kDiagonalScale, kFormulaTol);
  const MotionObservabilityStats zeroRangeStats = HeadingEstimator::computeMotionObservability(
    egoPos, {kTestSpeedMs, kZeroFloat, kZeroFloat}, egoPos, egoPos);
  EXPECT_NEAR(zeroRangeStats.tangentialFrac, kUnitFloat, kFormulaTol);
  const MotionObservabilityStats zeroVelStats = HeadingEstimator::computeMotionObservability(
    targetPos, {}, egoPos, anchorOrigin);
  EXPECT_NEAR(zeroVelStats.speedMs, kZeroFloat, kStrictTol);
  EXPECT_NEAR(zeroVelStats.tangentialFrac, kUnitFloat, kFormulaTol);

  // 4. Circular differential entropy formula & high-entropy classifier
  const float eFloor = HeadingEstimator::normalizedHeadingEntropy(kMinMovingHeadingSigmaRad);
  const float eMove = HeadingEstimator::normalizedHeadingEntropy(kLowMovingSig);
  const float eVehStop = HeadingEstimator::normalizedHeadingEntropy(kMidSigA);
  const float eMid = HeadingEstimator::normalizedHeadingEntropy(kMidSigB);
  const float eWaitVru = HeadingEstimator::normalizedHeadingEntropy(kMidSigC);
  const float eMax = HeadingEstimator::normalizedHeadingEntropy(kUnobservableYawSigmaRad);
  EXPECT_NEAR(eFloor, kMinNormalizedEntropy, kStrictTol);
  EXPECT_NEAR(eMax, kMaxNormalizedEntropy, kStrictTol);
  EXPECT_LT(eMove, eVehStop);
  EXPECT_LT(eVehStop, eMid);
  EXPECT_LT(eMid, eWaitVru);
  EXPECT_LT(eWaitVru, eMax);
  EXPECT_FALSE(HeadingEstimator::isHighEntropyHeading(kLowMovingSig));
  EXPECT_FALSE(HeadingEstimator::isHighEntropyHeading(kMidSigA));
  EXPECT_TRUE(HeadingEstimator::isHighEntropyHeading(kMidSigC));
  EXPECT_TRUE(HeadingEstimator::isHighEntropyHeading(kUnobservableYawSigmaRad));

  // Non-finite or negative sigma fails safe to maximum entropy (1.0)
  EXPECT_NEAR(HeadingEstimator::normalizedHeadingEntropy(
    std::numeric_limits<float>::quiet_NaN()), kMaxNormalizedEntropy, kStrictTol);
  EXPECT_NEAR(HeadingEstimator::normalizedHeadingEntropy(
    std::numeric_limits<float>::infinity()), kMaxNormalizedEntropy, kStrictTol);
  EXPECT_NEAR(HeadingEstimator::normalizedHeadingEntropy(kNegativeSig),
              kMaxNormalizedEntropy, kStrictTol);
  EXPECT_TRUE(HeadingEstimator::isHighEntropyHeading(
    std::numeric_limits<float>::quiet_NaN()));
}

TEST(StaticHeadingUnitTest, H1ShapePriorResolvesDiverseVehiclesAndRejectsHighEntropyViews) {
  constexpr float kEgoYawRad = 0.0f;
  constexpr float kPedExtentXZ = 0.35f;
  constexpr float kPedExtentY = 0.90f;
  constexpr float kSedanX = 0.96f;
  constexpr float kSedanY = 0.72f;
  constexpr float kSedanZ = 2.18f;
  constexpr float kTruckX = 1.22f;
  constexpr float kTruckY = 1.55f;
  constexpr float kTruckZ = 2.90f;
  constexpr float kTargetZ = 18.0f;
  constexpr float kDetHNorm = 0.14f;
  constexpr float kSedanBroadWNorm = 0.25f;
  constexpr float kSedanLongWNorm = 0.10f;
  constexpr float kTruckBroadWNorm = 0.16f;
  constexpr float kTruckLongWNorm = 0.055f;
  constexpr float kObliqueAmbWNorm = 0.18f;
  constexpr float kOffAxisLateralXM = 8.0f;
  constexpr float kLowDetScore = 0.40f;
  constexpr float kTinyAngularHNorm = 0.03f;
  constexpr float kLeftClipCxNorm = 0.05f;
  constexpr float kRightClipCxNorm = 0.95f;
  constexpr float kCenterNorm = 0.50f;
  constexpr float kHighScore = 0.90f;
  constexpr float kCleanPatchWeight = 1.0f;
  constexpr float kSoiledPatchWeight = 0.30f;
  constexpr float kBoxSigma = 0.10f;
  constexpr float kMaxAxisErrRad = 0.05f;
  constexpr float kMaxPostLatchStepRad = 1e-4f;
  constexpr float kHighConfSample = 0.85f;
  constexpr int kLatchSteps = 8;

  const CameraIntrinsics intr = makeIntrinsics(kCamW, kCamH, kMainFocalPx);
  const Mat4 camFromWorld = Mat4::identity();
  const Vec3 worldPos{kZeroFloat, kSedanY, kTargetZ};
  const Vec3 pedHe{kPedExtentXZ, kPedExtentY, kPedExtentXZ};
  const Vec3 sedanHe{kSedanX, kSedanY, kSedanZ};
  const Vec3 truckHe{kTruckX, kTruckY, kTruckZ};

  // Isotropic VRU has zero shape axis observability
  const Detection2D pedDet{kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm,
                           kDetHNorm, kHighScore, SemanticClass::Pedestrian,
                           kCleanPatchWeight, kBoxSigma};
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    pedDet, kMainCamHfovDeg, intr, camFromWorld, worldPos, pedHe, kEgoYawRad).valid);

  // Border clipping (left/right), ultrawide lens, soiled lens, and ~45-deg oblique view rejected
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kLeftClipCxNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kRightClipCxNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kUltrawideCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kSoiledPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kObliqueAmbWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, {kOffAxisLateralXM, kSedanY, kTargetZ},
    sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kLowDetScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm, kTinyAngularHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad).valid);

  // Broadside-only resolution avoids ray-yaw parallax distortion on longitudinal/end-on vehicles
  const ShapeAxisObservation sedanBroad = HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad);
  const ShapeAxisObservation sedanLong = HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kSedanLongWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, sedanHe, kEgoYawRad);
  const ShapeAxisObservation truckBroad = HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kTruckBroadWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, truckHe, kEgoYawRad);
  const ShapeAxisObservation truckLong = HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kCenterNorm, kCenterNorm, kTruckLongWNorm, kDetHNorm,
     kHighScore, SemanticClass::Vehicle, kCleanPatchWeight, kBoxSigma},
    kMainCamHfovDeg, intr, camFromWorld, worldPos, truckHe, kEgoYawRad);
  ASSERT_TRUE(sedanBroad.valid && truckBroad.valid);
  EXPECT_FALSE(sedanLong.valid);
  EXPECT_FALSE(truckLong.valid);
  EXPECT_LT(axisDiffRad(sedanBroad.axisYaw, kQuarterTurnRad), kMaxAxisErrRad);
  EXPECT_LT(axisDiffRad(truckBroad.axisYaw, kQuarterTurnRad), kMaxAxisErrRad);

  // Sign-flip invariance via RP^1 double-angle fusion + latch behavior
  HeadingEstimatorState st{};
  Detection3D spawn = testutil::makeDet3D(SemanticClass::Vehicle, worldPos, kHighScore);
  spawn.yaw = sedanBroad.axisYaw;
  spawn.yawSigmaRad = sedanBroad.yawSigmaRad;
  spawn.shapeAxisConf = sedanBroad.confidence;
  HeadingEstimator::initFromSpawn(spawn, st);
  for (int i = kZeroInt; i < kLatchSteps; ++i) {
    const float flippedYaw =
      (i % kTwoInt == kZeroInt) ? sedanBroad.axisYaw : wrapAngle(sedanBroad.axisYaw + kPi);
    const float prevYaw = st.yaw;
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, worldPos, {}, {},
       kBoxSigma, kDefaultHeadingVelSigmaMs, flippedYaw, sedanBroad.confidence, false},
      st, HeadingMode::FusedH123);
    if (st.shapeAxisLatched) {
      EXPECT_LT(absYawDiffRad(st.yaw, prevYaw), kMaxPostLatchStepRad);
    }
  }
  EXPECT_TRUE(st.shapeAxisLatched);

  // Once true motion heading exists, fuseShapeObservation must NOT overwrite it
  st.hasMotionHeading = true;
  st.shapeAxisLatched = false;
  st.yaw = kObliqueTurnRad;
  HeadingEstimator::fuseShapeObservation(kQuarterTurnRad, kHighConfSample, st);
  EXPECT_LT(absYawDiffRad(st.yaw, kObliqueTurnRad), kMaxPostLatchStepRad);
}

TEST(StaticHeadingUnitTest, H2VelocityLatchFreezesOnStopHandlesUTurnReversalPureRadialMotionAndLostCoasting) {
  constexpr float kVehSpeedMs = 5.0f;
  constexpr float kPedSpeedMs = 1.4f;
  constexpr float kRadialSpeedMs = 5.5f;
  constexpr float kVehHeadingRad = 0.65f;
  constexpr float kPedHeadingRad = -1.10f;
  constexpr float kVehStartX = 12.0f;
  constexpr float kVehStartZ = 16.0f;
  constexpr float kPedStartX = 6.0f;
  constexpr float kPedStartZ = 14.0f;
  constexpr float kVehY = 0.72f;
  constexpr float kPedY = 0.90f;
  constexpr float kRadialJitterM = 0.35f;
  constexpr float kLatJitterM = 0.06f;
  constexpr int kMoveFrames = 36;
  constexpr int kStaticFrames = 60;
  constexpr int kUTurnFrames = 45;
  constexpr int kLostFrames = 8;
  constexpr int kCamHoldTicks = 2;
  constexpr float kMaxStopErrRad = 0.08f;
  constexpr float kMaxStaticStepRad = 1e-4f;
  constexpr float kMaxSlewStepRad = 0.16f;
  constexpr float kHighScore = 0.90f;
  constexpr float kPosSigmaM = 0.28f;
  constexpr float kVelSigmaM = 0.35f;

  const SimConfig cfg = SimConfig::defaultConfig();
  EgoState ego{};
  ego.pos = {kZeroFloat, kZeroFloat, kZeroFloat};
  ego.yaw = kZeroFloat;

  auto runStopProfile = [&](SemanticClass sem, float trueYaw, float speedMs,
                            float startX, float startZ, float y) {
    ByteTracker tracker(cfg);
    float px = startX;
    float pz = startZ;
    const float vx = std::sin(trueYaw) * speedMs;
    const float vz = std::cos(trueYaw) * speedMs;

    for (int f = kZeroInt; f < kMoveFrames; ++f) {
      px += vx * kControlStepSec;
      pz += vz * kControlStepSec;
      auto d = testutil::makeDet3D(sem, {px, y, pz}, kHighScore, kUnitFloat,
                                   kPosSigmaM, kMainCamIdx);
      tracker.update(kControlStepSec, ego, {d});
    }
    const auto movingTracks = tracker.activeTracks();
    ASSERT_EQ(movingTracks.size(), kExpectedSingleTrack);
    EXPECT_FALSE(movingTracks[kZeroIdx].headingLocked);
    EXPECT_LT(absYawDiffRad(movingTracks[kZeroIdx].yaw, trueYaw), kMaxStopErrRad);

    float maxStaticStep = kZeroFloat;
    float prevYaw = movingTracks[kZeroIdx].yaw;
    const float rLen = std::hypot(px, pz);
    const float rx = px / rLen;
    const float rz = pz / rLen;

    for (int f = kZeroInt; f < kStaticFrames; ++f) {
      const float sign = (f % kTwoInt == kZeroInt) ? kPositiveSign : kNegativeSign;
      const float jx = sign * (kRadialJitterM * rx - kLatJitterM * rz);
      const float jz = sign * (kRadialJitterM * rz + kLatJitterM * rx);
      const int cam = (f % kModuloFour < kCamHoldTicks) ? kMainCamIdx : kWideLeftCamIdx;
      auto d = testutil::makeDet3D(
        sem, {px + jx, y, pz + jz}, kHighScore, kUnitFloat, kPosSigmaM, cam);
      tracker.update(kControlStepSec, ego, {d});
      const auto active = tracker.activeTracks();
      ASSERT_EQ(active.size(), kExpectedSingleTrack);
      if (active[kZeroIdx].headingLocked) {
        maxStaticStep = std::max(
          maxStaticStep, absYawDiffRad(active[kZeroIdx].yaw, prevYaw));
      }
      prevYaw = active[kZeroIdx].yaw;
    }

    const auto finalTracks = tracker.activeTracks();
    ASSERT_EQ(finalTracks.size(), kExpectedSingleTrack);
    EXPECT_TRUE(finalTracks[kZeroIdx].headingLocked);
    EXPECT_LT(maxStaticStep, kMaxStaticStepRad);
    EXPECT_LT(absYawDiffRad(finalTracks[kZeroIdx].yaw, trueYaw), kMaxStopErrRad);
  };

  runStopProfile(SemanticClass::Vehicle, kVehHeadingRad, kVehSpeedMs,
                 kVehStartX, kVehStartZ, kVehY);
  runStopProfile(SemanticClass::Pedestrian, kPedHeadingRad, kPedSpeedMs,
                 kPedStartX, kPedStartZ, kPedY);

  // Antipodal 180-degree U-turn: zero singularity & bounded slew per step
  HeadingEstimatorState uSt{};
  Vec3 uPos{kVehStartX, kVehY, kVehStartZ};
  const Vec3 fwdVel{kZeroFloat, kZeroFloat, kVehSpeedMs};
  const Vec3 revVel{kZeroFloat, kZeroFloat, -kVehSpeedMs};
  HeadingEstimator::initFromSpawn(
    testutil::makeDet3D(SemanticClass::Vehicle, uPos, kHighScore), uSt);
  for (int i = kZeroInt; i < kMoveFrames; ++i) {
    uPos += fwdVel * kControlStepSec;
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, uPos, fwdVel, ego.pos,
       kPosSigmaM, kVelSigmaM, kZeroFloat, kZeroShapeAxisConf, false},
      uSt);
  }
  EXPECT_LT(absYawDiffRad(uSt.yaw, kZeroFloat), kMaxStopErrRad);
  for (int i = kZeroInt; i < kUTurnFrames; ++i) {
    const float prevYaw = uSt.yaw;
    uPos += revVel * kControlStepSec;
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, uPos, revVel, ego.pos,
       kPosSigmaM, kVelSigmaM, kZeroFloat, kZeroShapeAxisConf, false},
      uSt);
    EXPECT_TRUE(std::isfinite(uSt.yaw));
    EXPECT_LE(absYawDiffRad(uSt.yaw, prevYaw), kMaxSlewStepRad);
  }
  EXPECT_LT(absYawDiffRad(uSt.yaw, kPi), kMaxStopErrRad);

  // Sustained pure-radial away motion still unlocks cleanly when real displacement accumulates
  HeadingEstimatorState radSt{};
  Vec3 radPos{kZeroFloat, kVehY, kVehStartZ};
  const Vec3 radVel{kZeroFloat, kZeroFloat, kRadialSpeedMs};
  HeadingEstimator::initFromSpawn(
    testutil::makeDet3D(SemanticClass::Vehicle, radPos, kHighScore), radSt);
  for (int i = kZeroInt; i < kMoveFrames; ++i) {
    radPos += radVel * kControlStepSec;
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, radPos, radVel, ego.pos,
       kPosSigmaM, kVelSigmaM, kZeroFloat, kZeroShapeAxisConf, false},
      radSt);
  }
  EXPECT_FALSE(radSt.locked);
  EXPECT_LT(absYawDiffRad(radSt.yaw, kZeroFloat), kMaxStopErrRad);

  // Unmatched occlusion / Lost steps lock heading and grow uncertainty safely
  const float lostStartYaw = radSt.yaw;
  const float lostStartSig = radSt.yawSigmaRad;
  for (int i = kZeroInt; i < kLostFrames; ++i) {
    HeadingEstimator::onUnmatchedStep(
      kControlStepSec, SemanticClass::Vehicle, radPos, radSt);
    EXPECT_TRUE(radSt.locked);
    EXPECT_LT(absYawDiffRad(radSt.yaw, lostStartYaw), kMaxStaticStepRad);
  }
  EXPECT_GT(radSt.yawSigmaRad, lostStartSig);
}

TEST(StaticHeadingUnitTest, H3ZeroVelocityUncertaintyHighEntropyAndMultiCamCorroboration) {
  constexpr float kVehSpeedMs = 4.5f;
  constexpr float kPedSpeedMs = 1.4f;
  constexpr float kStartDistM = 14.0f;
  constexpr float kBornStaticPedX = 2.0f;
  constexpr float kVehY = 0.72f;
  constexpr float kPedY = 0.90f;
  constexpr int kMoveFrames = 32;
  constexpr int kHoldFrames = 72;
  constexpr float kMaxMovingSigmaRad = 0.35f;
  constexpr float kMaxStoppedVehSigmaRad = 0.39f;
  constexpr float kMinStoppedVruSigmaRad = 0.65f;
  constexpr float kMaxStoppedVruSigmaRad = 1.16f;
  constexpr float kSigmaEpsRad = 1e-4f;
  constexpr float kHighScore = 0.90f;
  constexpr float kPosSigmaM = 0.25f;
  constexpr float kClippedShapeConf = 0.0f;
  constexpr float kCleanShapeConf = 0.82f;
  constexpr float kCleanShapeSigmaRad = 0.41f;
  constexpr float kSoiledWeight = 0.20f;

  const SimConfig cfg = SimConfig::defaultConfig();
  EgoState ego{};
  ego.pos = {kZeroFloat, kZeroFloat, kZeroFloat};
  ego.yaw = kZeroFloat;

  auto measureStoppedSigma = [&](SemanticClass sem, float speedMs, float y) -> float {
    ByteTracker tracker(cfg);
    float posX = kZeroFloat;
    for (int f = kZeroInt; f < kMoveFrames; ++f) {
      posX += speedMs * kControlStepSec;
      auto d = testutil::makeDet3D(sem, {posX, y, kStartDistM}, kHighScore,
                                   kUnitFloat, kPosSigmaM);
      tracker.update(kControlStepSec, ego, {d});
    }
    const auto moving = tracker.activeTracks();
    EXPECT_EQ(moving.size(), kExpectedSingleTrack);
    if (!moving.empty()) {
      EXPECT_LT(moving[kZeroIdx].yawSigmaRad, kMaxMovingSigmaRad);
      EXPECT_FALSE(HeadingEstimator::isHighEntropyHeading(moving[kZeroIdx].yawSigmaRad));
    }
    for (int f = kZeroInt; f < kHoldFrames; ++f) {
      auto d = testutil::makeDet3D(sem, {posX, y, kStartDistM}, kHighScore,
                                   kUnitFloat, kPosSigmaM);
      tracker.update(kControlStepSec, ego, {d});
    }
    const auto held = tracker.activeTracks();
    EXPECT_EQ(held.size(), kExpectedSingleTrack);
    return held.empty() ? kZeroFloat : held[kZeroIdx].yawSigmaRad;
  };

  const float vehStoppedSigma = measureStoppedSigma(SemanticClass::Vehicle, kVehSpeedMs, kVehY);
  const float vruStoppedSigma = measureStoppedSigma(SemanticClass::Pedestrian, kPedSpeedMs, kPedY);
  EXPECT_LE(vehStoppedSigma, kMaxStoppedVehSigmaRad);
  EXPECT_GT(vruStoppedSigma, kMinStoppedVruSigmaRad);
  EXPECT_LE(vruStoppedSigma, kMaxStoppedVruSigmaRad);
  EXPECT_GT(vruStoppedSigma, vehStoppedSigma);
  EXPECT_FALSE(HeadingEstimator::isHighEntropyHeading(vehStoppedSigma));
  EXPECT_TRUE(HeadingEstimator::isHighEntropyHeading(vruStoppedSigma));

  // Born-static VRU retains maximal unobservable heading entropy (1.0)
  ByteTracker bornStaticTracker(cfg);
  for (int f = kZeroInt; f < kMoveFrames; ++f) {
    auto d = testutil::makeDet3D(SemanticClass::Pedestrian,
                                 {kBornStaticPedX, kPedY, kStartDistM},
                                 kHighScore, kUnitFloat, kPosSigmaM);
    bornStaticTracker.update(kControlStepSec, ego, {d});
  }
  const auto staticVru = bornStaticTracker.activeTracks();
  ASSERT_EQ(staticVru.size(), kExpectedSingleTrack);
  EXPECT_TRUE(staticVru[kZeroIdx].headingLocked);
  EXPECT_NEAR(staticVru[kZeroIdx].yawSigmaRad, kUnobservableYawSigmaRad, kSigmaEpsRad);
  EXPECT_TRUE(HeadingEstimator::isHighEntropyHeading(staticVru[kZeroIdx].yawSigmaRad));

  // MultiCamCorroboration adopts higher-confidence unclipped shape axis over clipped primary
  Detection3D keep = testutil::makeDet3D(
    SemanticClass::Vehicle, {kZeroFloat, kVehY, kStartDistM}, kHighScore,
    kUnitFloat, kPosSigmaM, kMainCamIdx);
  keep.yaw = kZeroFloat;
  keep.shapeAxisConf = kClippedShapeConf;
  keep.yawSigmaRad = kUnobservableYawSigmaRad;

  Detection3D unclippedCand = testutil::makeDet3D(
    SemanticClass::Vehicle, {kZeroFloat, kVehY, kStartDistM}, kHighScore,
    kUnitFloat, kPosSigmaM, kWideLeftCamIdx);
  unclippedCand.yaw = kQuarterTurnRad;
  unclippedCand.shapeAxisConf = kCleanShapeConf;
  unclippedCand.yawSigmaRad = kCleanShapeSigmaRad;
  multicam::applyDetectionCorroboration(keep, unclippedCand);
  EXPECT_NEAR(keep.yaw, kQuarterTurnRad, kSigmaEpsRad);
  EXPECT_NEAR(keep.shapeAxisConf, kCleanShapeConf, kSigmaEpsRad);
  EXPECT_NEAR(keep.yawSigmaRad, kCleanShapeSigmaRad, kSigmaEpsRad);

  // Soiled candidate or class mismatch must NOT overwrite keep's shape axis
  Detection3D soiledCand = unclippedCand;
  soiledCand.yaw = kObliqueTurnRad;
  soiledCand.camWeight = kSoiledWeight;
  multicam::applyDetectionCorroboration(keep, soiledCand);
  EXPECT_NEAR(keep.yaw, kQuarterTurnRad, kSigmaEpsRad);
}

TEST(StaticHeadingUnitTest, FmeaFailureCasesAndPipelineContractValidation) {
  constexpr float kBadNegativeSigma = -0.10f;
  constexpr float kBadOverConf = 1.25f;
  constexpr float kValidScore = 0.90f;
  constexpr float kValidRangeM = 12.0f;
  constexpr float kValidSigmaM = 0.30f;
  constexpr float kZeroExtent = 0.0f;
  constexpr float kNormBoxSpan = 0.15f;
  constexpr float kNormBoxCenter = 0.50f;
  constexpr float kNegativeDt = -0.05f;
  constexpr int kValidTrackId = 3;
  constexpr int kValidHits = 2;

  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kInf = std::numeric_limits<float>::infinity();

  // 1. Pipeline contract validators reject NaN / negative yawSigmaRad & out-of-range shapeAxisConf
  Detection3D det = testutil::makeDet3D(
    SemanticClass::Vehicle, {kZeroFloat, kValidSigmaM, kValidRangeM}, kValidScore);
  EXPECT_TRUE(pipeline::isValidDetection3D(det));
  det.yawSigmaRad = kNaN;
  EXPECT_FALSE(pipeline::isValidDetection3D(det));
  det.yawSigmaRad = kBadNegativeSigma;
  EXPECT_FALSE(pipeline::isValidDetection3D(det));
  det.yawSigmaRad = kUnobservableYawSigmaRad;
  det.shapeAxisConf = kBadOverConf;
  EXPECT_FALSE(pipeline::isValidDetection3D(det));
  det.shapeAxisConf = kZeroShapeAxisConf;
  EXPECT_TRUE(pipeline::isValidDetection3D(det));

  Track3D tr{};
  tr.trackId = kValidTrackId;
  tr.state = TrackState::Tracked;
  tr.hits = kValidHits;
  tr.score = kValidScore;
  tr.posSigmaM = kValidSigmaM;
  tr.yawSigmaRad = kUnobservableYawSigmaRad;
  EXPECT_TRUE(pipeline::isValidTrack3D(tr));
  tr.yawSigmaRad = kInf;
  EXPECT_FALSE(pipeline::isValidTrack3D(tr));
  tr.yawSigmaRad = kBadNegativeSigma;
  EXPECT_FALSE(pipeline::isValidTrack3D(tr));

  // 2. Degenerate / non-finite inputs into every HeadingEstimator method stay finite & crash-free
  const float hfovRad = degToRad(kMainCamHfovDeg);
  const CameraIntrinsics badIntr{kZeroFloat, kMainFocalPx, kZeroFloat, kZeroFloat,
                                 hfovRad, hfovRad, kMainCamHfovDeg,
                                 kZeroPixels, kCamH};
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kNormBoxCenter, kNormBoxCenter, kNormBoxSpan, kNormBoxSpan,
     kValidScore, SemanticClass::Vehicle, kUnitFloat, kValidSigmaM},
    kMainCamHfovDeg, badIntr, Mat4::identity(), {kZeroFloat, kZeroFloat, kValidRangeM},
    {kUnitFloat, kUnitFloat, kUnitFloat}, kZeroFloat).valid);
  EXPECT_FALSE(HeadingEstimator::estimateShapeAxisFromDet2D(
    {kMainCamIdx, kNormBoxCenter, kNormBoxCenter, kNormBoxSpan, kNormBoxSpan,
     kValidScore, SemanticClass::Vehicle, kUnitFloat, kValidSigmaM},
    kMainCamHfovDeg, makeIntrinsics(kCamW, kCamH, kMainFocalPx), Mat4::identity(),
    {kZeroFloat, kZeroFloat, kValidRangeM}, {kZeroExtent, kUnitFloat, kUnitFloat},
    kNaN).valid);

  HeadingEstimatorState uninitSt{};
  HeadingEstimator::onUnmatchedStep(kControlStepSec, SemanticClass::Pedestrian,
                                    {kNaN, kZeroFloat, kZeroFloat}, uninitSt);
  EXPECT_FALSE(uninitSt.initialized);

  Detection3D nanSpawn = det;
  nanSpawn.worldPos = {kNaN, kZeroFloat, kInf};
  nanSpawn.yaw = kNaN;
  nanSpawn.yawSigmaRad = kNegativeDt;
  nanSpawn.shapeAxisConf = kNaN;
  HeadingEstimator::initFromSpawn(nanSpawn, uninitSt);
  EXPECT_TRUE(std::isfinite(uninitSt.yaw));
  EXPECT_TRUE(std::isfinite(uninitSt.yawSigmaRad));
  EXPECT_TRUE(std::isfinite(uninitSt.anchorPos.x));

  HeadingEstimator::fuseShapeObservation(kNaN, kInf, uninitSt);
  EXPECT_TRUE(std::isfinite(uninitSt.yaw));
  HeadingEstimator::onMatchedUpdate(
    {kNegativeDt, SemanticClass::Pedestrian, {kNaN, kZeroFloat, kZeroFloat},
     {kInf, kZeroFloat, kNaN}, {kZeroFloat, kZeroFloat, kZeroFloat},
     kNaN, kNaN, kNaN, kNaN, true},
    uninitSt);
  EXPECT_TRUE(std::isfinite(uninitSt.yaw));
  EXPECT_TRUE(std::isfinite(uninitSt.yawSigmaRad));
}

TEST(StaticHeadingUnitTest, AblationFusedH123OutperformsSingleHypothesesWithZeroHeapAllocs) {
  constexpr float kCrossAxisRad = kQuarterTurnRad;
  constexpr float kMoveYawRad = 0.35f;
  constexpr float kJitterAmpM = 0.25f;
  constexpr float kVruNoiseVxMs = 0.45f;
  constexpr float kVruNoiseVzMs = 0.65f;
  constexpr float kShapeConf = 0.80f;
  constexpr float kVehPosSigmaM = 0.28f;
  constexpr float kVehVelSigmaMs = 0.35f;
  constexpr float kCrossDistZ = 22.0f;
  constexpr float kStaticVruX = 4.0f;
  constexpr float kStaticVruZ = 15.0f;
  constexpr float kMoveStartX = 2.0f;
  constexpr float kMoveStartZ = 18.0f;
  constexpr float kMoveSpdMs = 6.0f;
  constexpr float kVehY = 0.72f;
  constexpr float kPedY = 0.90f;
  constexpr float kHighScore = 0.90f;
  constexpr int kSteps = 45;
  constexpr int kWarmupSteps = 10;
  constexpr int kSteadySteps = 40;
  constexpr float kMaxCrossAxisErrDeg = 5.0f;
  constexpr float kMaxMoveErrDeg = 8.0f;
  constexpr float kMaxStaticVruStepDeg = 0.1f;
  constexpr float kMinH1MoveErrDeg = 18.0f;
  constexpr float kMinH2CrossErrDeg = 40.0f;

  auto runMode = [&](HeadingMode mode,
                     float& outCrossVehAxisErrDeg,
                     float& outBornVruMaxStepDeg,
                     float& outMovingVehErrDeg) {
    HeadingEstimatorState crossSt{};
    const Vec3 crossPos{kZeroFloat, kVehY, kCrossDistZ};
    Detection3D crossSpawn = testutil::makeDet3D(SemanticClass::Vehicle, crossPos, kHighScore);
    crossSpawn.yaw = (mode == HeadingMode::ShapeOnlyH1 || mode == HeadingMode::FusedH123)
      ? kCrossAxisRad : kZeroFloat;
    crossSpawn.shapeAxisConf = kShapeConf;
    HeadingEstimator::initFromSpawn(crossSpawn, crossSt);

    for (int i = kZeroInt; i < kSteps; ++i) {
      const float sign = (i % kTwoInt == kZeroInt) ? kPositiveSign : kNegativeSign;
      const float vzNoise = sign * kJitterAmpM / kControlStepSec;
      const float shapeMeas =
        (i % kTwoInt == kZeroInt) ? kCrossAxisRad : wrapAngle(kCrossAxisRad + kPi);
      HeadingEstimator::onMatchedUpdate(
        {kControlStepSec, SemanticClass::Vehicle, crossPos,
         {kZeroFloat, kZeroFloat, vzNoise}, {}, kVehPosSigmaM, kVehVelSigmaMs,
         shapeMeas, kShapeConf, false},
        crossSt, mode);
    }
    outCrossVehAxisErrDeg = radToDeg(axisDiffRad(crossSt.yaw, kCrossAxisRad));

    HeadingEstimatorState vruSt{};
    const Vec3 vruPos{kStaticVruX, kPedY, kStaticVruZ};
    HeadingEstimator::initFromSpawn(
      testutil::makeDet3D(SemanticClass::Pedestrian, vruPos, kHighScore), vruSt);
    float prevVruYaw = vruSt.yaw;
    float maxVruStep = kZeroFloat;
    for (int i = kZeroInt; i < kSteps; ++i) {
      const float sign = (i % kTwoInt == kZeroInt) ? kPositiveSign : kNegativeSign;
      HeadingEstimator::onMatchedUpdate(
        {kControlStepSec, SemanticClass::Pedestrian, vruPos,
         {sign * kVruNoiseVxMs, kZeroFloat, sign * kVruNoiseVzMs}, {},
         kVehPosSigmaM, kVehVelSigmaMs, kZeroFloat, kZeroShapeAxisConf, false},
        vruSt, mode);
      maxVruStep = std::max(maxVruStep, radToDeg(absYawDiffRad(vruSt.yaw, prevVruYaw)));
      prevVruYaw = vruSt.yaw;
    }
    outBornVruMaxStepDeg = maxVruStep;

    HeadingEstimatorState moveSt{};
    Vec3 movePos{kMoveStartX, kVehY, kMoveStartZ};
    const Vec3 moveVel{std::sin(kMoveYawRad) * kMoveSpdMs, kZeroFloat,
                       std::cos(kMoveYawRad) * kMoveSpdMs};
    HeadingEstimator::initFromSpawn(
      testutil::makeDet3D(SemanticClass::Vehicle, movePos, kHighScore), moveSt);
    for (int i = kZeroInt; i < kSteps; ++i) {
      movePos += moveVel * kControlStepSec;
      HeadingEstimator::onMatchedUpdate(
        {kControlStepSec, SemanticClass::Vehicle, movePos, moveVel, {},
         kVehPosSigmaM, kVehVelSigmaMs, kZeroFloat, kShapeConf, false},
        moveSt, mode);
    }
    outMovingVehErrDeg = radToDeg(absYawDiffRad(moveSt.yaw, kMoveYawRad));
  };

  float h1Cross = kZeroFloat, h1Vru = kZeroFloat, h1Move = kZeroFloat;
  float h2Cross = kZeroFloat, h2Vru = kZeroFloat, h2Move = kZeroFloat;
  float h3Cross = kZeroFloat, h3Vru = kZeroFloat, h3Move = kZeroFloat;
  float fCross = kZeroFloat, fVru = kZeroFloat, fMove = kZeroFloat;

  runMode(HeadingMode::ShapeOnlyH1, h1Cross, h1Vru, h1Move);
  runMode(HeadingMode::VelocityLatchOnlyH2, h2Cross, h2Vru, h2Move);
  runMode(HeadingMode::UncertOnlyH3, h3Cross, h3Vru, h3Move);
  runMode(HeadingMode::FusedH123, fCross, fVru, fMove);

  EXPECT_GT(h1Move, kMinH1MoveErrDeg);
  EXPECT_GT(h2Cross, kMinH2CrossErrDeg);
  EXPECT_GT(h3Vru, kDegHalfCircle * kHalfSpanFactor);

  EXPECT_LT(fCross, kMaxCrossAxisErrDeg);
  EXPECT_LT(fVru, kMaxStaticVruStepDeg);
  EXPECT_LT(fMove, kMaxMoveErrDeg);

  // Steady-state zero heap allocation invariant for ByteTracker + HeadingEstimator
  const SimConfig cfg = SimConfig::defaultConfig();
  ByteTracker tracker(cfg);
  const EgoState ego{};
  std::vector<Detection3D> dets(kExpectedSingleTrack);
  std::vector<Track3D> outTracks;
  outTracks.reserve(static_cast<size_t>(cfg.btMaxTracks));
  dets[kZeroIdx] = testutil::makeDet3D(
    SemanticClass::Vehicle, {kMoveStartX, kVehY, kMoveStartZ}, kHighScore);
  for (int i = kZeroInt; i < kWarmupSteps; ++i) {
    tracker.update(kControlStepSec, ego, dets);
    tracker.collectActiveTracks(outTracks);
  }
  const long h0 = heapAllocatedBytes();
  for (int i = kZeroInt; i < kSteadySteps; ++i) {
    tracker.update(kControlStepSec, ego, dets);
    tracker.collectActiveTracks(outTracks);
  }
  EXPECT_EQ(heapAllocatedBytes() - h0, kZeroHeapDeltaBytes);
}

TEST(StaticHeadingUnitTest, H3UncertaintyMathFormulasInvariantsAndFailureCases) {
  constexpr float kLowSigRad = 0.14f;
  constexpr float kMidSigRad = 0.40f;
  constexpr float kHighSigRad = 1.10f;
  constexpr float kCapExceedSigRad = 2.40f;
  constexpr float kNegSigRad = -0.25f;
  constexpr float kScaleVal = 0.25f;
  constexpr float kCapAngleRad = 0.45f;
  constexpr float kNegScaleVal = -0.30f;
  constexpr float kVehHxM = 0.96f;
  constexpr float kVehHzM = 2.18f;
  constexpr float kPedHxzM = 0.35f;
  constexpr float kDirDiagComp = 0.70710678f;
  constexpr float kFormulaTol = 1e-4f;
  constexpr float kTraceTol = 1e-3f;
  constexpr int kSigmaSweepCount = 4;

  const float kNaN = std::numeric_limits<float>::quiet_NaN();
  const float kPosInf = std::numeric_limits<float>::infinity();
  const float kNegInf = -std::numeric_limits<float>::infinity();

  // 1. safeHighEntropySigmaRad gates low entropy to 0 and fails safe to pi/2 on non-finite/negative
  EXPECT_NEAR(safeHighEntropySigmaRad(kLowSigRad), kZeroAngleRad, kFormulaTol);
  EXPECT_NEAR(safeHighEntropySigmaRad(kHighSigRad), kHighSigRad, kFormulaTol);
  EXPECT_NEAR(safeHighEntropySigmaRad(kNaN), kUnobservableYawSigmaRad, kFormulaTol);
  EXPECT_NEAR(safeHighEntropySigmaRad(kPosInf), kUnobservableYawSigmaRad, kFormulaTol);
  EXPECT_NEAR(safeHighEntropySigmaRad(kNegInf), kUnobservableYawSigmaRad, kFormulaTol);
  EXPECT_NEAR(safeHighEntropySigmaRad(kNegSigRad), kUnobservableYawSigmaRad, kFormulaTol);

  // 2. headingUncertaintyAngleRad: zero, linear interior, cap saturation, and invalid guards
  EXPECT_NEAR(headingUncertaintyAngleRad(kZeroAngleRad, kScaleVal, kCapAngleRad),
              kZeroAngleRad, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kMidSigRad, kScaleVal, kCapAngleRad),
              kMidSigRad * kScaleVal, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kCapExceedSigRad, kScaleVal, kCapAngleRad),
              kCapAngleRad, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kNaN, kScaleVal, kCapAngleRad),
              kZeroAngleRad, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kPosInf, kScaleVal, kCapAngleRad),
              kZeroAngleRad, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kNegSigRad, kScaleVal, kCapAngleRad),
              kZeroAngleRad, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kHighSigRad, kNegScaleVal, kCapAngleRad),
              kZeroAngleRad, kFormulaTol);
  EXPECT_NEAR(headingUncertaintyAngleRad(kHighSigRad, kScaleVal, kNegSigRad),
              kZeroAngleRad, kFormulaTol);

  // 3. marginalizeHalfExtentsByYawSigma: exact analytical check, trace conservation, isotropy, monotonicity
  const MarginalizedHalfExtents idMarg = marginalizeHalfExtentsByYawSigma(
    kVehHxM, kVehHzM, kZeroAngleRad, kGaussianYawUncertScale, kGaussianYawUncertMaxSigRad);
  EXPECT_NEAR(idMarg.hx, kVehHxM, kFormulaTol);
  EXPECT_NEAR(idMarg.hz, kVehHzM, kFormulaTol);

  const float sigEff = kHighSigRad * kGaussianYawUncertScale;
  const float c2 = std::exp(kNegTwoVarFactor * sigEff * sigEff);
  const float wSelf = kHalfMixWeight * (kUnitWeight + c2);
  const float wCross = kHalfMixWeight * (kUnitWeight - c2);
  const float expHx = std::sqrt(kVehHxM * kVehHxM * wSelf + kVehHzM * kVehHzM * wCross);
  const float expHz = std::sqrt(kVehHzM * kVehHzM * wSelf + kVehHxM * kVehHxM * wCross);
  const MarginalizedHalfExtents highMarg = marginalizeHalfExtentsByYawSigma(
    kVehHxM, kVehHzM, kHighSigRad, kGaussianYawUncertScale, kGaussianYawUncertMaxSigRad);
  EXPECT_NEAR(highMarg.hx, expHx, kFormulaTol);
  EXPECT_NEAR(highMarg.hz, expHz, kFormulaTol);

  const float origTrace = kVehHxM * kVehHxM + kVehHzM * kVehHzM;
  const float sigSweep[kSigmaSweepCount] = {
    kLowSigRad, kMidSigRad, kHighSigRad, kUnobservableYawSigmaRad};
  float prevMargHx = kVehHxM;
  float prevMargHz = kVehHzM;
  for (int i = kZeroInt; i < kSigmaSweepCount; ++i) {
    const MarginalizedHalfExtents m = marginalizeHalfExtentsByYawSigma(
      kVehHxM, kVehHzM, sigSweep[i], kGaussianYawUncertScale, kGaussianYawUncertMaxSigRad);
    EXPECT_NEAR(m.hx * m.hx + m.hz * m.hz, origTrace, kTraceTol);
    EXPECT_GT(m.hx, prevMargHx);
    EXPECT_LT(m.hz, prevMargHz);
    prevMargHx = m.hx;
    prevMargHz = m.hz;

    // Isotropic VRUs remain invariant under yaw marginalization
    const MarginalizedHalfExtents pedMarg = marginalizeHalfExtentsByYawSigma(
      kPedHxzM, kPedHxzM, sigSweep[i], kGaussianYawUncertScale, kGaussianYawUncertMaxSigRad);
    EXPECT_NEAR(pedMarg.hx, kPedHxzM, kFormulaTol);
    EXPECT_NEAR(pedMarg.hz, kPedHxzM, kFormulaTol);
  }

  const MarginalizedHalfExtents badExtMarg = marginalizeHalfExtentsByYawSigma(
    kNaN, kNegSigRad, kHighSigRad, kGaussianYawUncertScale, kGaussianYawUncertMaxSigRad);
  EXPECT_NEAR(badExtMarg.hx, kZeroHalfExtentM, kFormulaTol);
  EXPECT_NEAR(badExtMarg.hz, kZeroHalfExtentM, kFormulaTol);

  // 4. projectUncertainObbExtents: nominal equivalence, conservative widening across headings & invalid guards
  const float yaws[kSigmaSweepCount] = {
    kZeroFloat, kObliqueTurnRad, kQuarterTurnRad, kPi};
  const float dirX = kDirDiagComp;
  const float dirZ = kDirDiagComp;
  for (int i = kZeroInt; i < kSigmaSweepCount; ++i) {
    const ProjectedObbExtents nom = projectUncertainObbExtents(
      kVehHxM, kVehHzM, yaws[i], kZeroAngleRad, dirX, dirZ, kScaleVal, kCapAngleRad);
    const float sx = std::sin(yaws[i]);
    const float cz = std::cos(yaws[i]);
    const float refLon =
      std::abs(sx * dirX + cz * dirZ) * kVehHzM + std::abs(cz * dirX - sx * dirZ) * kVehHxM;
    const float refLat =
      std::abs(-sx * dirZ + cz * dirX) * kVehHzM + std::abs(cz * dirZ + sx * dirX) * kVehHxM;
    EXPECT_NEAR(nom.longProj, refLon, kFormulaTol);
    EXPECT_NEAR(nom.latProj, refLat, kFormulaTol);

    const ProjectedObbExtents wid = projectUncertainObbExtents(
      kVehHxM, kVehHzM, yaws[i], kUnobservableYawSigmaRad, dirX, dirZ, kScaleVal, kCapAngleRad);
    EXPECT_GE(wid.longProj, nom.longProj);
    EXPECT_GE(wid.latProj, nom.latProj);
  }
  const ProjectedObbExtents axisAlignedWid = projectUncertainObbExtents(
    kVehHxM, kVehHzM, kZeroFloat, kUnobservableYawSigmaRad,
    kZeroFloat, kUnitFloat, kScaleVal, kCapAngleRad);
  EXPECT_GT(axisAlignedWid.latProj, kVehHxM);

  const ProjectedObbExtents badProj = projectUncertainObbExtents(
    kVehHxM, kNaN, kZeroFloat, kHighSigRad, dirX, dirZ, kScaleVal, kCapAngleRad);
  EXPECT_NEAR(badProj.longProj, kZeroHalfExtentM, kFormulaTol);
  EXPECT_NEAR(badProj.latProj, kZeroHalfExtentM, kFormulaTol);
}

TEST(StaticHeadingUnitTest,
     H2ShapeLatchedBroadsideVehicleResistsCentroidParallaxAndUnlocksOnRealMotion) {
  constexpr float kTruckX = 1.22f;
  constexpr float kTruckY = 1.55f;
  constexpr float kTruckZ = 2.90f;
  constexpr float kAnchorX = 0.0f;
  constexpr float kAnchorZ = 18.0f;
  constexpr float kParallaxDriftM = 1.20f;
  constexpr float kApparentParallaxVelMs = 2.20f;
  constexpr float kRealTravelSpeedMs = 4.50f;
  constexpr float kMotionYawRad = 0.95f;
  constexpr float kShapeConf = 0.85f;
  constexpr float kPosSigmaM = 0.22f;
  constexpr float kVelSigmaMs = 0.30f;
  constexpr float kHighScore = 0.92f;
  constexpr float kMaxLockedStepRad = 1e-4f;
  constexpr float kMaxMoveYawErrRad = 0.20f;
  constexpr int kLatchSteps = 4;
  constexpr int kParallaxSteps = 10;
  constexpr int kRealMoveSteps = 36;

  // 1. Spawn and latch broadside axis (+pi/2)
  HeadingEstimatorState st{};
  const Vec3 anchor{kAnchorX, kTruckY, kAnchorZ};
  Detection3D spawn = testutil::makeDet3D(SemanticClass::Vehicle, anchor, kHighScore);
  spawn.halfExtents = {kTruckX, kTruckY, kTruckZ};
  spawn.yaw = kQuarterTurnRad;
  spawn.shapeAxisConf = kShapeConf;
  HeadingEstimator::initFromSpawn(spawn, st);
  for (int i = kZeroInt; i < kLatchSteps; ++i) {
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, anchor, {}, {},
       kPosSigmaM, kVelSigmaMs, kQuarterTurnRad, kShapeConf, false},
      st, HeadingMode::FusedH123);
  }
  ASSERT_TRUE(st.shapeAxisLatched);
  ASSERT_TRUE(st.locked);
  const float latchedYaw = st.yaw;

  // 2. Feed 1.20m apparent centroid parallax (< 1.75m latched guard): must stay locked
  const Vec3 parallaxPos{kAnchorX + kParallaxDriftM, kTruckY, kAnchorZ};
  const Vec3 parallaxVel{kApparentParallaxVelMs, kZeroFloat, kZeroFloat};
  for (int i = kZeroInt; i < kParallaxSteps; ++i) {
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, parallaxPos, parallaxVel, {},
       kPosSigmaM, kVelSigmaMs, kQuarterTurnRad, kShapeConf, false},
      st, HeadingMode::FusedH123);
    EXPECT_TRUE(st.locked);
    EXPECT_LT(absYawDiffRad(st.yaw, latchedYaw), kMaxLockedStepRad);
  }

  // 3. Apply sustained real tangential motion (> 1.75m): unlocks cleanly and tracks motion yaw
  Vec3 movePos = anchor;
  const Vec3 moveVel{std::sin(kMotionYawRad) * kRealTravelSpeedMs,
                     kZeroFloat,
                     std::cos(kMotionYawRad) * kRealTravelSpeedMs};
  for (int i = kZeroInt; i < kRealMoveSteps; ++i) {
    movePos += moveVel * kControlStepSec;
    HeadingEstimator::onMatchedUpdate(
      {kControlStepSec, SemanticClass::Vehicle, movePos, moveVel, {},
       kPosSigmaM, kVelSigmaMs, kZeroFloat, kZeroShapeAxisConf, false},
      st, HeadingMode::FusedH123);
  }
  EXPECT_FALSE(st.locked);
  EXPECT_LT(absYawDiffRad(st.yaw, kMotionYawRad), kMaxMoveYawErrRad);
}

TEST(StaticHeadingUnitTest, DownstreamH3ConsumersAndVoxelSignPoleFilters) {
  constexpr float kStaticAtFloorConf = 0.08f;
  constexpr float kStaticPassConf = 0.09f;
  constexpr float kDynBorderConf = 0.10f;
  constexpr float kDynPassConf = 0.11f;
  constexpr float kHighVoxConf = 0.85f;
  constexpr float kNegConf = -0.10f;
  constexpr float kVehHxM = 0.96f;
  constexpr float kVehHzM = 2.18f;
  constexpr float kPedHxzM = 0.35f;
  constexpr float kPedHY = 0.90f;
  constexpr float kVehHY = 0.72f;
  constexpr float kLowSigRad = 0.12f;
  constexpr float kTrackPosZM = 16.0f;
  constexpr float kTrackPedXM = 2.0f;
  constexpr float kTrackScore = 0.92f;
  constexpr float kTrackPosSigmaM = 0.25f;
  constexpr float kPoleBaseX = 10.0f;
  constexpr float kPoleSepX = -10.0f;
  constexpr float kPoleWorldZ = 20.0f;
  constexpr float kPoleY0 = 0.90f;
  constexpr float kPoleY1 = 1.80f;
  constexpr float kPoleY2 = 2.70f;
  constexpr float kPoleY3 = 3.60f;
  constexpr float kPoleEpistemicSigma = 0.10f;
  constexpr float kExtTol = 1e-4f;
  constexpr float kTraceTol = 1e-3f;
  constexpr int kConfirmedHits = 12;
  constexpr int kMultiCamCount = 2;
  constexpr size_t kExpectedTwoSignPoles = 2u;
  constexpr size_t kExpectedOneGaussian = 1u;

  const float kNaN = std::numeric_limits<float>::quiet_NaN();

  // 1. OccupancyFlowNet::shouldEmitReadbackVoxel dynamic vs static cutoff checks
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(SemanticClass::Empty, kHighVoxConf));
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(SemanticClass::Static, kNaN));
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(SemanticClass::Static, kNegConf));
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Static, kStaticAtFloorConf));
  EXPECT_TRUE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Static, kStaticPassConf));
  EXPECT_TRUE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::SignalSign, kStaticPassConf));
  EXPECT_TRUE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::OccShadow, kStaticPassConf));
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Vehicle, kStaticPassConf));
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Vehicle, kDynBorderConf));
  EXPECT_FALSE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Pedestrian, kDynBorderConf));
  EXPECT_TRUE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Vehicle, kDynPassConf));
  EXPECT_TRUE(OccupancyFlowNet::shouldEmitReadbackVoxel(
    SemanticClass::Pedestrian, kDynPassConf));

  // 2. v15::projectVehicleExtents H3 conservative widening, NaN fail-safe, and non-vehicle zeroing
  Track3D vehTr{};
  vehTr.trackId = kOneInt;
  vehTr.semantic = SemanticClass::Vehicle;
  vehTr.state = TrackState::Tracked;
  vehTr.worldPos = {kZeroFloat, kVehHY, kTrackPosZM};
  vehTr.halfExtents = {kVehHxM, kVehHY, kVehHzM};
  vehTr.yaw = kZeroFloat;
  vehTr.score = kTrackScore;
  vehTr.posSigmaM = kTrackPosSigmaM;
  vehTr.hits = kConfirmedHits;
  vehTr.corroboratingCamCount = kMultiCamCount;
  vehTr.yawSigmaRad = kLowSigRad;

  const v15::RotObbExtents lowExt =
    v15::projectVehicleExtents(vehTr, kZeroFloat, kUnitFloat);
  EXPECT_NEAR(lowExt.longProj, kVehHzM, kExtTol);
  EXPECT_NEAR(lowExt.latProj, kVehHxM, kExtTol);

  Track3D highUncVehTr = vehTr;
  highUncVehTr.yawSigmaRad = kUnobservableYawSigmaRad;
  const v15::RotObbExtents highExt =
    v15::projectVehicleExtents(highUncVehTr, kZeroFloat, kUnitFloat);
  EXPECT_GT(highExt.latProj, lowExt.latProj);

  Track3D nanUncVehTr = vehTr;
  nanUncVehTr.yawSigmaRad = kNaN;
  const v15::RotObbExtents nanExt =
    v15::projectVehicleExtents(nanUncVehTr, kZeroFloat, kUnitFloat);
  EXPECT_NEAR(nanExt.latProj, highExt.latProj, kExtTol);

  Track3D pedTr = vehTr;
  pedTr.trackId = kTwoInt;
  pedTr.semantic = SemanticClass::Pedestrian;
  pedTr.worldPos = {kTrackPedXM, kPedHY, kTrackPosZM};
  pedTr.halfExtents = {kPedHxzM, kPedHY, kPedHxzM};
  pedTr.yawSigmaRad = kLowSigRad;
  const v15::RotObbExtents pedProj =
    v15::projectVehicleExtents(pedTr, kZeroFloat, kUnitFloat);
  EXPECT_NEAR(pedProj.longProj, kZeroFloat, kExtTol);
  EXPECT_NEAR(pedProj.latProj, kZeroFloat, kExtTol);

  // 3. GaussianWorldModel & VoxelToGaussianInit track covariance marginalization (H3)
  const SimConfig cfg = SimConfig::defaultConfig();
  const EgoState ego{};
  const v15::StaticSpatialMemory emptyStaticMem;
  const v15::PatchTokenizer emptyPatches;

  auto runGwmForTrack = [&](const Track3D& tr) {
    v15::GaussianWorldModel gwm;
    PerceptionFrameOutput out{};
    out.tracks.push_back(tr);
    gwm.updateFromPerception(cfg, ego, emptyStaticMem, emptyPatches, out, nullptr);
    return gwm.gaussians();
  };
  const auto gwmLowVeh = runGwmForTrack(vehTr);
  const auto gwmHighVeh = runGwmForTrack(highUncVehTr);
  ASSERT_EQ(gwmLowVeh.size(), kExpectedOneGaussian);
  ASSERT_EQ(gwmHighVeh.size(), kExpectedOneGaussian);
  EXPECT_GT(gwmHighVeh[kZeroIdx].scaleSem.x, gwmLowVeh[kZeroIdx].scaleSem.x);
  EXPECT_LT(gwmHighVeh[kZeroIdx].scaleSem.z, gwmLowVeh[kZeroIdx].scaleSem.z);
  const float lowGwmTrace =
    gwmLowVeh[kZeroIdx].scaleSem.x * gwmLowVeh[kZeroIdx].scaleSem.x +
    gwmLowVeh[kZeroIdx].scaleSem.z * gwmLowVeh[kZeroIdx].scaleSem.z;
  const float highGwmTrace =
    gwmHighVeh[kZeroIdx].scaleSem.x * gwmHighVeh[kZeroIdx].scaleSem.x +
    gwmHighVeh[kZeroIdx].scaleSem.z * gwmHighVeh[kZeroIdx].scaleSem.z;
  EXPECT_NEAR(highGwmTrace, lowGwmTrace, kTraceTol);

  Track3D highUncPedTr = pedTr;
  highUncPedTr.yawSigmaRad = kUnobservableYawSigmaRad;
  const auto gwmLowPed = runGwmForTrack(pedTr);
  const auto gwmHighPed = runGwmForTrack(highUncPedTr);
  ASSERT_EQ(gwmLowPed.size(), kExpectedOneGaussian);
  ASSERT_EQ(gwmHighPed.size(), kExpectedOneGaussian);
  EXPECT_NEAR(gwmHighPed[kZeroIdx].scaleSem.x, gwmLowPed[kZeroIdx].scaleSem.x, kExtTol);

  sota::GaussianFormer3DConfig gfCfg{};
  gfCfg.maxGaussians = cfg.gf3d.maxGaussians;
  gfCfg.mergeRadiusM = cfg.gf3d.mergeRadiusM;
  gfCfg.minInitConf = cfg.gf3d.minInitConf;
  sota::VoxelToGaussianInit gfInit;
  gfInit.reserve(gfCfg.maxGaussians);
  std::vector<sota::Gaussian3DPrimitive> gfLowVeh, gfHighVeh;
  gfInit.initialize(cfg, gfCfg, ego, {}, {vehTr}, nullptr, kZeroInt, kZeroInt, nullptr,
                    gfLowVeh);
  gfInit.initialize(cfg, gfCfg, ego, {}, {highUncVehTr}, nullptr, kZeroInt, kZeroInt, nullptr,
                    gfHighVeh);
  ASSERT_EQ(gfLowVeh.size(), kExpectedOneGaussian);
  ASSERT_EQ(gfHighVeh.size(), kExpectedOneGaussian);
  EXPECT_GT(gfHighVeh[kZeroIdx].scale.x, gfLowVeh[kZeroIdx].scale.x);
  EXPECT_LT(gfHighVeh[kZeroIdx].scale.z, gfLowVeh[kZeroIdx].scale.z);

  // 4. VoxelToGaussianInit vertical SignalSign pole merge vs horizontally separated pole
  const std::vector<ActiveVoxel> signVoxels{
    {kPoleWorldZ, kPoleBaseX, kPoleY0, kPoleBaseX, kPoleWorldZ,
     SemanticClass::SignalSign, kHighVoxConf, kZeroFloat, kZeroFloat, kPoleEpistemicSigma},
    {kPoleWorldZ, kPoleBaseX, kPoleY1, kPoleBaseX, kPoleWorldZ,
     SemanticClass::SignalSign, kHighVoxConf, kZeroFloat, kZeroFloat, kPoleEpistemicSigma},
    {kPoleWorldZ, kPoleBaseX, kPoleY2, kPoleBaseX, kPoleWorldZ,
     SemanticClass::SignalSign, kHighVoxConf, kZeroFloat, kZeroFloat, kPoleEpistemicSigma},
    {kPoleWorldZ, kPoleBaseX, kPoleY3, kPoleBaseX, kPoleWorldZ,
     SemanticClass::SignalSign, kHighVoxConf, kZeroFloat, kZeroFloat, kPoleEpistemicSigma},
    {kPoleWorldZ, kPoleSepX, kPoleY1, kPoleSepX, kPoleWorldZ,
     SemanticClass::SignalSign, kHighVoxConf, kZeroFloat, kZeroFloat, kPoleEpistemicSigma},
  };
  std::vector<sota::Gaussian3DPrimitive> signGaussians;
  gfInit.initialize(cfg, gfCfg, ego, signVoxels, {}, nullptr, kZeroInt, kZeroInt, nullptr,
                    signGaussians);
  ASSERT_EQ(signGaussians.size(), kExpectedTwoSignPoles);
  float tallPoleScaleY = kZeroFloat;
  float singlePoleScaleY = kZeroFloat;
  for (const auto& g : signGaussians) {
    EXPECT_EQ(g.argmaxSemantic(), SemanticClass::SignalSign);
    if (g.mean.x > kZeroFloat) {
      tallPoleScaleY = g.scale.y;
    } else {
      singlePoleScaleY = g.scale.y;
    }
  }
  EXPECT_GT(tallPoleScaleY, singlePoleScaleY);
}

TEST_F(StaticHeadingGpuTest,
       GpuClosedLoopDiverseScenariosStaticJitterHighEntropyObservationAndZeroCollisions) {
  constexpr int kSteps = 140;
  constexpr int kFreezeStepStart = 55;
  constexpr float kStaticGtSpeedMaxMs = 0.15f;
  constexpr float kMatchDistVehM = 4.0f;
  constexpr float kMatchDistPedM = 2.5f;
  constexpr double kMaxStaticStepJitterDeg = 1.0;
  constexpr double kMaxCrossAxisMaeDeg = 25.0;
  constexpr double kMaxStopVehMaeDeg = 8.0;
  constexpr double kMinHighEntropyBornVruRatio = 0.70;
  constexpr int kMinObservedStaticSamples = 20;

  struct SeriesAgg {
    int count = 0;
    int transitions = 0;
    int lockedCount = 0;
    int highEntropyCount = 0;
    double stepSumDeg = 0.0;
    double maeSumDeg = 0.0;
    double axisMaeSumDeg = 0.0;
    double entropySum = 0.0;
    std::map<int, float> prevYaw;

    void record(const Track3D& tr, float gtYaw) {
      ++count;
      if (tr.headingLocked) ++lockedCount;
      const float ent = HeadingEstimator::normalizedHeadingEntropy(tr.yawSigmaRad);
      entropySum += static_cast<double>(ent);
      if (HeadingEstimator::isHighEntropyHeading(tr.yawSigmaRad)) {
        ++highEntropyCount;
      }
      maeSumDeg += radToDeg(absYawDiffRad(tr.yaw, gtYaw));
      axisMaeSumDeg += radToDeg(axisDiffRad(tr.yaw, gtYaw));
      if (const auto it = prevYaw.find(tr.trackId); it != prevYaw.end()) {
        stepSumDeg += radToDeg(absYawDiffRad(tr.yaw, it->second));
        ++transitions;
      }
      prevYaw[tr.trackId] = tr.yaw;
    }
    double jitterDegPerFrame() const {
      return (transitions > kZeroInt)
        ? (stepSumDeg / static_cast<double>(transitions)) : kZeroFloat;
    }
    double maeDeg() const {
      return (count > kZeroInt) ? (maeSumDeg / static_cast<double>(count)) : kZeroFloat;
    }
    double axisMaeDeg() const {
      return (count > kZeroInt) ? (axisMaeSumDeg / static_cast<double>(count)) : kZeroFloat;
    }
    double meanEntropy() const {
      return (count > kZeroInt) ? (entropySum / static_cast<double>(count)) : kZeroFloat;
    }
    double highEntropyFrac() const {
      return (count > kZeroInt)
        ? (static_cast<double>(highEntropyCount) / static_cast<double>(count))
        : kZeroFloat;
    }
  };

  auto runScenario = [&](const std::string& pipeVer, bool frozenCrossAndVrus,
                         bool forceRedBrake, SeriesAgg& outVeh, SeriesAgg& outPed) {
    SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
    cfg.pipelineVersion = pipeVer;
    cfg.initialResMode = "half";

    WorldEngine world(cfg);
    if (forceRedBrake) {
      world.setForcedRedSignal(true);
      world.triggerLeadHardBrake();
    }

    CameraRigRenderer rig;
    rig.init(s_ctx, cfg, world);
    PerceptionPipeline pipe(cfg);
    pipe.init(s_ctx, rig);
    TrajectoryPlanner planner(cfg);

    PerceptionFrameOutput out{};
    PlannerCommand cmd{};
    const float dt = kUnitFloat / cfg.controlHz;
    Json::CharReaderBuilder rb;

    for (int step = kZeroInt; step < kSteps; ++step) {
      if (frozenCrossAndVrus) {
        for (size_t vi = kZeroIdx; vi < world.vehicles().size(); ++vi) {
          auto& mv = const_cast<std::decay_t<decltype(world.vehicles()[vi])>&>(
            world.vehicles()[vi]);
          if (vi == kZeroIdx) {
            mv.speed = kZeroFloat;
            mv.vx = kZeroFloat;
            mv.vz = kZeroFloat;
            mv.yaw = world.ego().yaw + kQuarterTurnRad;
          }
        }
        for (size_t pi = kZeroIdx; pi < world.pedestrians().size(); ++pi) {
          auto& mp = const_cast<std::decay_t<decltype(world.pedestrians()[pi])>&>(
            world.pedestrians()[pi]);
          mp.vx = kZeroFloat;
          mp.vz = kZeroFloat;
        }
      }

      pipe.runCamerasAndFrame(
        s_ctx, rig, world, static_cast<float>(step) * dt, dt,
        cfg.occEnableShadows, out, nullptr);
      planner.plan(world, out, cmd);
      EXPECT_FALSE(world.lastContact().occurred);

      for (const auto& tr : out.tracks) {
        if (tr.state != TrackState::Tracked) continue;
        if (tr.semantic == SemanticClass::Vehicle) {
          for (const auto& gv : world.vehicles()) {
            const float gSpd = std::hypot(gv.vx, gv.vz);
            if (gSpd < kStaticGtSpeedMaxMs &&
                std::hypot(tr.worldPos.x - gv.pos.x, tr.worldPos.z - gv.pos.z) < kMatchDistVehM) {
              if (!forceRedBrake || step >= kFreezeStepStart) {
                outVeh.record(tr, gv.yaw);
              }
              break;
            }
          }
        } else if (tr.semantic == SemanticClass::Pedestrian) {
          for (const auto& gp : world.pedestrians()) {
            const float gSpd = std::hypot(gp.vx, gp.vz);
            if (gSpd < kStaticGtSpeedMaxMs &&
                std::hypot(tr.worldPos.x - gp.x, tr.worldPos.z - gp.z) < kMatchDistPedM) {
              outPed.record(tr, gp.yaw);
              break;
            }
          }
        }
      }

      if (step == kSteps - kOneInt && !out.tracks.empty()) {
        const std::string line = TraceLogger::formatFrameJson(
          step, static_cast<float>(step) * dt, cfg, world.ego(), cmd, out,
          world.lastContact());
        Json::Value root;
        std::string errs;
        std::istringstream iss(line);
        ASSERT_TRUE(Json::parseFromStream(rb, iss, &root, &errs)) << errs;
        ASSERT_TRUE(root.isMember("tracks") && root["tracks"].isArray() &&
                    !root["tracks"].empty());
        const auto& trJson = root["tracks"][kZeroInt];
        EXPECT_TRUE(trJson.isMember("yaw"));
        EXPECT_TRUE(trJson.isMember("yaw_sigma_rad"));
        EXPECT_TRUE(trJson.isMember("heading_entropy"));
        EXPECT_TRUE(trJson.isMember("heading_locked"));
      }

      if (!frozenCrossAndVrus) world.stepAgents(dt);
      world.stepEgoAndPhysics(dt, cmd, {});
    }

    pipe.destroy();
    rig.destroy();
  };

  for (const std::string& pipeVer : {std::string("v14"), std::string("v15")}) {
    SeriesAgg nomVeh, nomPed;
    runScenario(pipeVer, false, false, nomVeh, nomPed);
    EXPECT_GE(nomPed.count, kMinObservedStaticSamples);
    EXPECT_LT(nomPed.jitterDegPerFrame(), kMaxStaticStepJitterDeg);

    SeriesAgg crossVeh, bornPed;
    runScenario(pipeVer, true, false, crossVeh, bornPed);
    EXPECT_GE(crossVeh.count, kMinObservedStaticSamples);
    EXPECT_GE(bornPed.count, kMinObservedStaticSamples);
    EXPECT_LT(crossVeh.jitterDegPerFrame(), kMaxStaticStepJitterDeg);
    EXPECT_LT(bornPed.jitterDegPerFrame(), kMaxStaticStepJitterDeg);
    EXPECT_LT(crossVeh.axisMaeDeg(), kMaxCrossAxisMaeDeg);
    EXPECT_GT(bornPed.highEntropyFrac(), kMinHighEntropyBornVruRatio);
    EXPECT_GT(bornPed.meanEntropy(), crossVeh.meanEntropy());
  }

  SeriesAgg decelVeh, decelPed;
  runScenario("v14", false, true, decelVeh, decelPed);
  EXPECT_GE(decelVeh.count, kMinObservedStaticSamples);
  EXPECT_LT(decelVeh.jitterDegPerFrame(), kMaxStaticStepJitterDeg);
  EXPECT_LT(decelVeh.maeDeg(), kMaxStopVehMaeDeg);
}

}  // namespace
}  // namespace cybercab
