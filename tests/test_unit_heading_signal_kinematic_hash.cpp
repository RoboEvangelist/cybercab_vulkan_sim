#include "perception/HeadingEstimator.hpp"
#include "perception/HeadingMath.hpp"
#include "perception/SignalPerception.hpp"
#include "perception/sota/DeformableCameraOps.hpp"
#include "perception/sota/SpatialHashIndex3D.hpp"
#include "perception/v15/KinematicNavEncoder.hpp"
#include <gtest/gtest.h>
#include <malloc.h>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace cybercab {
namespace {

constexpr float kTol = 1e-4f;
constexpr float kZero = 0.0f;
constexpr float kMidSigRad = 0.30f;
constexpr float kScaleUnit = 1.0f;
constexpr float kHalfScale = 0.5f;
constexpr float kSmallStep = 0.1f;
constexpr float kMaxAngleClamp = 0.60f;
constexpr float kVehicleHx = 0.96f;
constexpr float kVehicleHz = 2.18f;
constexpr float kSubDt = 1.0f / 36.0f;
constexpr float kPedFastVel = 0.0f;
constexpr float kVehiclePosX = 18.0f;
constexpr float kVehiclePosZ = 12.0f;
constexpr float kZeroParallaxShift = 0.15f;
constexpr float kRealMotionStepM = 0.18f;
constexpr int kRealMotionTicks = 30;
constexpr float kHalfUnitScore = 0.5f;
constexpr float kHighShapeConf = 0.88f;
constexpr float kUniformSignalProb = 0.25f;
constexpr float kStrongRedProb = 0.90f;
constexpr float kStrongGrnProb = 0.92f;
constexpr float kLowOtherProb = 0.02f;
constexpr float kHashCellM = 2.0f;
constexpr float kTinyCellM = 0.01f;
constexpr size_t kHashItemCount = 64u;
constexpr float kNegCoordM = -15.3f;
constexpr float kNeighborRadM = 2.5f;
constexpr float kYawTestRad = 0.65f;
constexpr float kQuatRotX = 1.0f;
constexpr float kQuatRotZ = 2.0f;
constexpr float kBehindCamZ = 0.10f;
constexpr float kVisibleCamZ = 10.0f;
constexpr float kDefaultCamW = 320.0f;
constexpr float kDefaultCamH = 240.0f;
constexpr float kDefaultCamFx = 300.0f;

long heapBytes() { return static_cast<long>(::mallinfo2().uordblks); }

// ---------------------------------------------------------------------------
// 1. HeadingMath.hpp & HeadingEstimator.hpp
// ---------------------------------------------------------------------------
TEST(UnitHeadingSignalKinematicHashTest, NormalizedHeadingEntropyBoundsAndNonFinite) {
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FLOAT_EQ(normalizedHeadingEntropy(kMinMovingHeadingSigmaRad), kMinNormalizedEntropy);
  EXPECT_FLOAT_EQ(normalizedHeadingEntropy(kUnobservableYawSigmaRad), kMaxNormalizedEntropy);
  EXPECT_FLOAT_EQ(normalizedHeadingEntropy(nanV), kMaxNormalizedEntropy);
  EXPECT_FLOAT_EQ(normalizedHeadingEntropy(-kSmallStep), kMaxNormalizedEntropy);

  const float midH = normalizedHeadingEntropy(kMidSigRad);
  EXPECT_GT(midH, kMinNormalizedEntropy);
  EXPECT_LT(midH, kMaxNormalizedEntropy);
}

TEST(UnitHeadingSignalKinematicHashTest, SafeHighEntropyAndAngleClamping) {
  EXPECT_FLOAT_EQ(safeHighEntropySigmaRad(kMinMovingHeadingSigmaRad), kZeroAngleRad);
  EXPECT_GT(safeHighEntropySigmaRad(kUnobservableYawSigmaRad), kZeroAngleRad);
  EXPECT_FLOAT_EQ(safeHighEntropySigmaRad(std::numeric_limits<float>::quiet_NaN()),
                  kUnobservableYawSigmaRad);

  EXPECT_FLOAT_EQ(headingUncertaintyAngleRad(kMidSigRad, kScaleUnit, kMaxAngleClamp), kMidSigRad);
  EXPECT_FLOAT_EQ(headingUncertaintyAngleRad(kUnobservableYawSigmaRad, kScaleUnit, kMaxAngleClamp),
                  kMaxAngleClamp);
  EXPECT_FLOAT_EQ(headingUncertaintyAngleRad(std::numeric_limits<float>::quiet_NaN(),
                                             kScaleUnit, kMaxAngleClamp),
                  kZeroAngleRad);
}

TEST(UnitHeadingSignalKinematicHashTest, MarginalizeHalfExtentsPreservesTraceSumSquares) {
  const auto m0 = marginalizeHalfExtentsByYawSigma(kVehicleHx, kVehicleHz, kZero, kScaleUnit, kMaxAngleClamp);
  EXPECT_NEAR(m0.hx, kVehicleHx, kTol);
  EXPECT_NEAR(m0.hz, kVehicleHz, kTol);

  const auto mUnc = marginalizeHalfExtentsByYawSigma(
    kVehicleHx, kVehicleHz, kUnobservableYawSigmaRad, kScaleUnit, kUnobservableYawSigmaRad);
  EXPECT_GT(mUnc.hx, kVehicleHx);
  EXPECT_LT(mUnc.hz, kVehicleHz);
  EXPECT_NEAR(mUnc.hx * mUnc.hx + mUnc.hz * mUnc.hz,
              kVehicleHx * kVehicleHx + kVehicleHz * kVehicleHz, kTol);
}

TEST(UnitHeadingSignalKinematicHashTest, ProjectUncertainObbExtentsWidensEnvelope) {
  const auto tight = projectUncertainObbExtents(
    kVehicleHx, kVehicleHz, kZero, kZero, kScaleUnit, kZero, kScaleUnit, kMaxAngleClamp);
  const auto wide = projectUncertainObbExtents(
    kVehicleHx, kVehicleHz, kZero, kUnobservableYawSigmaRad,
    kScaleUnit, kZero, kScaleUnit, kMaxAngleClamp);
  EXPECT_NEAR(tight.longProj, kVehicleHx, kTol);
  EXPECT_NEAR(tight.latProj, kVehicleHz, kTol);
  EXPECT_GT(wide.longProj, tight.longProj);

  const auto bad = projectUncertainObbExtents(
    std::numeric_limits<float>::quiet_NaN(), kVehicleHz, kZero, kMidSigRad,
    kScaleUnit, kZero, kScaleUnit, kMaxAngleClamp);
  EXPECT_FLOAT_EQ(bad.longProj, kZero);
}

TEST(UnitHeadingSignalKinematicHashTest, HeadingEstimatorStaticPedVsBroadsideVehVsNaN) {
  Detection3D pedDet{};
  pedDet.semantic = SemanticClass::Pedestrian;
  pedDet.worldPos = {kVehiclePosX, 0.9f, kVehiclePosZ};
  pedDet.yaw = kYawTestRad;
  HeadingEstimatorState pedSt{};
  HeadingEstimator::initFromSpawn(pedDet, pedSt);
  EXPECT_TRUE(pedSt.locked);
  EXPECT_TRUE(HeadingEstimator::isHighEntropyHeading(pedSt.yawSigmaRad));

  HeadingUpdateInput pedIn{};
  pedIn.dt = kSubDt;
  pedIn.semantic = SemanticClass::Pedestrian;
  pedIn.worldPos = pedDet.worldPos;
  pedIn.worldVel = {kPedFastVel, 0.0f, kPedFastVel};
  pedIn.measYaw = kYawTestRad;
  HeadingEstimator::onMatchedUpdate(pedIn, pedSt, HeadingMode::FusedH123);
  EXPECT_TRUE(pedSt.locked);

  // Broadside vehicle latches shape axis, ignores small centroid parallax, and unlocks on real motion.
  Detection3D vehDet{};
  vehDet.semantic = SemanticClass::Vehicle;
  vehDet.worldPos = {kVehiclePosX, 0.7f, kVehiclePosZ};
  vehDet.yaw = kZero;
  vehDet.shapeAxisConf = kHighShapeConf;
  HeadingEstimatorState vehSt{};
  HeadingEstimator::initFromSpawn(vehDet, vehSt);
  HeadingUpdateInput parallaxIn{};
  parallaxIn.dt = kSubDt;
  parallaxIn.semantic = SemanticClass::Vehicle;
  parallaxIn.worldPos = {kVehiclePosX + kZeroParallaxShift, 0.7f, kVehiclePosZ};
  parallaxIn.worldVel = {0.4f, 0.0f, 0.0f};
  parallaxIn.measYaw = kYawTestRad;
  parallaxIn.shapeAxisConf = kHighShapeConf;
  HeadingEstimator::onMatchedUpdate(parallaxIn, vehSt, HeadingMode::FusedH123);
  EXPECT_TRUE(vehSt.locked);

  HeadingUpdateInput moveIn = parallaxIn;
  for (int s = 0; s < kRealMotionTicks; ++s) {
    moveIn.worldPos.x += kRealMotionStepM;
    moveIn.worldVel = {5.5f, 0.0f, 0.0f};
    moveIn.measYaw = kPi * kHalfScale;
    HeadingEstimator::onMatchedUpdate(moveIn, vehSt, HeadingMode::FusedH123);
  }
  EXPECT_FALSE(vehSt.locked);

  // NaN input and SignalSign unmatched step stay finite and locked with unobservable sigma.
  constexpr float kTwoUnits = 2.0f;
  Detection3D sigDet{};
  sigDet.semantic = SemanticClass::SignalSign;
  sigDet.worldPos = {std::numeric_limits<float>::quiet_NaN(), kTwoUnits, kZero};
  HeadingEstimatorState sigSt{};
  HeadingEstimator::initFromSpawn(sigDet, sigSt);
  HeadingEstimator::onUnmatchedStep(kSubDt, SemanticClass::SignalSign, {kZero, kTwoUnits, kZero}, sigSt);
  EXPECT_TRUE(sigSt.locked);
  EXPECT_FLOAT_EQ(sigSt.yawSigmaRad, kUnobservableYawSigmaRad);
  EXPECT_TRUE(std::isfinite(sigSt.yaw));
}

// ---------------------------------------------------------------------------
// 2. SignalPerception.hpp
// ---------------------------------------------------------------------------
TEST(UnitHeadingSignalKinematicHashTest, SignalConfusionMatrixAndLaneAssociation) {
  signal::SignalConfusionMatrix cm;
  cm.add(signal::SignalState::Red, signal::SignalState::Red);
  cm.add(signal::SignalState::Red, signal::SignalState::Green);
  EXPECT_EQ(cm.redToGreenCount(), 1);
  EXPECT_EQ(cm.total(), 2);
  EXPECT_DOUBLE_EQ(cm.accuracy(), kHalfScale);
  EXPECT_EQ(cm.weightedCost(), signal::SignalConfusionMatrix::kCostRedGrn);

  signal::SignalObs lane0Green{signal::SignalState::Green, {kLowOtherProb, kLowOtherProb, kStrongGrnProb, kLowOtherProb},
                               kStrongGrnProb, 0, 0, signal::SignalManeuver::Straight, true};
  signal::SignalObs lane1Red{signal::SignalState::Red, {kStrongRedProb, kLowOtherProb, kLowOtherProb, kLowOtherProb},
                             kStrongRedProb, 1, 1, signal::SignalManeuver::Straight, true};
  const auto res = signal::SignalLaneAssociator::associate(
    1, signal::SignalManeuver::Straight, {lane0Green, lane1Red});
  ASSERT_TRUE(res.valid);
  EXPECT_EQ(res.chosenHeadIdx, 1);
  EXPECT_EQ(res.obs.rawState, signal::SignalState::Red);
}

TEST(UnitHeadingSignalKinematicHashTest, SignalTemporalFilterAsymmetricSafetyAndHighEntropy) {
  signal::SignalTemporalFilter fsm;
  const signal::SignalObs redObs{
    signal::SignalState::Red,
    {kStrongRedProb, kLowOtherProb, kLowOtherProb, 0.06f},
    kStrongRedProb, 0, 0, signal::SignalManeuver::Straight, true};
  const signal::SignalObs greenObs{
    signal::SignalState::Green,
    {kLowOtherProb, kLowOtherProb, kStrongGrnProb, 0.04f},
    kStrongGrnProb, 0, 0, signal::SignalManeuver::Straight, true};
  const signal::SignalObs highEntUniformObs{
    signal::SignalState::Unknown,
    {kUniformSignalProb, kUniformSignalProb, kUniformSignalProb, kUniformSignalProb},
    kUniformSignalProb, 0, 0, signal::SignalManeuver::Straight, true};

  // Single strong Red frame latches Red + Stop immediately.
  EXPECT_EQ(fsm.update(redObs), signal::SignalState::Red);
  EXPECT_EQ(fsm.decision(), signal::SignalDecision::Stop);

  // Transition Red -> Green must require kRedToGreenConfirmFrames consecutive frames.
  EXPECT_NE(fsm.update(greenObs), signal::SignalState::Green);
  EXPECT_NE(fsm.update(greenObs), signal::SignalState::Green);
  EXPECT_EQ(fsm.update(greenObs), signal::SignalState::Green);
  EXPECT_EQ(fsm.decision(), signal::SignalDecision::Proceed);

  // High-entropy uniform signal input resets/guards into non-Proceed after Reset -> Stop.
  fsm.reset();
  EXPECT_EQ(fsm.state(), signal::SignalState::Unknown);
  EXPECT_NE(fsm.update(highEntUniformObs), signal::SignalState::Green);
  EXPECT_NE(fsm.decision(), signal::SignalDecision::Proceed);
}

// ---------------------------------------------------------------------------
// 3. KinematicNavEncoder.hpp
// ---------------------------------------------------------------------------
TEST(UnitHeadingSignalKinematicHashTest, KinematicNavImuRingWraparoundAndNavigationTokens) {
  constexpr float kSpeedVal = 9.0f;
  constexpr float kZeroDt = 0.0f;
  constexpr int kTotalPush = v15::KinematicNavEncoder::kImuCapacity + 6;
  v15::KinematicNavEncoder enc;
  enc.reset();
  EXPECT_EQ(enc.sampleCount(), 0);

  for (int i = 0; i < kTotalPush; ++i) {
    enc.pushImuSample({kSpeedVal, kScaleUnit, kZero, kZero, kZero, kZero, kSubDt});
  }
  EXPECT_EQ(enc.sampleCount(), v15::KinematicNavEncoder::kImuCapacity);
  EXPECT_FLOAT_EQ(enc.latestSample().speed, kSpeedVal);
  EXPECT_NEAR(enc.meanImu().speed, kSpeedVal, kTol);

  EgoState prev{}, curr{};
  prev.speed = kSpeedVal;
  curr.speed = kSpeedVal + kScaleUnit;
  curr.accel = kScaleUnit;
  curr.yaw = kSmallStep;
  enc.pushControlStep(prev, curr, kZeroDt);
  EXPECT_TRUE(std::isfinite(enc.latestSample().accel));
  enc.pushControlStep(prev, curr, kSubDt);
  EXPECT_GT(enc.latestSample().accel, kZero);

  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  const WorldEngine world(cfg);
  enc.encodeNavigation(world, -kScaleUnit);
  EXPECT_NEAR(enc.navTokens()[0].laneCenterOffsetM,
              -v15::KinematicNavEncoder::kLaneCenterAbsM, kTol);
  EXPECT_GT(enc.navTokens()[0].dividerClearanceM, kZero);
}

// ---------------------------------------------------------------------------
// 4. SpatialHashIndex3D.hpp
// ---------------------------------------------------------------------------
TEST(UnitHeadingSignalKinematicHashTest, SpatialHashQueriesNegativeCoordsAndZeroAllocs) {
  sota::SpatialHashIndex3D hash(kTinyCellM);
  hash.reserve(kHashItemCount);
  hash.reset(kHashItemCount, kHashCellM);

  const long mem0 = heapBytes();
  hash.reset(kHashItemCount, kHashCellM);
  for (size_t i = 0u; i < kHashItemCount; ++i) {
    hash.insert(static_cast<int>(i), kNegCoordM + static_cast<float>(i % 4u) * kHalfScale, kNegCoordM);
  }
  hash.insert(-1, kNegCoordM, kNegCoordM);
  hash.insert(static_cast<int>(kHashItemCount + 5u), kNegCoordM, kNegCoordM);

  int visitedAll = 0;
  hash.forEachNeighbor(kNegCoordM, kNegCoordM, kNeighborRadM, [&](int idx) {
    EXPECT_GE(idx, 0);
    EXPECT_LT(static_cast<size_t>(idx), kHashItemCount);
    ++visitedAll;
    return true;
  });
  EXPECT_EQ(visitedAll, static_cast<int>(kHashItemCount));

  int visitedEarly = 0;
  hash.forEachNeighbor(kNegCoordM, kNegCoordM, kNeighborRadM, [&](int) {
    ++visitedEarly;
    return false;
  });
  EXPECT_EQ(visitedEarly, 1);
  const long mem1 = heapBytes();
  EXPECT_EQ(mem1 - mem0, 0L);
}

// ---------------------------------------------------------------------------
// 5. Gaussian3DTypes.hpp & DeformableCameraOps.hpp
// ---------------------------------------------------------------------------
TEST(UnitHeadingSignalKinematicHashTest, Quat3DGaussianEvalAndDeformableCamOps) {
  const sota::Quat3D q = sota::Quat3D::fromYaw(kYawTestRad);
  EXPECT_NEAR(q.toYaw(), kYawTestRad, kTol);
  const Vec3 v{kQuatRotX, 0.0f, kQuatRotZ};
  const Vec3 round = q.invRotateVector(q.rotateVector(v));
  EXPECT_NEAR(round.x, v.x, kTol);
  EXPECT_NEAR(round.z, v.z, kTol);

  sota::Gaussian3DPrimitive g{};
  g.mean = {0.0f, 1.0f, kVisibleCamZ};
  g.scale = {1.0f, 0.8f, 2.0f};
  g.rot = q;
  g.opacity = kHighShapeConf;
  g.semLogits[static_cast<size_t>(SemanticClass::Vehicle)] = 5.0f;
  EXPECT_EQ(g.argmaxSemantic(), SemanticClass::Vehicle);
  EXPECT_GT(sota::evalAnisotropicGaussian3D(g, g.mean), kHalfUnitScore);
  EXPECT_FLOAT_EQ(sota::evalAnisotropicGaussian3D(g, {100.0f, 1.0f, kVisibleCamZ}), kZero);

  std::array<Vec3, sota::kMaxDeformableSamples> pts{};
  uint32_t ptCount = 0u;
  sota::buildDeformableSamples(g, 99u, pts, ptCount);
  EXPECT_EQ(ptCount, sota::kMaxDeformableSamples);

  sota::DeformableCamView view{};
  view.camIdx = 0;
  view.camFromWorld = Mat4::identity();
  view.intr = {kDefaultCamFx, kDefaultCamFx, kDefaultCamW * kHalfScale, kDefaultCamH * kHalfScale,
               static_cast<int>(kDefaultCamW), static_cast<int>(kDefaultCamH)};
  view.width = kDefaultCamW;
  view.height = kDefaultCamH;
  view.tokenWeight = kScaleUnit;

  Vec2 uv{};
  EXPECT_FALSE(sota::projectCamPoint(view, {0.0f, 0.0f, kBehindCamZ}, uv));
  EXPECT_TRUE(sota::projectCamPoint(view, g.mean, uv));

  Detection2D det{};
  det.camIndex = 0;
  det.cxNorm = uv.x + kSmallStep;
  det.cyNorm = uv.y;
  det.wNorm = 0.25f;
  det.hNorm = 0.25f;
  det.score = kHighShapeConf;
  det.semantic = SemanticClass::Vehicle;
  det.camPatchWeight = kScaleUnit;
  std::array<int32_t, sota::kMaxCamBuckets> camHead{};
  camHead.fill(-1);
  camHead[0] = 0;
  const std::vector<int32_t> detNext{-1};
  Vec3 pull{};
  std::array<float, sota::kNumGaussianSemClasses> semBoost{};
  uint32_t matched = 0u;
  float camConf = 0.0f;
  sota::attendToCameraViews(g, pts, ptCount, {view}, {det}, camHead, detNext,
                            pull, semBoost, matched, camConf);
  EXPECT_EQ(matched, 1u);
  EXPECT_GT(camConf, kZero);
  EXPECT_GT(semBoost[static_cast<size_t>(SemanticClass::Vehicle)], kZero);
  EXPECT_GT(pull.x, kZero);
}

// ---------------------------------------------------------------------------
// 6. Focused Heading Modes, Signal Fallback & Gaussian Softmax Tests
// ---------------------------------------------------------------------------
TEST(UnitHeadingSignalKinematicHashTest, ComputeMotionObservabilityDistinguishesRadialVsTangential) {
  constexpr float kRangeDistM = 20.0f;
  constexpr float kRadialSpeedMs = 4.0f;
  const Vec3 anchor{kRangeDistM, 0.7f, kZero};
  const auto radialOnly = HeadingEstimator::computeMotionObservability(
    {kRangeDistM + kZeroParallaxShift, 0.7f, kZero},
    {kRadialSpeedMs, 0.0f, 0.0f}, {kZero, 0.7f, kZero}, anchor);
  EXPECT_LT(radialOnly.tangentialFrac, kHalfScale);
  EXPECT_GT(radialOnly.radialDispM, radialOnly.tangentialDispM);

  const auto tangentialOnly = HeadingEstimator::computeMotionObservability(
    {kRangeDistM, 0.7f, kRealMotionStepM * 20.0f},
    {0.0f, 0.0f, kRadialSpeedMs}, {kZero, 0.7f, kZero}, anchor);
  EXPECT_GT(tangentialOnly.tangentialFrac, kHalfScale);
  EXPECT_GT(tangentialOnly.effectiveDispM, radialOnly.effectiveDispM);
}

TEST(UnitHeadingSignalKinematicHashTest, HeadingModesIsolationH1ShapeH2LatchH3Uncert) {
  constexpr float kObsYawRad = 0.75f;
  Detection3D det{};
  det.semantic = SemanticClass::Vehicle;
  det.worldPos = {kVehiclePosX, 0.7f, kVehiclePosZ};
  det.shapeAxisConf = kHighShapeConf;

  HeadingEstimatorState h1St{};
  HeadingEstimator::initFromSpawn(det, h1St);
  HeadingEstimator::fuseShapeObservation(kObsYawRad, kHighShapeConf, h1St);
  EXPECT_TRUE(h1St.shapeAxisLatched);

  HeadingEstimatorState h2St{};
  HeadingEstimator::initFromSpawn(det, h2St);
  HeadingEstimator::onUnmatchedStep(kSubDt, SemanticClass::Vehicle, det.worldPos, h2St,
                                    HeadingMode::VelocityLatchOnlyH2);
  EXPECT_TRUE(h2St.locked);

  HeadingEstimatorState h3St{};
  HeadingEstimator::initFromSpawn(det, h3St);
  HeadingEstimator::onUnmatchedStep(kSubDt, SemanticClass::Pedestrian, det.worldPos, h3St,
                                    HeadingMode::UncertOnlyH3);
  EXPECT_GT(h3St.yawSigmaRad, kMinMovingHeadingSigmaRad);
}

TEST(UnitHeadingSignalKinematicHashTest, SignalLaneAssociatorFallbackWhenRequestedLaneInvisible) {
  constexpr int kLaneZeroIdx = 0;
  constexpr int kLaneOneIdx = 1;
  const signal::SignalObs onlyLane0{
    signal::SignalState::Yellow, {kLowOtherProb, kStrongRedProb, kLowOtherProb, kLowOtherProb},
    kStrongRedProb, kLaneZeroIdx, kLaneZeroIdx, signal::SignalManeuver::LeftTurn, true};
  const signal::SignalObs hiddenLane1{
    signal::SignalState::Green, {kLowOtherProb, kLowOtherProb, kStrongGrnProb, kLowOtherProb},
    kStrongGrnProb, kLaneOneIdx, kLaneOneIdx, signal::SignalManeuver::LeftTurn, false};
  const auto res = signal::SignalLaneAssociator::associate(
    kLaneOneIdx, signal::SignalManeuver::LeftTurn, {onlyLane0, hiddenLane1});
  ASSERT_TRUE(res.valid);
  EXPECT_EQ(res.chosenHeadIdx, kLaneZeroIdx);
}

TEST(UnitHeadingSignalKinematicHashTest, SignalTemporalFilterTwoFrameInitGreenConfirm) {
  signal::SignalTemporalFilter fsm;
  const signal::SignalObs greenObs{
    signal::SignalState::Green,
    {kLowOtherProb, kLowOtherProb, kStrongGrnProb, kLowOtherProb},
    kStrongGrnProb, 0, 0, signal::SignalManeuver::Straight, true};
  EXPECT_NE(fsm.update(greenObs), signal::SignalState::Green);
  EXPECT_EQ(fsm.update(greenObs), signal::SignalState::Green);
  EXPECT_EQ(fsm.decision(), signal::SignalDecision::Proceed);
}

TEST(UnitHeadingSignalKinematicHashTest, Gaussian3DSoftmaxProbsSumToOne) {
  sota::Gaussian3DPrimitive g{};
  std::array<float, sota::kNumGaussianSemClasses> probs{};
  g.semLogits[static_cast<size_t>(SemanticClass::Pedestrian)] = 3.0f;
  g.softmaxProbs(probs);
  float sum = 0.0f;
  for (const float p : probs) sum += p;
  EXPECT_NEAR(sum, kScaleUnit, kTol);
  EXPECT_NEAR(g.semanticConfidence(), probs[static_cast<size_t>(SemanticClass::Pedestrian)], kTol);
}

TEST(UnitHeadingSignalKinematicHashTest, DeformableCamSkipsLowTokenWeightView) {
  sota::Gaussian3DPrimitive g{};
  g.mean = {0.0f, 1.0f, kVisibleCamZ};
  std::array<Vec3, sota::kMaxDeformableSamples> pts{};
  uint32_t ptCount = 0u;
  sota::buildDeformableSamples(g, 1u, pts, ptCount);

  sota::DeformableCamView lowWtView{};
  lowWtView.camIdx = 0;
  lowWtView.camFromWorld = Mat4::identity();
  lowWtView.intr = {kDefaultCamFx, kDefaultCamFx, kDefaultCamW * kHalfScale, kDefaultCamH * kHalfScale,
                    static_cast<int>(kDefaultCamW), static_cast<int>(kDefaultCamH)};
  lowWtView.width = kDefaultCamW;
  lowWtView.height = kDefaultCamH;
  lowWtView.tokenWeight = kZero;

  Detection2D det{};
  det.camIndex = 0;
  det.cxNorm = kHalfScale;
  det.cyNorm = kHalfScale;
  det.wNorm = 0.5f;
  det.hNorm = 0.5f;
  det.score = kHighShapeConf;
  det.camPatchWeight = kScaleUnit;
  std::array<int32_t, sota::kMaxCamBuckets> camHead{};
  camHead.fill(-1);
  camHead[0] = 0;
  const std::vector<int32_t> detNext{-1};
  Vec3 pull{};
  std::array<float, sota::kNumGaussianSemClasses> semBoost{};
  uint32_t matched = 0u;
  float camConf = 0.0f;
  sota::attendToCameraViews(g, pts, ptCount, {lowWtView}, {det}, camHead, detNext,
                            pull, semBoost, matched, camConf);
  EXPECT_EQ(matched, 0u);
  EXPECT_FLOAT_EQ(camConf, kZero);
}

TEST(UnitHeadingSignalKinematicHashTest, SignalConfusionMatrixGreenAndYellowCellsWork) {
  signal::SignalConfusionMatrix cm;
  cm.add(signal::SignalState::Green, signal::SignalState::Green);
  cm.add(signal::SignalState::Yellow, signal::SignalState::Red);
  EXPECT_EQ(cm.redToGreenCount(), 0);
  EXPECT_EQ(cm.total(), 2);
  EXPECT_DOUBLE_EQ(cm.weightedCost(), signal::SignalConfusionMatrix::kCostYelRed);
}

TEST(UnitHeadingSignalKinematicHashTest, SignalTemporalFilterUnknownDecisionIsStop) {
  signal::SignalTemporalFilter fsm;
  EXPECT_EQ(fsm.state(), signal::SignalState::Unknown);
  EXPECT_EQ(fsm.decision(), signal::SignalDecision::Stop);
}

TEST(UnitHeadingSignalKinematicHashTest, SignalTemporalFilterYellowAfterGreenYieldsDecision) {
  signal::SignalTemporalFilter fsm;
  const signal::SignalObs yelObs{
    signal::SignalState::Yellow,
    {kLowOtherProb, kStrongRedProb, kLowOtherProb, kLowOtherProb},
    kStrongRedProb, 0, 0, signal::SignalManeuver::Straight, true};
  EXPECT_EQ(fsm.update(yelObs), signal::SignalState::Yellow);
  EXPECT_EQ(fsm.decision(), signal::SignalDecision::Yield);
}

TEST(UnitHeadingSignalKinematicHashTest, KinematicNavEncoderLeftLaneProducesPositiveOffset) {
  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  const WorldEngine world(cfg);
  v15::KinematicNavEncoder enc;
  enc.encodeNavigation(world, kScaleUnit);
  EXPECT_NEAR(enc.navTokens()[0].laneCenterOffsetM,
              v15::KinematicNavEncoder::kLaneCenterAbsM, kTol);
}

TEST(UnitHeadingSignalKinematicHashTest, KinematicNavEncoderNegativeDtDoesNotNaN) {
  constexpr float kNegDt = -0.02f;
  v15::KinematicNavEncoder enc;
  enc.pushControlStep(EgoState{}, EgoState{}, kNegDt);
  EXPECT_GE(enc.sampleCount(), 0);
  EXPECT_TRUE(std::isfinite(enc.meanImu().accel));
}

TEST(UnitHeadingSignalKinematicHashTest, SpatialHashResetClearsPreviousInsertedItems) {
  sota::SpatialHashIndex3D hash(kHashCellM);
  hash.reserve(kHashItemCount);
  hash.reset(kHashItemCount, kHashCellM);
  hash.insert(0, kZero, kZero);
  hash.reset(kHashItemCount, kHashCellM);
  int cnt = 0;
  hash.forEachNeighbor(kZero, kZero, kNeighborRadM, [&](int) {
    ++cnt;
    return true;
  });
  EXPECT_EQ(cnt, 0);
}

TEST(UnitHeadingSignalKinematicHashTest, Quat3DZeroNormFallsBackCleanlyToIdentity) {
  const sota::Quat3D zeroQ{0.0f, 0.0f, 0.0f, 0.0f};
  const sota::Quat3D n = zeroQ.normalized();
  EXPECT_FLOAT_EQ(n.w, 1.0f);
  EXPECT_FLOAT_EQ(n.x, 0.0f);
}

TEST(UnitHeadingSignalKinematicHashTest, Gaussian3DZeroHorizonIgnoresDynamicVelocityShift) {
  sota::Gaussian3DPrimitive g{};
  g.mean = {kZero, 1.0f, kVisibleCamZ};
  g.scale = {1.0f, 1.0f, 1.0f};
  g.opacity = kHighShapeConf;
  g.isDynamic = true;
  g.velWorld = {10.0f, 0.0f, 0.0f};
  const float p0 = sota::evalAnisotropicGaussian3D(g, g.mean, kZero);
  const float p1 = sota::evalAnisotropicGaussian3D(g, g.mean, kScaleUnit);
  EXPECT_GT(p0, p1);
}

TEST(UnitHeadingSignalKinematicHashTest, ProjectCamPointRejectsOutsideMarginUvCoordinates) {
  sota::DeformableCamView view{};
  view.intr = {kDefaultCamFx, kDefaultCamFx, kDefaultCamW * kHalfScale, kDefaultCamH * kHalfScale,
               static_cast<int>(kDefaultCamW), static_cast<int>(kDefaultCamH)};
  view.width = kDefaultCamW;
  view.height = kDefaultCamH;
  Vec2 uv{};
  EXPECT_FALSE(sota::projectCamPoint(view, {kVisibleCamZ * 2.0f, 0.0f, kVisibleCamZ}, uv));
}

TEST(UnitHeadingSignalKinematicHashTest, FuseShapeObservationLeavesSingleObsUnlatchedAndSecondLatches) {
  HeadingEstimatorState st{};
  HeadingEstimator::fuseShapeObservation(kYawTestRad, kScaleUnit, st);
  EXPECT_FALSE(st.shapeAxisLatched);
  HeadingEstimator::fuseShapeObservation(kYawTestRad, kScaleUnit, st);
  EXPECT_TRUE(st.shapeAxisLatched);
}

}  // namespace
}  // namespace cybercab
