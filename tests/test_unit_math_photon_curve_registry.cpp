#include "core/BackendRegistry.hpp"
#include "core/Math.hpp"
#include "config/SimConfig.hpp"
#include "perception/pipeline/PipelineTelemetry.hpp"
#include "perception/v15/FrequencySplit.hpp"
#include "perception/v15/LinearBoxDownsampler.hpp"
#include "sensors/PhotonModel.hpp"
#include "world/RoadCurve.hpp"
#include "world/WorldTypes.hpp"
#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace cybercab {
namespace {

constexpr float kTol = 1e-5f;
constexpr float kLooseTol = 1e-3f;
constexpr float kFullCircleDeg = 360.0f;
constexpr float kHalfCircleDeg = 180.0f;
constexpr float kQuarterCircleDeg = 90.0f;
constexpr float kMinLo = 1.0f;
constexpr float kMaxHi = 5.0f;
constexpr float kNegLo = -2.0f;
constexpr float kPosHi = 2.0f;
constexpr float kVecValX = 3.0f;
constexpr float kVecValY = 4.0f;
constexpr float kVecValZ = 5.0f;
constexpr float kTinyNonZero = 1e-9f;
constexpr float kRotTestRad = 0.37f;
constexpr float kTransTestX = 12.5f;
constexpr float kTransTestY = -1.75f;
constexpr float kTransTestZ = 8.25f;
constexpr float kDistortTestX = 0.25f;
constexpr float kDistortTestY = -0.18f;
constexpr std::array<float, 4> kBarrelDistort{-0.22f, 0.04f, 0.002f, -0.001f};
constexpr float kPerspFx = 400.0f;
constexpr float kPerspW = 640.0f;
constexpr float kPerspH = 480.0f;
constexpr float kPerspNear = 0.5f;
constexpr float kPerspFar = 100.0f;
constexpr float kMidGain = 0.5f;
constexpr float kExtrapGain = 2.0f;
constexpr float kZeroVal = 0.0f;
constexpr float kOneVal = 1.0f;
constexpr float kTwoVal = 2.0f;
constexpr float kNegSampleVal = -0.5f;

// ---------------------------------------------------------------------------
// 1. Math.hpp Tests
// ---------------------------------------------------------------------------
TEST(UnitMathPhotonCurveRegistry, DegRadConversionsAreExactInverses) {
  EXPECT_NEAR(degToRad(kHalfCircleDeg), kPi, kTol);
  EXPECT_NEAR(radToDeg(kPi), kHalfCircleDeg, kTol);
  EXPECT_NEAR(radToDeg(degToRad(kQuarterCircleDeg)), kQuarterCircleDeg, kTol);
  EXPECT_NEAR(degToRad(-kFullCircleDeg), -kTwoVal * kPi, kTol);
}

TEST(UnitMathPhotonCurveRegistry, ClampfBoundsAndNonFiniteSafety) {
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  const float infV = std::numeric_limits<float>::infinity();
  EXPECT_FLOAT_EQ(clampf(kVecValX, kMinLo, kMaxHi), kVecValX);
  EXPECT_FLOAT_EQ(clampf(kZeroVal, kMinLo, kMaxHi), kMinLo);
  EXPECT_FLOAT_EQ(clampf(kVecValX * kTwoVal, kMinLo, kMaxHi), kMaxHi);
  EXPECT_FLOAT_EQ(clampf(nanV, kMinLo, kMaxHi), kMinLo);
  EXPECT_FLOAT_EQ(clampf(nanV, kNegLo, kPosHi), kZeroVal);
  EXPECT_FLOAT_EQ(clampf(infV, kNegLo, kPosHi), kZeroVal);
}

TEST(UnitMathPhotonCurveRegistry, LerpfAndWrapAngleCoverPeriodsAndNaN) {
  EXPECT_FLOAT_EQ(lerpf(kMinLo, kMaxHi, kZeroVal), kMinLo);
  EXPECT_FLOAT_EQ(lerpf(kMinLo, kMaxHi, kOneVal), kMaxHi);
  EXPECT_FLOAT_EQ(lerpf(kMinLo, kMaxHi, kMidGain), kVecValX);
  EXPECT_FLOAT_EQ(lerpf(kMinLo, kMaxHi, kExtrapGain), kMaxHi + (kMaxHi - kMinLo));

  EXPECT_NEAR(wrapAngle(kPi + kTwoVal * kPi), kPi, kTol);
  EXPECT_NEAR(wrapAngle(-kPi), kPi, kTol);
  EXPECT_NEAR(wrapAngle(kPi + kMidGain), -kPi + kMidGain, kTol);
  EXPECT_FLOAT_EQ(wrapAngle(std::numeric_limits<float>::quiet_NaN()), kZeroVal);
  EXPECT_FLOAT_EQ(wrapAngle(std::numeric_limits<float>::infinity()), kZeroVal);
}

TEST(UnitMathPhotonCurveRegistry, Vec2AndVec3AlgebraCrossAndZeroNormGuard) {
  const Vec2 v2a{kVecValX, kVecValY};
  const Vec2 v2b{kOneVal, kTwoVal};
  EXPECT_NEAR(v2a.norm(), kVecValZ, kTol);
  EXPECT_NEAR(v2a.dot(v2b), kVecValX + kVecValY * kTwoVal, kTol);
  EXPECT_FLOAT_EQ((v2a + v2b).x, kVecValY);
  EXPECT_FLOAT_EQ((v2a - v2b).y, kTwoVal);
  EXPECT_FLOAT_EQ((v2b * kVecValX).y, kVecValX * kTwoVal);

  const Vec3 ex{1.0f, 0.0f, 0.0f};
  const Vec3 ey{0.0f, 1.0f, 0.0f};
  const Vec3 ez = ex.cross(ey);
  EXPECT_NEAR(ez.z, 1.0f, kTol);
  EXPECT_NEAR(ez.dot(ex), 0.0f, kTol);
  const Vec3 zeroV{kTinyNonZero, 0.0f, 0.0f};
  EXPECT_FLOAT_EQ(zeroV.normalized().normSq(), 0.0f);
  Vec3 accum{1.0f, 2.0f, 3.0f};
  accum += ey;
  accum -= ex;
  EXPECT_FLOAT_EQ(accum.x, 0.0f);
  EXPECT_FLOAT_EQ(accum.y, 3.0f);
}

TEST(UnitMathPhotonCurveRegistry, Mat4RigidTransformInverseAndPerspective) {
  const Mat4 xf =
    Mat4::translation({kTransTestX, kTransTestY, kTransTestZ}) *
    Mat4::rotY(kRotTestRad) * Mat4::rotX(-kRotTestRad * kMidGain);
  const Mat4 inv = xf.inverseRigid();
  const Vec3 pt{kVecValX, -kTwoVal, kVecValZ};
  const Vec3 back = inv.transformPoint(xf.transformPoint(pt));
  EXPECT_NEAR(back.x, pt.x, kTol);
  EXPECT_NEAR(back.y, pt.y, kTol);
  EXPECT_NEAR(back.z, pt.z, kTol);

  const Mat4 rz = Mat4::rotZ(kRotTestRad);
  const Mat4 rt = rz * rz.transposed();
  EXPECT_NEAR(rt.at(0, 0), 1.0f, kTol);
  EXPECT_NEAR(rt.at(0, 1), 0.0f, kTol);
  EXPECT_NEAR(rt.at(1, 1), 1.0f, kTol);

  const Mat4 persp = Mat4::vulkanPerspectiveCV(
    kPerspFx, kPerspFx, kPerspW * kMidGain, kPerspH * kMidGain,
    kPerspW, kPerspH, kPerspNear, kPerspFar);
  const Vec4 nearClip = persp * Vec4{0.0f, 0.0f, kPerspNear, 1.0f};
  const Vec4 farClip = persp * Vec4{0.0f, 0.0f, kPerspFar, 1.0f};
  EXPECT_NEAR(nearClip.z / nearClip.w, 0.0f, kTol);
  EXPECT_NEAR(farClip.z / farClip.w, 1.0f, kTol);
}

TEST(UnitMathPhotonCurveRegistry, Mat4LookAtAndCoordinateFramesRoundTrip) {
  const Vec3 eye{0.0f, 5.0f, -10.0f};
  const Vec3 tgt{0.0f, 5.0f, 10.0f};
  const Mat4 lookNom = Mat4::lookAtVulkan(eye, tgt);
  const Vec3 fwdInCam = lookNom.transformPoint(tgt);
  EXPECT_NEAR(fwdInCam.x, 0.0f, kTol);
  EXPECT_NEAR(fwdInCam.y, 0.0f, kTol);
  EXPECT_GT(fwdInCam.z, 19.0f);

  const Vec3 topEye{0.0f, 20.0f, 0.0f};
  const Vec3 origin{0.0f, 0.0f, 0.0f};
  const Mat4 lookVert = Mat4::lookAtVulkan(topEye, origin);
  EXPECT_TRUE(std::isfinite(lookVert.at(0, 0)));
  EXPECT_GT(lookVert.transformPoint(origin).z, 19.0f);

  const Vec3 iso{kVecValX, kVecValY, kVecValZ};
  const Vec3 round = vehicleLocalToIsoEgo(isoEgoToVehicleLocal(iso));
  EXPECT_FLOAT_EQ(round.x, iso.x);
  EXPECT_FLOAT_EQ(round.y, iso.y);
  EXPECT_FLOAT_EQ(round.z, iso.z);
}

TEST(UnitMathPhotonCurveRegistry, BrownConradyDistortionInvertsCleanly) {
  constexpr int kUndistortIters = 7;
  const Vec2 xd = distortNormalized(kDistortTestX, kDistortTestY, kBarrelDistort);
  const Vec2 xu = undistortNormalized(xd.x, xd.y, kBarrelDistort, kUndistortIters);
  EXPECT_NEAR(xu.x, kDistortTestX, kTol);
  EXPECT_NEAR(xu.y, kDistortTestY, kTol);
}

// ---------------------------------------------------------------------------
// 2. PhotonModel.hpp Tests
// ---------------------------------------------------------------------------
TEST(UnitMathPhotonCurveRegistry, PhotonLinearAdcSaturationAndInversion) {
  EXPECT_EQ(photon::linearCode(kNegSampleVal), 0u);
  EXPECT_EQ(photon::linearCode(photon::kFullWellRadiance * kExtrapGain),
            static_cast<uint32_t>(photon::kAdcMaxCode));
  const float midRad = photon::kFullWellRadiance * kMidGain;
  const uint32_t code = photon::linearCode(midRad);
  EXPECT_NEAR(photon::linearCodeToRadiance(code), midRad, kLooseTol * photon::kFullWellRadiance);
}

TEST(UnitMathPhotonCurveRegistry, PhotonGamma8RoundTrip) {
  constexpr float kFullScale = 1.0f;
  constexpr float kSampleRad = 0.36f;
  constexpr float kGammaTol = 0.015f;
  const uint32_t c = photon::gamma8Code(kSampleRad, kFullScale);
  EXPECT_EQ(photon::gamma8Code(kZeroVal, kFullScale), 0u);
  EXPECT_EQ(photon::gamma8Code(kExtrapGain, kFullScale), 255u);
  EXPECT_NEAR(photon::gamma8CodeToRadiance(c, kFullScale), kSampleRad, kGammaTol);
}

TEST(UnitMathPhotonCurveRegistry, PhotonNoiseParamsAndRccbEffectiveVariance) {
  constexpr float kFullWellE = 65532.0f;
  constexpr float kReadNoiseE = 4.0f;
  constexpr float kMeanDn = 1000.0f;
  constexpr float kGammaClampDn = 255u;
  constexpr float kMinMeanNegDn = -50.0f;
  constexpr float kExpectedGainA = 0.25f;
  const auto np = photon::noiseParamsFromPhysical(kFullWellE, kReadNoiseE);
  EXPECT_NEAR(np.a, kExpectedGainA, kLooseTol);
  EXPECT_FLOAT_EQ(photon::noiseVarianceDn(kMinMeanNegDn, np), np.b);
  EXPECT_NEAR(photon::noiseVarianceDn(kMeanDn, np), np.a * kMeanDn + np.b, kTol);

  const float clearLuma = photon::rccbClearRadiance(kOneVal, kOneVal, kOneVal);
  EXPECT_NEAR(clearLuma, photon::kRccbClearGain, kLooseTol);
  const float effVar = photon::rccbEffectiveNoiseVarianceDn(kMeanDn, np);
  EXPECT_LT(effVar, photon::noiseVarianceDn(kMeanDn, np));
  (void)kGammaClampDn;
}

// ---------------------------------------------------------------------------
// 3. RoadCurve.hpp Tests
// ---------------------------------------------------------------------------
TEST(UnitMathPhotonCurveRegistry, ClosedCatmullRomHandlesEmptyAndNonFinite) {
  const ClosedCatmullRomCurve3 empty;
  EXPECT_FLOAT_EQ(empty.evaluateRaw(kMidGain).x, 0.0f);
  EXPECT_FLOAT_EQ(empty.getPointAt(kMidGain).z, 0.0f);

  const ClosedCatmullRomCurve3 loop = buildCybercabLoopPath(0.0f);
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  const Vec3 p0 = loop.getPointAt(0.0f);
  const Vec3 pNan = loop.getPointAt(nanV);
  EXPECT_NEAR(p0.x, pNan.x, kTol);
  EXPECT_NEAR(p0.z, pNan.z, kTol);
}

TEST(UnitMathPhotonCurveRegistry, ClosedCatmullRomWrapsContinuouslyAndHasUnitTangent) {
  constexpr float kQuarterU = 0.25f;
  constexpr float kWrapShiftU = 3.0f;
  const ClosedCatmullRomCurve3 loop = buildCybercabLoopPath(0.0f);
  const Vec3 a = loop.getPointAt(kQuarterU);
  const Vec3 b = loop.getPointAt(kQuarterU + kWrapShiftU);
  const Vec3 c = loop.getPointAt(kQuarterU - kWrapShiftU);
  EXPECT_NEAR((a - b).norm(), 0.0f, kLooseTol);
  EXPECT_NEAR((a - c).norm(), 0.0f, kLooseTol);
  EXPECT_NEAR(loop.getTangentAt(kQuarterU).norm(), 1.0f, kTol);
  EXPECT_GT(loop.getLength(), kPerspFar * kTwoVal);
}

TEST(UnitMathPhotonCurveRegistry, LoopPathInnerAndOuterLanesMaintainSeparation) {
  constexpr float kLaneHalfSepM = 1.9f;
  const auto inner = buildCybercabLoopPath(kLaneHalfSepM);
  const auto outer = buildCybercabLoopPath(-kLaneHalfSepM);
  const float sep = (inner.getPointAt(kZeroVal) - outer.getPointAt(kZeroVal)).norm();
  EXPECT_NEAR(sep, kLaneHalfSepM * kTwoVal, kLooseTol);
  EXPECT_LT(inner.getLength(), outer.getLength());
}

// ---------------------------------------------------------------------------
// 4. BackendRegistry.hpp Tests
// ---------------------------------------------------------------------------
TEST(UnitMathPhotonCurveRegistry, CustomModeSetSupportsRegisterContainsUnregister) {
  CustomModeSet modes;
  EXPECT_FALSE(modes.contains(""));
  modes.registerMode("");
  EXPECT_FALSE(modes.contains(""));
  modes.registerMode("plugin_v2");
  EXPECT_TRUE(modes.contains("plugin_v2"));
  modes.unregisterMode("plugin_v2");
  EXPECT_FALSE(modes.contains("plugin_v2"));
}

TEST(UnitMathPhotonCurveRegistry, BackendRegistryGuardsAndConcurrentSafety) {
  using Fn = int (*)();
  BackendRegistry<Fn> reg;
  reg.registerCreator("", []() { return 1; });
  reg.registerCreator("null_fn", nullptr);
  EXPECT_EQ(reg.findCreator(""), nullptr);
  EXPECT_EQ(reg.findCreator("null_fn"), nullptr);

  reg.registerCreator("alpha", []() { return 7; });
  ASSERT_NE(reg.findCreator("alpha"), nullptr);
  EXPECT_EQ(reg.findCreator("alpha")(), 7);
  reg.registerCreator("alpha", []() { return 11; });
  EXPECT_EQ(reg.findCreator("alpha")(), 11);
  reg.unregisterCreator("alpha");
  EXPECT_EQ(reg.findCreator("alpha"), nullptr);

  constexpr int kWorkers = 4;
  constexpr int kOpsPerWorker = 32;
  std::vector<std::thread> threads;
  for (int t = 0; t < kWorkers; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kOpsPerWorker; ++i) {
        const std::string name = "b_" + std::to_string(t);
        reg.registerCreator(name, []() { return 42; });
        EXPECT_NE(reg.findCreator(name), nullptr);
      }
    });
  }
  for (auto& th : threads) th.join();
}

// ---------------------------------------------------------------------------
// 5. Focused Single-Method Invariants & v15 Front-End Config Formulas
// ---------------------------------------------------------------------------
TEST(UnitMathPhotonCurveRegistry, Vec3NegationDivAndTransformVectorInvariants) {
  constexpr float kDivTwo = 2.0f;
  const Vec3 v{kVecValX, kVecValY, kVecValZ};
  const Vec3 neg = -v;
  EXPECT_FLOAT_EQ(neg.x, -kVecValX);
  EXPECT_FLOAT_EQ((v / kDivTwo).y, kVecValY / kDivTwo);

  const Mat4 xf = Mat4::translation({kTransTestX, kTransTestY, kTransTestZ}) *
                  Mat4::rotY(kRotTestRad);
  const Vec3 dir{1.0f, 0.0f, 0.0f};
  EXPECT_NEAR(xf.transformVector(dir).norm(), 1.0f, kTol);
}

TEST(UnitMathPhotonCurveRegistry, Mat4ScaleMatrixScalesEachAxisIndependently) {
  const Mat4 s = Mat4::scale({kVecValX, kVecValY, kVecValZ});
  const Vec3 p = s.transformPoint({1.0f, 1.0f, 1.0f});
  EXPECT_FLOAT_EQ(p.x, kVecValX);
  EXPECT_FLOAT_EQ(p.y, kVecValY);
  EXPECT_FLOAT_EQ(p.z, kVecValZ);
}

TEST(UnitMathPhotonCurveRegistry, BrownConradyOriginIdentityAndSingleIterClamp) {
  const Vec2 d0 = distortNormalized(kZeroVal, kZeroVal, kBarrelDistort);
  EXPECT_FLOAT_EQ(d0.x, kZeroVal);
  EXPECT_FLOAT_EQ(d0.y, kZeroVal);
  const Vec2 u1 = undistortNormalized(kDistortTestX, kDistortTestY, kBarrelDistort, 0);
  EXPECT_TRUE(std::isfinite(u1.x) && std::isfinite(u1.y));
}

TEST(UnitMathPhotonCurveRegistry, LinearCodeIsStrictlyMonotonicWithinFullWell) {
  constexpr float kRadLow = 1.0f;
  constexpr float kRadMid = 4.0f;
  constexpr float kRadHigh = 12.0f;
  EXPECT_LT(photon::linearCode(kRadLow), photon::linearCode(kRadMid));
  EXPECT_LT(photon::linearCode(kRadMid), photon::linearCode(kRadHigh));
}

TEST(UnitMathPhotonCurveRegistry, ClosedCatmullRomNegativeAndEndWrapWorkCleanly) {
  constexpr float kJustPastOne = 1.0001f;
  constexpr float kJustAboveZero = 0.0001f;
  const ClosedCatmullRomCurve3 loop = buildCybercabLoopPath(0.0f);
  const Vec3 pA = loop.getPointAt(kJustPastOne);
  const Vec3 pB = loop.getPointAt(kJustAboveZero);
  EXPECT_NEAR((pA - pB).norm(), 0.0f, kLooseTol * 5.0f);
}

TEST(UnitMathPhotonCurveRegistry, LinearBoxDownsamplerFactorForWidthBranches) {
  constexpr int kWidth320 = 320;
  constexpr int kWidth724 = 724;
  constexpr int kWidth1448 = 1448;
  constexpr int kWidth1999 = 1999;
  constexpr int kWidth2000 = 2000;
  constexpr int kWidth2172 = 2172;
  constexpr int kFactorOne = 1;
  constexpr int kFactorTwo = 2;
  constexpr int kFactorFour = 4;
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(kWidth320), kFactorOne);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(kWidth724), kFactorOne);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(kWidth1448), kFactorTwo);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(kWidth1999), kFactorTwo);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(kWidth2000), kFactorFour);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(kWidth2172), kFactorFour);
}

TEST(UnitMathPhotonCurveRegistry, FreqSplitParamsForConfigScalesWithWidthAndReadNoise) {
  constexpr int kLowW = 320;
  constexpr int kHiW = 640;
  constexpr float kBaseSigma = 4.0f;
  SimConfig cfg = SimConfig::defaultConfig();
  cfg.photonReadNoiseB = 0.0f;
  const auto pLow = v15::FreqSplitParams::forConfig(kLowW, cfg);
  const auto pHi = v15::FreqSplitParams::forConfig(kHiW, cfg);
  EXPECT_FLOAT_EQ(pLow.sigmaPx, kBaseSigma);
  EXPECT_FLOAT_EQ(pHi.sigmaPx, kBaseSigma * kTwoVal);
  EXPECT_GT(pHi.radius(), pLow.radius());

  cfg.photonReadNoiseB = 100.0f;
  const auto pNoisy = v15::FreqSplitParams::forConfig(kLowW, cfg);
  EXPECT_GT(pNoisy.logEps, pLow.logEps);
}

TEST(UnitMathPhotonCurveRegistry, CustomModeSetUnregisterMissingAndDuplicateNoOp) {
  CustomModeSet s;
  s.registerMode("m1");
  s.registerMode("m1");
  s.unregisterMode("missing_mode");
  EXPECT_TRUE(s.contains("m1"));
  s.unregisterMode("m1");
  EXPECT_FALSE(s.contains("m1"));
}

TEST(UnitMathPhotonCurveRegistry, PipelineTelemetryDefaultsAreNonActiveZeroed) {
  pipeline::StageModuleTelemetry st{};
  EXPECT_FALSE(st.active);
  EXPECT_EQ(st.inputCount, 0u);
  EXPECT_EQ(st.rejectedInvalidCount, 0u);
  EXPECT_FALSE(st.fmeaFallback);
}

TEST(UnitMathPhotonCurveRegistry, CameraSpecIntrinsicsAndRenderOverscanThresholds) {
  constexpr float kWideFovDeg = 120.0f;
  constexpr float kNarrFovDeg = 50.0f;
  constexpr float kBarrelWideK1 = -0.22f;
  constexpr float kExpectedWideOverscan = 1.24f;
  constexpr float kExpectedStdOverscan = 1.04f;
  CameraSpec wide{};
  wide.hfovDeg = kWideFovDeg;
  wide.distortion[0] = kBarrelWideK1;
  EXPECT_FLOAT_EQ(wide.renderOverscan(), kExpectedWideOverscan);

  CameraSpec narrow{};
  narrow.hfovDeg = kNarrFovDeg;
  EXPECT_FLOAT_EQ(narrow.renderOverscan(), kExpectedStdOverscan);

  const auto intrW = wide.intrinsics(static_cast<int>(kPerspW), static_cast<int>(kPerspH));
  const auto intrN = narrow.intrinsics(static_cast<int>(kPerspW), static_cast<int>(kPerspH));
  EXPECT_GT(intrN.fx, intrW.fx);
  EXPECT_FLOAT_EQ(intrW.cx, kPerspW * kMidGain);
  EXPECT_FLOAT_EQ(intrW.cy, kPerspH * kMidGain);
}

TEST(UnitMathPhotonCurveRegistry, CameraSpecExtrinsicEgoAndVehicleLocalRoundTrip) {
  CameraSpec cam{};
  cam.posIso = {1.5f, 0.25f, 1.35f};
  cam.rpyDeg = {0.0f, -5.0f, 10.0f};
  const Mat4 egoFromCam = cam.extrinsicEgoFromCamISO();
  const Mat4 camFromEgo = cam.extrinsicCamFromEgoISO();
  const Vec3 ptCam{0.2f, -0.1f, 8.0f};
  const Vec3 backCam = camFromEgo.transformPoint(egoFromCam.transformPoint(ptCam));
  EXPECT_NEAR(backCam.x, ptCam.x, kTol);
  EXPECT_NEAR(backCam.y, ptCam.y, kTol);
  EXPECT_NEAR(backCam.z, ptCam.z, kTol);
}

TEST(UnitMathPhotonCurveRegistry, SimConfigVersionLightingAndSpatialModePredicates) {
  SimConfig cfg = SimConfig::defaultConfig();
  cfg.pipelineVersion = "v15";
  cfg.lightingMode = "night_glare";
  EXPECT_TRUE(cfg.isV15());
  EXPECT_TRUE(cfg.isNightGlare());
  cfg.pipelineVersion = "v14";
  cfg.lightingMode = "day";
  EXPECT_FALSE(cfg.isV15());
  EXPECT_FALSE(cfg.isNightGlare());
}

TEST(UnitMathPhotonCurveRegistry, SignalPhaseNameReturnsExpectedLabels) {
  EXPECT_STREQ(signalPhaseName(SignalPhase::Green), "GREEN");
  EXPECT_STREQ(signalPhaseName(SignalPhase::Yellow), "YELLOW");
  EXPECT_STREQ(signalPhaseName(SignalPhase::Red), "RED");
}

TEST(UnitMathPhotonCurveRegistry, Vec3NormSquaredMatchesSumOfCoordinateSquares) {
  const Vec3 v{kVecValX, kVecValY, kVecValZ};
  const float expectedSq = kVecValX * kVecValX + kVecValY * kVecValY + kVecValZ * kVecValZ;
  EXPECT_FLOAT_EQ(v.normSq(), expectedSq);
}

TEST(UnitMathPhotonCurveRegistry, Mat4DoubleTranspositionIsExactIdentity) {
  const Mat4 m = Mat4::rotX(kRotTestRad) * Mat4::rotZ(-kRotTestRad);
  const Mat4 tt = m.transposed().transposed();
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      EXPECT_FLOAT_EQ(tt.at(r, c), m.at(r, c));
    }
  }
}

TEST(UnitMathPhotonCurveRegistry, ClosedCatmullRomZeroTensionEvaluatesLinearSegments) {
  constexpr float kMidFrac = 0.125f;
  const std::vector<Vec3> sq{{0.0f, 0.0f, 0.0f}, {10.0f, 0.0f, 0.0f},
                             {10.0f, 0.0f, 10.0f}, {0.0f, 0.0f, 10.0f}};
  const ClosedCatmullRomCurve3 zeroTens(sq, 0.0f);
  const Vec3 p = zeroTens.evaluateRaw(kMidFrac);
  EXPECT_NEAR(p.x, 5.0f, kLooseTol);
  EXPECT_NEAR(p.z, 0.0f, kLooseTol);
}

TEST(UnitMathPhotonCurveRegistry, PhotonNoiseVarianceAtZeroMeanEqualsReadNoiseSquare) {
  constexpr float kReadVar = 9.0f;
  const photon::NoiseParams np{0.5f, kReadVar};
  EXPECT_FLOAT_EQ(photon::noiseVarianceDn(kZeroVal, np), kReadVar);
}

TEST(UnitMathPhotonCurveRegistry, BackendRegistryEmptyMissingLookupReturnsEmptyCallable) {
  using Fn = int (*)();
  BackendRegistry<Fn> reg;
  EXPECT_EQ(reg.findCreator("does_not_exist"), nullptr);
}

}  // namespace
}  // namespace cybercab
