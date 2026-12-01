#include "config/SimConfig.hpp"
#include "config/V15PolicyConfig.hpp"
#include "core/Math.hpp"
#include "core/TraceLogger.hpp"
#include "core/VulkanPipeline.hpp"
#include "perception/ConfidenceCalibrator.hpp"
#include "perception/MultiCamCorroboration.hpp"
#include "perception/SignalPerception.hpp"
#include "perception/v15/CalibSolver.hpp"
#include "perception/v15/KinematicNavEncoder.hpp"
#include "perception/v15/LinearBoxDownsampler.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"

#include <gtest/gtest.h>
#include <json/json.h>
#include <malloc.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cybercab {
namespace {

long currentHeapUsedBytes() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
  return static_cast<long>(::mallinfo2().uordblks);
#else
  return static_cast<long>(::mallinfo().uordblks);
#endif
}

struct TempYamlGuard {
  std::filesystem::path path;
  ~TempYamlGuard() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

std::string replaceFirstLine(const std::string& src, const std::string& prefix,
                             const std::string& replacementLine) {
  std::istringstream iss(src);
  std::ostringstream oss;
  std::string line;
  bool replaced = false;
  while (std::getline(iss, line)) {
    if (!replaced && line.rfind(prefix, 0) == 0) {
      oss << replacementLine << "\n";
      replaced = true;
    } else {
      oss << line << "\n";
    }
  }
  EXPECT_TRUE(replaced) << prefix;
  return oss.str();
}

signal::SignalObs makeSigObs(signal::SignalState st, float conf) {
  signal::SignalObs o{};
  o.rawState = st;
  o.confidence = conf;
  o.visible = (st != signal::SignalState::Unknown);
  const float rem = std::max(0.0f, 1.0f - conf) / 3.0f;
  o.probs = {rem, rem, rem, rem};
  o.probs[static_cast<size_t>(st)] = conf;
  return o;
}

TEST(Phase3Phase5FmeaTest, DownsampleFactorsAndIspPushConstantLayout) {
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(320), 1);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(640), 1);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(1448), 2);
  EXPECT_EQ(v15::LinearBoxDownsampler::factorForWidth(2896), 4);
  EXPECT_EQ(sizeof(IspPushConstants), 96u);
}

TEST(Phase3Phase5FmeaTest, ZeroAllocCalibWorkspaceAndNavEncoderDtClamp) {
  const SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  std::vector<v15::CalibRayObs> obs;
  obs.reserve(64u);
  for (int c = 0; c < 4; ++c) {
    const auto intr = cfg.cameras[static_cast<size_t>(c)].intrinsics(320, 240);
    for (int k = 0; k < 6; ++k) {
      obs.push_back({c, intr.cx, intr.cy - 20.0f + static_cast<float>(k) * 8.0f,
                     1.2f, 0.05f, 1.4f, 0.92f});
    }
  }

  v15::calib::EdgeNormalWorkspace ws;
  ws.reserve(static_cast<int>(cfg.cameras.size()), 128u);
  std::vector<Vec4> eqs;
  eqs.reserve(256u);
  v15::calib::extractEdgeNormals(cfg, 320, 240, obs, 0.0f, 0.0f, ws, eqs, false);

  const long calibBefore = currentHeapUsedBytes();
  for (int i = 0; i < 20; ++i) {
    v15::calib::extractEdgeNormals(cfg, 320, 240, obs, 0.0f, 0.0f, ws, eqs, false);
  }
  const long calibAfter = currentHeapUsedBytes();
  EXPECT_EQ(calibAfter - calibBefore, 0L);

  WorldEngine world(cfg);
  EgoState prevEgo = world.ego();
  EgoState currEgo = prevEgo;
  currEgo.pos.x += 0.25f;
  currEgo.speed = 9.0f;

  v15::KinematicNavEncoder nav;
  nav.reset();
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  nav.pushImuSample({9.0f, 0.5f, 0.02f, 0.01f, 0.0f, 0.0f, 0.01f});
  nav.pushControlStep(prevEgo, currEgo, 1.0f / 36.0f);
  nav.encodeNavigation(world, -1.0f, 5.0f);

  const long navBefore = currentHeapUsedBytes();
  for (int i = 0; i < 20; ++i) {
    nav.pushImuSample({9.0f, 0.2f, 0.01f, 0.01f, 0.0f, 0.0f, 0.0f});
    nav.pushControlStep(prevEgo, currEgo, nanV);
    nav.pushControlStep(prevEgo, currEgo, 10.0f);
    nav.encodeNavigation(world, -1.0f, 5.0f);
  }
  const long navAfter = currentHeapUsedBytes();
  EXPECT_EQ(navAfter - navBefore, 0L);

  const auto mean = nav.meanImu();
  EXPECT_TRUE(std::isfinite(mean.speed));
  EXPECT_TRUE(std::isfinite(mean.dt));
  EXPECT_GE(mean.dt, 1e-4f);
  EXPECT_LE(mean.dt, 0.25f);
  for (const auto& tok : nav.navTokens()) {
    EXPECT_TRUE(std::isfinite(tok.posVeh.x));
    EXPECT_TRUE(std::isfinite(tok.posVeh.y));
    EXPECT_TRUE(std::isfinite(tok.tanVeh.x));
    EXPECT_TRUE(std::isfinite(tok.tanVeh.y));
  }
}

TEST(Phase3Phase5FmeaTest, Phase4UndistortSignalFsmCalibratorAndCorroboration) {
  const std::array<float, 4> wideDist{-0.245f, 0.072f, -0.0004f, 0.0002f};
  for (float xu : {-0.45f, -0.25f, 0.0f, 0.25f, 0.45f}) {
    for (float yu : {-0.35f, -0.18f, 0.0f, 0.18f, 0.35f}) {
      const Vec2 xd = distortNormalized(xu, yu, wideDist);
      const Vec2 rec = undistortNormalized(xd.x, xd.y, wideDist);
      EXPECT_NEAR(rec.x, xu, 1e-4f);
      EXPECT_NEAR(rec.y, yu, 1e-4f);
    }
  }

  signal::SignalTemporalFilter flt;
  for (int i = 0; i < 5; ++i) {
    flt.update(makeSigObs(signal::SignalState::Red, 0.94f));
  }
  EXPECT_EQ(flt.state(), signal::SignalState::Red);
  flt.update(makeSigObs(signal::SignalState::Green, 0.75f));
  flt.update(makeSigObs(signal::SignalState::Green, 0.75f));
  flt.update(makeSigObs(signal::SignalState::Unknown, 0.85f));
  flt.update(makeSigObs(signal::SignalState::Green, 0.75f));
  EXPECT_EQ(flt.update(makeSigObs(signal::SignalState::Green, 0.75f)),
            signal::SignalState::Red);
  EXPECT_EQ(flt.update(makeSigObs(signal::SignalState::Green, 0.90f)),
            signal::SignalState::Green);

  const auto pDayClean = cybercab::calib::paramsForCondition(false, 0.0f, 1);
  const auto pDaySoil = cybercab::calib::paramsForCondition(false, 1.0f, 1);
  const auto pNightClean = cybercab::calib::paramsForCondition(true, 0.0f, 1);
  const auto pNightSoil = cybercab::calib::paramsForCondition(true, 1.0f, 1);
  EXPECT_GT(pDaySoil.temperature, pDayClean.temperature);
  EXPECT_GT(pNightSoil.temperature, pNightClean.temperature);
  EXPECT_GT(pNightSoil.temperature, pDaySoil.temperature);

  Detection3D keep{};
  keep.camIndex = 0;
  keep.semantic = SemanticClass::Vehicle;
  keep.camWeight = 1.0f;
  keep.score = 0.70f;
  keep.epistemicSigma = 0.40f;
  keep.corroboratingCamMask = multicam::camBit(0);
  keep.corroboratingCamCount = 1;

  Detection3D cand{};
  cand.camIndex = 1;
  cand.semantic = SemanticClass::Vehicle;
  cand.camWeight = 1.0f;
  cand.score = 0.65f;
  cand.corroboratingCamMask = multicam::camBit(1) | multicam::camBit(2);
  cand.corroboratingCamCount = 2;

  multicam::applyDetectionCorroboration(keep, cand);
  EXPECT_EQ(keep.corroboratingCamCount, 3);
  const float expectedScore =
    std::min(multicam::kMaxCorrobScore,
             0.70f + 2.0f * multicam::kCorrobScoreBoost * cand.score);
  const float expectedSigma =
    std::max(0.40f * multicam::kMinCorrobSigmaFloor,
             0.40f * multicam::kCorrobSigmaFactor * multicam::kCorrobSigmaFactor);
  EXPECT_FLOAT_EQ(keep.score, expectedScore);
  EXPECT_FLOAT_EQ(keep.epistemicSigma, expectedSigma);
}

TEST(Phase3Phase5FmeaTest, Phase5YamlValidationAndTraceLoggerSanitization) {
  std::ifstream ifs(resolveAssetPath("config/cybercab_sim.yaml"));
  std::ostringstream ss;
  ss << ifs.rdbuf();
  const std::string baseYaml = ss.str();

  const TempYamlGuard simTmp{
    std::filesystem::temp_directory_path() / "cybercab_phase5_bad_sim.yaml"};
  const std::vector<std::pair<std::string, std::string>> badSimCases{
    {"  control_hz:", "  control_hz: .nan"},
    {"    step_x:", "    step_x: 0.005"},
    {"  spatial_rep_mode:", "  spatial_rep_mode: \"bogus\""},
    {"  pipeline_version:",
     "  pipeline_version: \"v15\"\n  v15_policy_config: \"nonexistent_policy.yaml\""}
  };
  for (const auto& [prefix, repl] : badSimCases) {
    std::ofstream out(simTmp.path, std::ios::trunc);
    out << replaceFirstLine(baseYaml, prefix, repl);
    out.close();
    EXPECT_THROW((void)SimConfig::loadFromYaml(simTmp.path.string()),
                 std::runtime_error) << repl;
  }

  const TempYamlGuard polTmp{
    std::filesystem::temp_directory_path() / "cybercab_phase5_bad_pol.yaml"};
  for (const char* badPol : {
      "lane_centering:\n  lane_center_abs_m: .nan\n",
      "autoregressive_rollout:\n  min_lookahead_m: 0.0\n",
      "safety_shield:\n  autoshift_reverse_speed_ms: 0.5\n"}) {
    std::ofstream out(polTmp.path, std::ios::trunc);
    out << badPol;
    out.close();
    EXPECT_THROW((void)V15PolicyConfig::loadFromYaml(polTmp.path.string()),
                 std::runtime_error) << badPol;
  }

  const SimConfig cfg = SimConfig::defaultConfig();
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  const float infV = std::numeric_limits<float>::infinity();
  EgoState ego{};
  ego.pos = {nanV, 0.0f, infV};
  ego.speed = -infV;
  ego.pitch = nanV;
  PlannerCommand cmd{};
  cmd.rssSafeDist = nanV;
  cmd.minObstacleDist = infV;
  cmd.behaviorState = "CRUISING";

  PerceptionFrameOutput perc{};
  perc.forwardEpistemicSigma = nanV;
  for (int i = 0; i < 2; ++i) {
    perc.soilCameras[static_cast<size_t>(i)].meanSoilProb = 0.85f;
    perc.soilCameras[static_cast<size_t>(i)].tokenWeight = 0.15f;
  }
  perc.soilCameras[2].meanEpistemicVar = infV;
  perc.v15.active = true;
  perc.v15.calibPitchDeg = nanV;
  perc.gaussianFormer3D.active = true;
  perc.gaussianFormer3D.meanOpacity = infV;
  perc.worldModelSota.active = true;
  perc.worldModelSota.predSurprise = nanV;

  const std::string jsonLine =
    TraceLogger::formatFrameJson(7, nanV, cfg, ego, cmd, perc, ContactEvent{});
  EXPECT_EQ(jsonLine.find("nan"), std::string::npos);
  EXPECT_EQ(jsonLine.find("NaN"), std::string::npos);
  EXPECT_EQ(jsonLine.find("inf"), std::string::npos);
  EXPECT_EQ(jsonLine.find("Inf"), std::string::npos);

  Json::CharReaderBuilder rb;
  rb["strictRoot"] = true;
  rb["allowSpecialFloats"] = false;
  Json::Value root;
  std::string errs;
  std::istringstream iss(jsonLine);
  ASSERT_TRUE(Json::parseFromStream(rb, iss, &root, &errs)) << errs;
  EXPECT_EQ(root["soiled_fwd_cams"].asInt(), 2);
  EXPECT_FLOAT_EQ(root["ego"]["x"].asFloat(), 0.0f);
  EXPECT_FLOAT_EQ(root["ego"]["rss_safe_dist_m"].asFloat(), 0.0f);
  EXPECT_FLOAT_EQ(root["v15"]["calib_pitch_deg"].asFloat(), 0.0f);
  EXPECT_FLOAT_EQ(root["gaussianformer3d"]["mean_opacity"].asFloat(), 0.0f);
  EXPECT_FLOAT_EQ(root["world_model_sota"]["pred_surprise"].asFloat(), 0.0f);
}

}  // namespace
}  // namespace cybercab
