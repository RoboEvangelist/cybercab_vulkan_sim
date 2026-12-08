#include "MetricsEvalHelpers.hpp"
#include "config/SimConfig.hpp"
#include "core/TraceLogger.hpp"

#include <gtest/gtest.h>
#include <json/json.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace cybercab {
namespace {

struct TempYamlGuard {
  std::filesystem::path path;
  explicit TempYamlGuard(const std::string& name, const std::string& body)
      : path(std::filesystem::temp_directory_path() / name) {
    std::ofstream f(path, std::ios::trunc);
    f << body;
  }
  ~TempYamlGuard() {
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }
};

TEST(PipelineCliAndYamlModesTest, LoadsYamlStageModesAndRejectsInvalidModes) {
  const SimConfig def = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  EXPECT_EQ(def.soilMode, "auto");
  EXPECT_EQ(def.frontEndMode, "auto");
  EXPECT_EQ(def.detectorMode, "auto");
  EXPECT_EQ(def.trackerMode, "auto");
  EXPECT_EQ(def.bevMode, "auto");
  EXPECT_EQ(def.plannerMode, "auto");
  EXPECT_EQ(def.spatialRepMode, "auto");
  EXPECT_EQ(def.worldModelMode, "legacy");

  const std::string overrideYaml =
    "simulation:\n"
    "  pipeline_version: \"v15\"\n"
    "  soil_mode: \"gpu_soil\"\n"
    "  frontend_mode: \"v15_photon_plucker\"\n"
    "  detector_mode: \"rtdetr\"\n"
    "  tracker_mode: \"bytetrack\"\n"
    "  bev_mode: \"bevformer\"\n"
    "  spatial_rep_mode: \"gaussianformer3d\"\n"
    "  world_model_mode: \"hjepa\"\n"
    "  planner_mode: \"autoreg\"\n";
  {
    TempYamlGuard yg("cybercab_test_valid_modes.yaml", overrideYaml);
    const SimConfig cfg = SimConfig::loadFromYaml(yg.path.string());
    EXPECT_EQ(cfg.soilMode, "gpu_soil");
    EXPECT_EQ(cfg.frontEndMode, "v15_photon_plucker");
    EXPECT_EQ(cfg.detectorMode, "rtdetr");
    EXPECT_EQ(cfg.trackerMode, "bytetrack");
    EXPECT_EQ(cfg.bevMode, "bevformer");
    EXPECT_EQ(cfg.spatialRepMode, "gaussianformer3d");
    EXPECT_EQ(cfg.worldModelMode, "hjepa");
    EXPECT_EQ(cfg.plannerMode, "autoreg");
  }

  SimConfig::registerCustomTrackerMode("ocsort_custom");
  {
    TempYamlGuard yg("cybercab_test_custom_mode.yaml",
                     "simulation:\n  tracker_mode: \"ocsort_custom\"\n");
    const SimConfig cfg = SimConfig::loadFromYaml(yg.path.string());
    EXPECT_EQ(cfg.trackerMode, "ocsort_custom");
  }
  SimConfig::unregisterCustomTrackerMode("ocsort_custom");

  const char* invalidKeys[] = {
    "soil_mode", "frontend_mode", "detector_mode", "tracker_mode",
    "bev_mode", "spatial_rep_mode", "world_model_mode", "planner_mode"
  };
  for (const char* k : invalidKeys) {
    TempYamlGuard bad("cybercab_test_invalid_mode.yaml",
                      std::string("simulation:\n  ") + k + ": \"nonexistent_mode_xyz\"\n");
    EXPECT_THROW(SimConfig::loadFromYaml(bad.path.string()), std::runtime_error) << k;
  }
}

TEST(PipelineCliAndYamlModesTest, TraceLoggerEmitsPipelineModulesWithDeterministicTimingGate) {
  const SimConfig cfg = SimConfig::defaultConfig();
  const EgoState ego{};
  const ContactEvent contact{};
  Json::CharReaderBuilder rb;

  auto parse = [&](const std::string& raw) {
    Json::Value root;
    std::string errs;
    std::istringstream iss(raw);
    EXPECT_TRUE(Json::parseFromStream(rb, iss, &root, &errs)) << errs;
    return root;
  };

  PerceptionFrameOutput idlePerc{};
  PlannerCommand idleCmd{};
  const Json::Value jIdle = parse(TraceLogger::formatFrameJson(0, 0.0f, cfg, ego, idleCmd, idlePerc, contact));
  EXPECT_FALSE(jIdle.isMember("pipeline_modules"));

  PerceptionFrameOutput perc{};
  perc.pipelineModules.active = true;
  perc.pipelineModules.soil = {true, "stub_soil", 8u, 64u, 0u, false, 0.11f};
  perc.pipelineModules.frontEnd = {false, "none_v14", 0u, 0u, 0u, false, 0.0f};
  perc.pipelineModules.detector = {true, "stub_det", 4u, 3u, 1u, true, 0.42f};
  perc.pipelineModules.tracker = {true, "stub_trk", 3u, 2u, 0u, false, 0.15f};
  perc.pipelineModules.bev = {true, "stub_bev", 2400u, 120u, 0u, false, 0.25f};
  perc.pipelineModules.spatial = {true, "voxel_occ_flow_v14", 0u, 100u, 0u, false, 0.19f};
  perc.pipelineModules.worldModel = {true, "stub_wm", 2u, 6u, 0u, false, 0.22f};
  PlannerCommand cmd{};
  cmd.plannerBackend = {true, "stub_pl", 24u, false, 0.33f};

  const std::string detJson = TraceLogger::formatFrameJson(1, 0.02f, cfg, ego, cmd, perc, contact);
  const Json::Value jDet = parse(detJson);
  ASSERT_TRUE(jDet.isMember("pipeline_modules"));
  const auto& pm = jDet["pipeline_modules"];
  for (const char* k : {"soil", "frontend", "detector", "tracker", "bev", "spatial", "world_model", "planner"}) {
    EXPECT_TRUE(pm.isMember(k)) << k;
  }
  EXPECT_EQ(pm["detector"]["backend_id"].asString(), "stub_det");
  EXPECT_EQ(pm["detector"]["output_count"].asUInt(), 3u);
  EXPECT_EQ(pm["detector"]["rejected_invalid_count"].asUInt(), 1u);
  EXPECT_TRUE(pm["detector"]["fmea_fallback"].asBool());
  EXPECT_FALSE(pm["detector"].isMember("stage_cpu_ms"));
  EXPECT_EQ(pm["planner"]["backend_id"].asString(), "stub_pl");
  EXPECT_EQ(pm["planner"]["output_count"].asUInt(), 24u);

  perc.gpuStageMs["1_soil"] = 0.05f;
  const Json::Value jTimed = parse(TraceLogger::formatFrameJson(2, 0.04f, cfg, ego, cmd, perc, contact));
  ASSERT_TRUE(jTimed["pipeline_modules"]["detector"].isMember("stage_cpu_ms"));
  EXPECT_NEAR(jTimed["pipeline_modules"]["detector"]["stage_cpu_ms"].asDouble(), 0.42, 1e-3);
  ASSERT_TRUE(jTimed["pipeline_modules"]["planner"].isMember("stage_cpu_ms"));
  EXPECT_NEAR(jTimed["pipeline_modules"]["planner"]["stage_cpu_ms"].asDouble(), 0.33, 1e-3);
}

}  // namespace
}  // namespace cybercab
