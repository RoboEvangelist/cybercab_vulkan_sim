#include "MetricsEvalHelpers.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/pipeline/PerceptionPipelineFactories.hpp"
#include "perception/spatial/SpatialBackendFactory.hpp"
#include "perception/spatial/SpatialMetricsTracker.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include "planning/pipeline/PlannerBackendFactory.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"
#include <gtest/gtest.h>
#include <json/json.h>
#include <limits>
#include <sstream>

namespace cybercab::pipeline {
namespace {

using PipelineDropInSwapsTest = testutil::SharedGpuMetricsTest;

SimConfig halfCfg(const std::string& ver = "v14") {
  SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = ver; cfg.initialResMode = "half";
  const auto p = cfg.resolveInitialRes(); cfg.camWidth = p.width; cfg.camHeight = p.height;
  return cfg;
}

struct MockSoil final : public SoilBackendBase<MockSoil> {
  const char* backendId() const noexcept override { return "mock_soil"; }
  bool usesGpuShader() const noexcept override { return false; }
  void inferSoil(const SimConfig& c, std::array<SoilCameraSummary, 8>& cams, std::vector<SoilPatchStats>& p, float& f) {
    for (int i = 0; i < 8; ++i) cams[i] = {i, 0.02f, 0.98f, c.soilBaseEpistemicVar, 0.3f};
    p.assign(static_cast<size_t>(std::max(1, 8 * c.soilPatchCols * c.soilPatchRows)),
             {0.02f, 0.98f, c.soilBaseEpistemicVar, 0.3f});
    f = 0.2f;
  }
};
struct MockFront final : public FrontEndBackendBase<MockFront> {
  const char* backendId() const noexcept override { return "mock_fe"; }
  bool isActive() const noexcept override { return true; }
  void onFinishBatch2(const VulkanContext&, const EgoState&, PerceptionFrameOutput& out,
                      GpuProfiler*, const std::vector<V15Gaussian3D>*, const std::vector<ActiveVoxel>*) {
    out.v15.active = true; out.v15.preferredLaneOffsetM = -1.90f;
  }
};
struct MockDet final : public DetectorBackendBase<MockDet> {
  const char* backendId() const noexcept override { return "mock_det"; }
  void inferDetections(const SimConfig&, const CameraRigRenderer&, const EgoState& ego,
                       std::vector<Detection2D>& d2, std::vector<Detection3D>& d3) {
    Detection2D v2{}; v2.camIndex = 0; v2.wNorm = 0.1f; v2.hNorm = 0.1f; v2.score = 0.9f; d2.push_back(v2);
    Detection3D v3{}; v3.camIndex = 0; v3.worldPos = {ego.pos.x + 22.0f, 0.7f, ego.pos.z}; v3.egoPos = {22.0f, 0.0f, 0.7f};
    v3.halfExtents = {1.0f, 0.7f, 2.1f}; v3.rangeM = 22.0f; v3.score = 0.9f; v3.camWeight = 1.0f; d3.push_back(v3);
    v3.score = std::numeric_limits<float>::quiet_NaN(); d3.push_back(v3);
  }
};
struct MockTrack final : public TrackerBackendBase<MockTrack> {
  const char* backendId() const noexcept override { return "mock_trk"; }
  void inferTracks(const SimConfig&, float, const EgoState&, const std::vector<Detection3D>& d, std::vector<Track3D>& o) {
    for (size_t i = 0; i < d.size(); ++i) {
      Track3D t{}; t.trackId = static_cast<int>(i + 1); t.state = TrackState::Tracked; t.semantic = d[i].semantic;
      t.worldPos = d[i].worldPos; t.egoPos = d[i].egoPos; t.halfExtents = d[i].halfExtents;
      t.score = d[i].score; t.posSigmaM = 0.25f; o.push_back(t);
    }
  }
};
struct MockBev final : public BevBackendBase<MockBev> {
  const char* backendId() const noexcept override { return "mock_bev"; }
  bool usesGpuShader() const noexcept override { return false; }
  void populateCpuPillars(const SimConfig&, const EgoState&, float,
                          std::vector<Vec4>& feat, std::vector<Vec4>& meta, std::vector<Vec4>& pz) {
    for (size_t c = 0; c < meta.size(); ++c) if (c % 25u == 12u) {
      meta[c] = {0.9f, 1.0f, 0.6f, 0.1f}; feat[c * 4u + 1u] = {0.65f, 0.0f, 0.0f, 0.0f};
      feat[c * 4u + 2u] = {0.0f, 0.0f, 0.25f, 0.0f}; pz[c] = {0.2f, 0.8f, 0.1f, 0.0f};
    }
  }
};
struct MockSpatial final : public spatial::SpatialBackendBase<MockSpatial> {
  const char* backendId() const noexcept override { return "mock_spa"; }
  bool usesVoxelGrid() const noexcept override { return false; }
  bool producesGaussians() const noexcept override { return true; }
  bool splatsToVoxels() const noexcept override { return false; }
  void inferPrimitives(const spatial::SpatialBackendContext& ctx, PerceptionFrameOutput&,
                       std::vector<spatial::GaussianPrimitive3D>& out) {
    out.push_back({{ctx.ego.pos.x + 22.0f, 0.7f, ctx.ego.pos.z, 0.9f}, {1.0f, 0.7f, 2.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {}});
  }
};
struct MockWm final : public WorldModelBackendBase<MockWm> {
  const char* backendId() const noexcept override { return "mock_wm"; }
  bool usesGpuShader() const noexcept override { return false; }
  void inferWorldModel(const SimConfig&, const WorldEngine&, float, PerceptionFrameOutput& out, std::vector<WorldGhost>& ghosts) {
    WorldGhost g{{20.0f, 0.7f, 0.0f, 1.4f}, {1.0f, 0.4f, 0.1f, 0.7f}, {}}; ghosts.push_back(g);
    g.colorAlpha.w = 2.5f; ghosts.push_back(g);
    out.worldModelSota.active = true; out.worldModelSota.recommendedLatM = -1.90f; out.worldModelSota.recommendedSpeedScale = 1.0f;
  }
};
struct MockPlanner final : public planning::PlannerBackendBase<MockPlanner> {
  explicit MockPlanner(const char* id = "mock_pl") : id_(id) {}
  const char* backendId() const noexcept override { return id_; }
  void computePlan(const SimConfig&, WorldEngine& w, const PerceptionFrameOutput&, PlannerCommand& cmd) {
    cmd.targetSpeed = 7.5f; cmd.rssSafeDist = 5.0f; cmd.minObstacleDist = 20.0f;
    cmd.behaviorState = "CRUISING"; cmd.optimalTrajectory.assign(6u, w.ego().pos);
  }
  const char* id_;
};
struct MockGuard {
  ~MockGuard() {
    SoilBackendFactory::unregisterBackend("mock_soil"); FrontEndBackendFactory::unregisterBackend("mock_fe");
    DetectorBackendFactory::unregisterBackend("mock_det"); TrackerBackendFactory::unregisterBackend("mock_trk");
    BevBackendFactory::unregisterBackend("mock_bev"); spatial::SpatialBackendFactory::unregisterBackend("mock_spa");
    WorldModelBackendFactory::unregisterBackend("mock_wm"); planning::PlannerBackendFactory::unregisterBackend("mock_pl");
  }
};

TEST_F(PipelineDropInSwapsTest, FactoryAndDiSwapAllEightStagesWithMetricsManifest) {
  MockGuard guard;
#define REG_STG(F, N, T) F::registerBackend(N, [](const SimConfig&) { return std::make_unique<T>(); })
  REG_STG(SoilBackendFactory, "mock_soil", MockSoil); REG_STG(FrontEndBackendFactory, "mock_fe", MockFront);
  REG_STG(DetectorBackendFactory, "mock_det", MockDet); REG_STG(TrackerBackendFactory, "mock_trk", MockTrack);
  REG_STG(BevBackendFactory, "mock_bev", MockBev); REG_STG(WorldModelBackendFactory, "mock_wm", MockWm);
  REG_STG(planning::PlannerBackendFactory, "mock_pl", MockPlanner);
  spatial::SpatialBackendFactory::registerBackend("mock_spa", [](const SimConfig&, v15::GaussianWorldModel*) { return std::make_unique<MockSpatial>(); });
#undef REG_STG
  SimConfig cfg = halfCfg("v14");
  cfg.soilMode = "mock_soil"; cfg.frontEndMode = "mock_fe"; cfg.detectorMode = "mock_det"; cfg.trackerMode = "mock_trk";
  cfg.bevMode = "mock_bev"; cfg.spatialRepMode = "mock_spa"; cfg.worldModelMode = "mock_wm"; cfg.plannerMode = "mock_pl";
  WorldEngine w(cfg); CameraRigRenderer rig; rig.init(s_ctx, cfg, w);
  PerceptionPipeline pipe(cfg); pipe.init(s_ctx, rig); TrajectoryPlanner planner(cfg);
  spatial::SpatialMetricsTracker metrics(16u); PerceptionFrameOutput out{}; PlannerCommand cmd{};
  const float dt = 1.0f / cfg.controlHz;
  for (int s = 0; s < 6; ++s) {
    rig.renderAllCameras(w, cfg, static_cast<float>(s) * dt);
    pipe.runFrame(s_ctx, rig, w, dt, true, out); planner.plan(w, out, cmd);
    metrics.recordFrame({&cfg, &w, &out, &cmd, 1.5, dt, 15.0f, false});
    w.stepAgents(dt); w.stepEgoAndPhysics(dt, cmd, {});
  }
  EXPECT_EQ(out.detections3D.size(), 1u); EXPECT_EQ(out.tracks.size(), 1u); EXPECT_EQ(out.worldGhosts.size(), 1u);
  EXPECT_EQ(out.spatialGaussians().size(), 1u); EXPECT_EQ(out.pipelineModules.detector.rejectedInvalidCount, 1u);
  EXPECT_EQ(out.pipelineModules.worldModel.rejectedInvalidCount, 1u); EXPECT_GT(out.bevSummary.observedCells, 0);
  const auto rep = metrics.finalize("swap8", cfg, 0.5, 0.5, 0u, 0u, true);
  EXPECT_EQ(rep.stages.soil, "mock_soil"); EXPECT_EQ(rep.stages.frontEnd, "mock_fe"); EXPECT_EQ(rep.stages.detector, "mock_det");
  EXPECT_EQ(rep.stages.tracker, "mock_trk"); EXPECT_EQ(rep.stages.bev, "mock_bev"); EXPECT_EQ(rep.stages.spatial, "mock_spa");
  EXPECT_EQ(rep.stages.worldModel, "mock_wm"); EXPECT_EQ(rep.stages.planner, "mock_pl");
  EXPECT_GE(rep.stages.totalStageRejectedOutputs, 12u); EXPECT_GE(rep.stages.stageFmeaFallbacks, 12u);
  Json::CharReaderBuilder rb; Json::Value root; std::string errs; std::istringstream iss(rep.toJson());
  ASSERT_TRUE(Json::parseFromStream(rb, iss, &root, &errs)) << errs;
  EXPECT_EQ(root["stages"]["tracker"].asString(), "mock_trk"); EXPECT_EQ(root["stages"]["planner"].asString(), "mock_pl");
  pipe.destroy();

  PerceptionPipeline pipeDi(halfCfg("v14"), {std::make_unique<MockSoil>(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr});
  pipeDi.init(s_ctx, rig); TrajectoryPlanner pDi(cfg, std::make_unique<MockPlanner>("di_pl"));
  pipeDi.runFrame(s_ctx, rig, w, dt, true, out); pDi.plan(w, out, cmd);
  EXPECT_STREQ(out.pipelineModules.soil.backendId, "mock_soil"); EXPECT_STREQ(cmd.plannerBackend.backendId, "di_pl");
  pDi.setBackend(std::make_unique<MockPlanner>("alt_pl")); pDi.plan(w, out, cmd);
  EXPECT_STREQ(cmd.plannerBackend.backendId, "alt_pl"); pipeDi.destroy(); rig.destroy();
}

TEST_F(PipelineDropInSwapsTest, CpuBevBridgesToV14VoxelsAndV15GaussiansWithCrossPlanners) {
  MockGuard guard; BevBackendFactory::registerBackend("mock_bev", [](const SimConfig&) { return std::make_unique<MockBev>(); });
  for (const char* ver : {"v14", "v15"}) {
    SimConfig cfg = halfCfg(ver); cfg.bevMode = "mock_bev";
    cfg.spatialRepMode = (std::string(ver) == "v14") ? "legacy" : "auto";
    cfg.plannerMode = (std::string(ver) == "v14") ? "autoreg" : "quintic_rss";
    WorldEngine w(cfg); CameraRigRenderer rig; rig.init(s_ctx, cfg, w);
    PerceptionPipeline pipe(cfg); pipe.init(s_ctx, rig); TrajectoryPlanner planner(cfg);
    PerceptionFrameOutput out{}; PlannerCommand cmd{}; const float dt = 1.0f / cfg.controlHz;
    for (int s = 0; s < 8; ++s) {
      rig.renderAllCameras(w, cfg, static_cast<float>(s) * dt);
      pipe.runFrame(s_ctx, rig, w, dt, true, out); planner.plan(w, out, cmd);
      w.stepAgents(dt); w.stepEgoAndPhysics(dt, cmd, {}); EXPECT_FALSE(w.lastContact().occurred);
    }
    EXPECT_STREQ(out.pipelineModules.bev.backendId, "mock_bev");
    if (std::string(ver) == "v14") {
      EXPECT_STREQ(cmd.plannerBackend.backendId, "autoreg_v15"); EXPECT_FALSE(out.activeVoxels.empty());
    } else {
      EXPECT_STREQ(cmd.plannerBackend.backendId, "quintic_rss_v14"); EXPECT_TRUE(out.activeVoxels.empty()); EXPECT_FALSE(out.spatialGaussians().empty());
    }
    pipe.destroy(); rig.destroy();
  }
}

}  // namespace
}  // namespace cybercab::pipeline
