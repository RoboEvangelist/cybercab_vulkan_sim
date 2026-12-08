#include "MetricsEvalHelpers.hpp"
#include "app/VulkanViewer.hpp"
#include "core/GpuProfiler.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <malloc.h>

namespace cybercab {
namespace {

using V15PureGaussianDefaultTest = testutil::SharedGpuMetricsTest;
constexpr float kOffMap = -350.0f;

long heapUsedBytes() {
  return static_cast<long>(::mallinfo2().uordblks);
}

void clearAgents(WorldEngine& w) {
  for (auto& vh : w.mutableVehicles()) {
    vh.pos = {kOffMap, 0.0f, kOffMap};
    vh.speed = vh.vx = vh.vz = 0.0f;
  }
  for (auto& p : w.mutablePedestrians()) {
    p.x = p.ax = p.bx = p.targetX = kOffMap;
    p.z = p.az = p.bz = p.targetZ = kOffMap;
  }
}

TEST_F(V15PureGaussianDefaultTest, V14UsesVoxelsAndV15UsesPureGaussiansZeroAllocs) {
  SimConfig v14Cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  EXPECT_EQ(v14Cfg.pipelineVersion, "v14");
  EXPECT_EQ(v14Cfg.spatialRepMode, "auto");
  EXPECT_TRUE(v14Cfg.usesVoxelGrid());
  EXPECT_FALSE(v14Cfg.isPureGaussian());
  const ViewerToggleState v14Tog = ViewerToggleState::forConfig(v14Cfg);
  EXPECT_TRUE(v14Tog.showVoxels);
  EXPECT_FALSE(v14Tog.showGaussians);
  EXPECT_TRUE(v14Tog.showShadows);

  SimConfig v15Cfg = v14Cfg;
  v15Cfg.pipelineVersion = "v15";
  EXPECT_FALSE(v15Cfg.usesVoxelGrid());
  EXPECT_TRUE(v15Cfg.isPureGaussian());
  const ViewerToggleState v15Tog = ViewerToggleState::forConfig(v15Cfg);
  EXPECT_FALSE(v15Tog.showVoxels);
  EXPECT_TRUE(v15Tog.showGaussians);
  EXPECT_FALSE(v15Tog.showShadows);

  WorldEngine world(v15Cfg);
  CameraRigRenderer rig;
  rig.init(s_ctx, v15Cfg, world);
  PerceptionPipeline pipe(v15Cfg);
  pipe.init(s_ctx, rig);
  TrajectoryPlanner planner(v15Cfg);
  GpuProfiler prof;
  prof.init(s_ctx, 64);

  EXPECT_EQ(pipe.occupancyFlow().voxelStateSSBO().handle(), VK_NULL_HANDLE);
  EXPECT_NE(pipe.occupancyFlow().trackPriorsSSBO().handle(), VK_NULL_HANDLE);

  OccupancyFlowNet guardOcc;
  guardOcc.initTrackPriorsOnly(s_ctx, v15Cfg);
  std::vector<ActiveVoxel> obsDummy(1u), shadDummy(1u);
  guardOcc.resetVoxels();
  guardOcc.readbackVoxels(v15Cfg, world.ego(), obsDummy, shadDummy);
  EXPECT_TRUE(obsDummy.empty() && shadDummy.empty());
  guardOcc.destroy();

  PerceptionFrameOutput out{};
  PlannerCommand cmd{};
  const float dt = 1.0f / v15Cfg.controlHz;
  for (int s = 0; s < 16; ++s) {
    rig.renderAllCameras(world, v15Cfg, static_cast<float>(s) * dt, &prof);
    pipe.runFrame(s_ctx, rig, world, dt, true, out, &prof);
    planner.plan(world, out, cmd);
    EXPECT_EQ(out.gpuStageMs.count("6_occ_flow"), 0u);
    EXPECT_TRUE(out.activeVoxels.empty());
    EXPECT_TRUE(out.shadowVoxels.empty());
    EXPECT_FALSE(out.v15Gaussians.empty());
    if (s >= 4) {
      EXPECT_FALSE(out.worldGhosts.empty());
    }
    EXPECT_STREQ(out.spatialBackend.backendId, "gaussianformer2_v15");
    EXPECT_FALSE(world.lastContact().occurred);
    world.stepAgents(dt);
    world.stepEgoAndPhysics(dt, cmd, {});
  }

  std::vector<ActiveVoxel> seedsScratch;
  seedsScratch.reserve(512u);
  const auto hostView = pipe.bevFormer().acquireHostView();
  std::vector<TrackPriorGpu> priors(static_cast<size_t>(v15Cfg.btMaxTracks));
  pipe.byteTracker().exportTrackPriorsGpu(world.ego(), priors);
  const long h0 = heapUsedBytes();
  for (int i = 0; i < 20; ++i) {
    spatial::BevPillarSeedExtractor::extract(
      v15Cfg, world.ego(), hostView, priors, seedsScratch);
    planner.plan(world, out, cmd);
  }
  EXPECT_EQ(heapUsedBytes() - h0, 0L);

  prof.destroy();
  pipe.destroy();
  rig.destroy();
}

TEST_F(V15PureGaussianDefaultTest, ClosedLoopHazardAndOpenSetObstaclesZeroCollisions) {
  auto runOpenSet = [&](const std::string& pipeVer, const std::string& spMode,
                        const std::string& wmMode,
                        const UnknownObstacleSpec& obs) {
    SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
    cfg.pipelineVersion = pipeVer;
    cfg.spatialRepMode = spMode;
    cfg.worldModelMode = wmMode;
    WorldEngine w(cfg);
    clearAgents(w);
    w.addUnknownRoadObstacle(obs);
    EgoState& e0 = w.mutableEgo();
    e0.pos = {-36.0f, 0.0f, obs.cz};
    e0.yaw = kPi * 0.5f;
    e0.speed = 8.5f;
    e0.currentLateralOffset = -1.9f;

    CameraRigRenderer rig;
    rig.init(s_ctx, cfg, w);
    PerceptionPipeline pipe(cfg);
    pipe.init(s_ctx, rig);
    TrajectoryPlanner planner(cfg);
    PerceptionFrameOutput out{};
    PlannerCommand cmd{};
    const float dt = 1.0f / cfg.controlHz;
    for (int s = 0; s < 130; ++s) {
      rig.renderAllCameras(w, cfg, static_cast<float>(s) * dt);
      pipe.runFrame(s_ctx, rig, w, dt, true, out);
      planner.plan(w, out, cmd);
      EXPECT_TRUE(out.activeVoxels.empty()) << pipeVer << "/" << obs.id;
      EXPECT_FALSE(w.lastContact().occurred)
        << pipeVer << "/" << obs.id << " s=" << s
        << " x=" << w.ego().pos.x << " spd=" << w.ego().speed
        << " tgt=" << cmd.targetSpeed << " beh=" << cmd.behaviorState
        << " obsD=" << cmd.minObstacleDist << " g=" << out.v15Gaussians.size();
      w.stepAgents(dt);
      w.stepEgoAndPhysics(dt, cmd, {});
    }
    const EgoState& ef = w.ego();
    const bool safe = (ef.pos.x + ef.hz < obs.cx - obs.hx + 0.5f && ef.speed < 1.2f) ||
                      (ef.currentLateralOffset > 0.5f && ef.pos.x > obs.cx - 2.0f);
    EXPECT_TRUE(safe) << pipeVer << "/" << obs.id << " spd=" << ef.speed << " lat=" << ef.currentLateralOffset;
    pipe.destroy();
    rig.destroy();
  };

  const float obsZ = WorldEngine::kLoopHalfZ + 1.9f;
  const UnknownObstacleSpec cargo{"CARGO", -14.0f, 0.60f, obsZ, 0.85f, 0.60f, 0.85f, 0.0f, {0.84f, 0.48f, 0.12f}, true};
  const UnknownObstacleSpec barrier{"BARRIER", -14.0f, 0.55f, obsZ, 1.10f, 0.55f, 0.55f, 0.0f, {0.56f, 0.60f, 0.65f}, true};
  runOpenSet("v15", "auto", "legacy", cargo);
  runOpenSet("v15", "auto", "hjepa", barrier);

  auto runJaywalk = [&](const char* pipeVer, const char* spMode) {
    SimConfig jayCfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
    jayCfg.pipelineVersion = pipeVer;
    jayCfg.spatialRepMode = spMode;
    WorldEngine jw(jayCfg);
    jw.triggerJaywalkerCutIn();
    CameraRigRenderer jrig;
    jrig.init(s_ctx, jayCfg, jw);
    PerceptionPipeline jpipe(jayCfg);
    jpipe.init(s_ctx, jrig);
    TrajectoryPlanner jpl(jayCfg);
    PerceptionFrameOutput jout{};
    PlannerCommand jcmd{};
    const float jdt = 1.0f / jayCfg.controlHz;
    for (int s = 0; s < 65; ++s) {
      jrig.renderAllCameras(jw, jayCfg, static_cast<float>(s) * jdt);
      jpipe.runFrame(s_ctx, jrig, jw, jdt, true, jout);
      jpl.plan(jw, jout, jcmd);
      EXPECT_TRUE(jout.activeVoxels.empty()) << pipeVer << "/" << spMode;
      EXPECT_FALSE(jout.v15Gaussians.empty()) << pipeVer << "/" << spMode;
      EXPECT_FALSE(jw.lastContact().occurred) << pipeVer << "/jaywalk s=" << s;
      jw.stepAgents(jdt);
      jw.stepEgoAndPhysics(jdt, jcmd, {});
    }
    jpipe.destroy();
    jrig.destroy();
  };
  runJaywalk("v15", "auto");
  runJaywalk("v14", "gaussians");
}

}  // namespace
}  // namespace cybercab
