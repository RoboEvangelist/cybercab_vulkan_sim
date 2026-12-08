#include "MetricsEvalHelpers.hpp"
#include "core/GpuProfiler.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/spatial/SpatialMetricsTracker.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include <gtest/gtest.h>
#include <chrono>
#include <cmath>
#include <malloc.h>

namespace cybercab::spatial {
namespace {

using SpatialMetricsBenchmarkTest = testutil::SharedGpuMetricsTest;
using Clk = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

long heapUsedBytes() {
  return static_cast<long>(::mallinfo2().uordblks);
}

TEST(SpatialMetricsTrackerUnitTest, AccumulatesJsonMarkdownAndEmptyGuards) {
  SpatialMetricsTracker tr(16u);
  const SimConfig cfg = SimConfig::defaultConfig();
  tr.recordFrame(SpatialFrameSample{});
  const SpatialMetricsReport emptyRep = tr.finalize("empty", cfg, 0.0, 0.0, 0u, 0u, false);
  EXPECT_EQ(emptyRep.mission.stepsRun, 0u);

  WorldEngine w(cfg);
  PerceptionFrameOutput p{};
  p.spatialBackend.active = true;
  p.spatialBackend.backendId = "gaussianformer2_v15";
  p.spatialBackend.rejectedInvalidCount = 2u;
  p.gpuStageMs["6_occ_flow"] = 0.25;
  p.eval = {0.8f, 0.9f, 0.3f, 2, 2, 0, 0, 0, 0, 0, 0, 2.5};
  p.v15Gaussians.push_back({
    {w.ego().pos.x + 8.0f, 0.7f, w.ego().pos.z, 0.9f},
    {0.9f, 0.7f, 2.0f, 1.0f}, {2.0f, 0.0f, 0.0f, 1.0f}, {0.9f, 0.3f, 0.2f, 0.95f}});

  PlannerCommand cmd{};
  cmd.aebActive = true;
  cmd.rssSafeDist = 11.0f;
  cmd.behaviorState = "FOLLOWING_LEAD";
  tr.recordFrame({&cfg, &w, &p, &cmd, 5.0, 1.0f / 36.0f, 6.5f, false});

  p.activeVoxels.push_back({10.f, 0.f, 0.8f, w.ego().pos.x + 10.f, w.ego().pos.z,
                            SemanticClass::Vehicle, 0.9f, 0.f, 0.f, 0.2f});
  cmd.behaviorState = "LANE_CHANGE_OVERTAKE";
  cmd.aebActive = false;
  w.mutableEgo().speed = 8.0f;
  w.mutableEgo().currentLateralOffset = -1.7f;
  tr.recordFrame({&cfg, &w, &p, &cmd, 7.0, 1.0f / 36.0f, 5.2f, true});
  cmd.behaviorState = "YIELDING_PEDESTRIAN";
  w.mutableEgo().currentLateralOffset = -1.6f;
  tr.recordFrame({&cfg, &w, &p, &cmd, 9.0, 1.0f / 36.0f, 4.1f, true});

  const SpatialMetricsReport rep = tr.finalize("unit", cfg, 0.85, 0.80, 0u, 0u, true);
  EXPECT_EQ(rep.mission.stepsRun, 3u);
  EXPECT_EQ(rep.decision.aebFrames, 1u);
  EXPECT_EQ(rep.decision.falseAebFrames, 1u);
  EXPECT_EQ(rep.decision.laneChangeFrames, 1u);
  EXPECT_EQ(rep.decision.yieldingFrames, 1u);
  EXPECT_EQ(rep.decision.followingFrames, 1u);
  EXPECT_EQ(rep.precision.rejectedInvalidPrimitives, 6u);
  EXPECT_NE(rep.toJson().find("\"backend_id\":\"gaussianformer2_v15\""), std::string::npos);
  EXPECT_NE(rep.toMarkdownRow().find("| `unit` | `gaussianformer2_v15` |"), std::string::npos);

  tr.reset();
  EXPECT_EQ(tr.finalize("r", cfg, 0.0, 0.0, 0u, 0u, false).mission.stepsRun, 0u);
}

TEST_F(SpatialMetricsBenchmarkTest, FourPillarComparisonAcrossSpatialBackends) {
  auto runBench = [&](const char* label, const char* pipeVer,
                      const char* spMode) -> SpatialMetricsReport {
    SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
    cfg.pipelineVersion = pipeVer;
    cfg.spatialRepMode = spMode;
    WorldEngine w(cfg);
    CameraRigRenderer rig;
    rig.init(s_ctx, cfg, w);
    PerceptionPipeline pipe(cfg);
    pipe.init(s_ctx, rig);
    TrajectoryPlanner pl(cfg);
    GpuProfiler prof;
    prof.init(s_ctx, 64);

    constexpr int kWarm = 4;
    constexpr int kEval = 48;
    const float dt = 1.0f / cfg.controlHz;
    SpatialMetricsTracker tracker(kEval);
    testutil::PrAccum vehAcc{};
    std::vector<OBB> gt, reqV, bndV;
    PerceptionFrameOutput out{};
    PlannerCommand cmd{};

    for (int s = 0; s < kWarm; ++s) {
      rig.renderAllCameras(w, cfg, static_cast<float>(s) * dt, &prof);
      pipe.runFrame(s_ctx, rig, w, dt, true, out, &prof);
      pl.plan(w, out, cmd);
      w.stepAgents(dt);
      w.stepEgoAndPhysics(dt, cmd, {});
    }

    const long h0 = heapUsedBytes();
    for (int s = kWarm; s < kWarm + kEval; ++s) {
      const auto t0 = Clk::now();
      rig.renderAllCameras(w, cfg, static_cast<float>(s) * dt, &prof);
      pipe.runFrame(s_ctx, rig, w, dt, true, out, &prof);
      pl.plan(w, out, cmd);
      const double wallMs = Ms(Clk::now() - t0).count();

      const EgoState& e = w.ego();
      w.collectDynamicGroundTruthOBBs(gt);
      reqV.clear();
      bndV.clear();
      float minObsDist = 99.0f;
      const OBB eo = w.getEgoWorldOBB();
      for (const auto& g : gt) {
        const float d = std::hypot(g.cx - e.pos.x, g.cz - e.pos.z);
        if (g.semantic == SemanticClass::Vehicle && d <= 48.0f) {
          (d <= 42.0f ? reqV : bndV).push_back(g);
        }
        const float clr = std::hypot(std::max(0.f, std::abs(eo.cx - g.cx) - (eo.hx + g.hx)),
                                     std::max(0.f, std::abs(eo.cz - g.cz) - (eo.hz + g.hz)));
        minObsDist = std::min(minObsDist, clr);
      }
      testutil::accumulatePrCls(SemanticClass::Vehicle, out.detections3D,
                                reqV, bndV, 5.0f, 44.0f, vehAcc);
      tracker.recordFrame({&cfg, &w, &out, &cmd, wallMs, dt, minObsDist,
                           minObsDist < 12.0f});
      w.stepAgents(dt);
      w.stepEgoAndPhysics(dt, cmd, {});
    }
    const long allocBytes = std::max(0L, heapUsedBytes() - h0);
    double ap = 0.0, f1 = 0.0;
    testutil::summarizePrCurve(vehAcc, ap, f1);
    const uint64_t voxBytes =
      (pipe.occupancyFlow().voxelStateSSBO().handle() == VK_NULL_HANDLE)
        ? 0u : static_cast<uint64_t>(4u * pipe.occupancyFlow().voxelStateSSBO().size());
    const bool done = (tracker.finalize(label, cfg, ap, f1, voxBytes, 0u, false).mission.collisions == 0u);
    const SpatialMetricsReport rep = tracker.finalize(
      label, cfg, ap, f1, voxBytes, static_cast<uint64_t>(allocBytes), done);

    RecordProperty(std::string(label) + "_row", rep.toMarkdownRow());
    prof.destroy();
    pipe.destroy();
    rig.destroy();
    return rep;
  };

  const auto rV14 = runBench("v14_voxels_default", "v14", "auto");
  const auto rV15Leg = runBench("v15_legacy_hybrid", "v15", "legacy");
  const auto rV15Gf3d = runBench("v15_gf3d_hybrid", "v15", "gaussianformer3d");
  const auto rV15Pure = runBench("v15_pure_gauss_default", "v15", "auto");

  EXPECT_TRUE(rV14.mission.missionCompleted);
  EXPECT_TRUE(rV15Leg.mission.missionCompleted);
  EXPECT_TRUE(rV15Gf3d.mission.missionCompleted);
  EXPECT_TRUE(rV15Pure.mission.missionCompleted);
  EXPECT_EQ(rV14.perf.voxelBufferBytes, 4u * 60u * 40u * 8u * sizeof(Vec4));
  EXPECT_EQ(rV15Pure.perf.voxelBufferBytes, 0u);
  EXPECT_DOUBLE_EQ(rV15Pure.perf.meanOccFlowGpuMs, 0.0);
  EXPECT_DOUBLE_EQ(rV15Pure.perf.meanActiveVoxels, 0.0);
  EXPECT_GT(rV15Pure.precision.vehicleAp, 0.42);
  EXPECT_LT(rV15Pure.perf.meanGpuMs, rV15Leg.perf.meanGpuMs);
}

}  // namespace
}  // namespace cybercab::spatial
