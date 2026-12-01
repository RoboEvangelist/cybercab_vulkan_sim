#include "MetricsEvalHelpers.hpp"
#include "core/GpuProfiler.hpp"
#include "core/TraceLogger.hpp"
#include "perception/BackboneRTDETR.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/SoilDetector.hpp"
#include "perception/v15/GaussianWorldModel.hpp"
#include "perception/v15/RoadGaussianSoA.hpp"
#include "perception/v15/VirtualCameraRectifier.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"

#include <gtest/gtest.h>
#include <json/json.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace cybercab {
namespace {

using PerfOptimizationsGpuTest = testutil::SharedGpuMetricsTest;

std::vector<V15Gaussian3D> makeMixedGaussians(size_t totalCount, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> posXZ(-35.0f, 35.0f);
  std::uniform_real_distribution<float> posY(0.2f, 2.8f);
  std::uniform_real_distribution<float> scaleDist(0.15f, 2.2f);
  std::uniform_real_distribution<float> yawDist(-3.14f, 3.14f);
  std::uniform_real_distribution<float> velDist(-12.0f, 12.0f);
  std::uniform_real_distribution<float> opDist(0.02f, 0.96f);

  std::vector<V15Gaussian3D> out;
  out.reserve(totalCount);
  for (size_t i = 0; i < totalCount; ++i) {
    SemanticClass sem = SemanticClass::Static;
    if (i % 19u == 0u) {
      sem = SemanticClass::Vehicle;
    } else if (i % 31u == 0u) {
      sem = SemanticClass::Pedestrian;
    } else if (i % 7u == 0u) {
      sem = SemanticClass::SignalSign;
    }
    const bool isDyn = (sem == SemanticClass::Vehicle || sem == SemanticClass::Pedestrian) &&
                       (i % 2u == 0u);
    out.push_back(V15Gaussian3D{
      {posXZ(rng), posY(rng), posXZ(rng), opDist(rng)},
      {scaleDist(rng), (i % 41u == 0u) ? 0.08f : scaleDist(rng), scaleDist(rng),
       static_cast<float>(static_cast<int>(sem))},
      {velDist(rng), velDist(rng), yawDist(rng), isDyn ? 1.0f : 0.0f},
      {0.5f, 0.5f, 0.5f, 0.9f}});
  }
  return out;
}

TEST(PerfOptUnitTest, RoadGaussianSoAMatchesReferenceAcrossMixedAndFmeaInputs) {
  v15::RoadGaussianSoA soa;
  std::vector<V15Gaussian3D> empty;
  soa.packRoadBlocking(empty);
  EXPECT_TRUE(soa.empty());
  EXPECT_FLOAT_EQ(soa.queryOccupancyProb({0.0f, 0.65f, 0.0f}, 0.0f), 0.0f);

  std::vector<V15Gaussian3D> mixed = makeMixedGaussians(512u, 42u);
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  mixed[19].meanOpacity.x = nan;
  mixed[38].velYaw.z = inf;
  mixed[62].meanOpacity.w = nan;
  mixed[93].scaleSem.w = nan;

  soa.packRoadBlocking(mixed);
  EXPECT_FALSE(soa.overflowed());
  EXPECT_GT(soa.size(), 0u);
  EXPECT_LT(soa.size(), mixed.size());

  std::mt19937 qRng(1337u);
  std::uniform_real_distribution<float> qXZ(-40.0f, 40.0f);
  for (int q = 0; q < 200; ++q) {
    const Vec3 pt{qXZ(qRng), (q % 2 == 0) ? 0.65f : 0.70f, qXZ(qRng)};
    for (float t : {0.0f, 0.5f, 1.5f}) {
      const float ref =
        v15::GaussianWorldModel::queryOccupancyProb(mixed, pt, t, true);
      const float fast = soa.queryOccupancyProb(pt, t);
      EXPECT_NEAR(fast, ref, 1e-6f) << "q=" << q << " t=" << t;
    }
  }

  // Test overflow fallback (>1024 road-blocking primitives) preserves exact parity
  std::vector<V15Gaussian3D> large(1100u);
  for (size_t i = 0; i < large.size(); ++i) {
    large[i] = V15Gaussian3D{
      {static_cast<float>(i % 20u) * 0.5f, 0.7f, static_cast<float>(i / 20u) * 0.5f, 0.65f},
      {0.8f, 0.7f, 1.4f, static_cast<float>(static_cast<int>(SemanticClass::Vehicle))},
      {1.5f, 0.0f, 0.25f, 1.0f},
      {0.9f, 0.2f, 0.2f, 0.9f}};
  }
  soa.packRoadBlocking(large);
  EXPECT_TRUE(soa.overflowed());
  const Vec3 probe{2.0f, 0.7f, 3.0f};
  EXPECT_FLOAT_EQ(
    soa.queryOccupancyProb(probe, 0.4f),
    v15::GaussianWorldModel::queryOccupancyProb(large, probe, 0.4f, true));
}

TEST(PerfOptUnitTest, TraceLoggerFastSerializerProducesValidCompleteJson) {
  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.worldModelMode = "hjepa";
  EgoState ego{};
  ego.pos = {12.5f, 0.0f, -4.25f};
  ego.speed = 9.75f;
  ego.gear = 1;
  PlannerCommand cmd{};
  cmd.behaviorState = "CRUISING";
  cmd.rssSafeDist = 11.4f;
  cmd.minObstacleDist = 22.1f;

  PerceptionFrameOutput perc{};
  perc.forwardEpistemicSigma = 0.23f;
  perc.tracks.push_back(Track3D{7, SemanticClass::Vehicle, TrackState::Tracked,
                                {20.0f, 0.7f, -4.0f}, {8.0f, 0.0f, 0.0f},
                                {7.5f, 0.0f, 0.7f}, {0.96f, 0.72f, 2.18f},
                                1.57f, 0.91f, 0.45f, 5, 0.0f, false, 3u, 2});
  perc.gpuStageMs["1_cam_render"] = 0.25;
  perc.gpuStageMs["6_occ_flow"] = 0.55;
  perc.v15.active = true;
  perc.v15.sirenDetected = false;
  perc.v15.effectiveSpeedupX = 3.2f;
  perc.v15Gaussians.resize(3u);
  perc.v15RealityRgba.resize(16u);
  perc.gaussianFormer3D.active = true;
  perc.gaussianFormer3D.usedDeformableAttn = true;
  perc.gaussianFormer3D.gaussianCount = 3u;
  perc.worldModelSota.active = true;
  perc.worldModelSota.hierarchical = true;
  perc.worldModelSota.predSurprise = std::numeric_limits<float>::quiet_NaN();
  perc.worldModelSota.latentNorm = -0.0f;

  ContactEvent contact{};
  contact.occurred = true;
  contact.otherId = "veh_\"quote\"\\slash\nline";

  const std::string line = TraceLogger::formatFrameJson(
    42, 1.1666666f, cfg, ego, cmd, perc, contact);
  EXPECT_EQ(line.find("nan"), std::string::npos);
  EXPECT_EQ(line.find("NaN"), std::string::npos);
  EXPECT_EQ(line.find("-0,"), std::string::npos);

  Json::CharReaderBuilder rb;
  Json::Value root;
  std::string errs;
  std::istringstream iss(line);
  ASSERT_TRUE(Json::parseFromStream(rb, iss, &root, &errs)) << errs;
  EXPECT_EQ(root["step"].asInt(), 42);
  EXPECT_EQ(root["ego"]["behavior"].asString(), "CRUISING");
  EXPECT_EQ(root["soil"].size(), 8u);
  ASSERT_EQ(root["tracks"].size(), 1u);
  EXPECT_EQ(root["tracks"][0]["id"].asInt(), 7);
  EXPECT_DOUBLE_EQ(root["gpu_stage_ms"]["6_occ_flow"].asDouble(), 0.55);
  EXPECT_TRUE(root["v15"]["active"].asBool());
  EXPECT_TRUE(root["gaussianformer3d"]["active"].asBool());
  EXPECT_DOUBLE_EQ(root["world_model_sota"]["pred_surprise"].asDouble(), 0.0);
  EXPECT_EQ(root["sat_contact"].asBool(), true);
  EXPECT_EQ(root["sat_contact_other"].asString(), contact.otherId);

  const std::string tmpPath = "/tmp/cybercab_perf_opt_trace_test.jsonl";
  {
    TraceLogger logger;
    ASSERT_TRUE(logger.open(tmpPath));
    logger.logFrame(42, 1.1666666f, cfg, ego, cmd, perc, contact);
    logger.close();
  }
  std::ifstream ifs(tmpPath);
  std::string fileLine;
  ASSERT_TRUE(std::getline(ifs, fileLine));
  EXPECT_EQ(fileLine, line);
  std::filesystem::remove(tmpPath);
}

TEST(PerfOptUnitTest, VirtualCameraPopulateMatchesBuildViewSpecs) {
  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  const Mat4 rCal = Mat4::rotX(0.015f) * Mat4::rotZ(-0.01f);
  std::array<v15::VirtViewSpecGpu, v15::VirtualCameraRectifier::kNumViews> gpuA{};
  std::array<v15::VirtViewSpecGpu, v15::VirtualCameraRectifier::kNumViews> gpuB{};
  const auto built = v15::VirtualCameraRectifier::buildViewSpecs(
    cfg, kCybercabBinnedCamW, kCybercabBinnedCamH, rCal, &gpuA);
  std::array<v15::VirtualViewSpec, v15::VirtualCameraRectifier::kNumViews> pop{};
  v15::VirtualCameraRectifier::populateViewSpecs(
    cfg, kCybercabBinnedCamW, kCybercabBinnedCamH, rCal, pop, &gpuB);
  for (int v = 0; v < v15::VirtualCameraRectifier::kNumViews; ++v) {
    EXPECT_EQ(pop[v].srcCamIdx, built[v].srcCamIdx);
    EXPECT_EQ(pop[v].name, built[v].name);
    EXPECT_FLOAT_EQ(pop[v].intr.fx, built[v].intr.fx);
    EXPECT_FLOAT_EQ(gpuA[v].virtIntr.x, gpuB[v].virtIntr.x);
    EXPECT_FLOAT_EQ(gpuA[v].physIntr.y, gpuB[v].physIntr.y);
  }
}

TEST_F(PerfOptimizationsGpuTest, GpuProfilerReusesMapNodesAndPrunesStaleKeys) {
  GpuProfiler profiler;
  profiler.init(s_ctx, 16);
  VulkanBuffer a, b;
  a.create(s_ctx, 256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  b.create(s_ctx, 256, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

  StageTimingMap timings;
  const VkBufferCopy cpy{0, 0, 256};
  {
    VkCommandBuffer cmd = s_ctx.beginSingleTimeCommands();
    profiler.reset(cmd);
    profiler.beginStage(cmd, "stage_one");
    vkCmdCopyBuffer(cmd, a.handle(), b.handle(), 1, &cpy);
    profiler.endStage(cmd, "stage_one");
    profiler.beginStage(cmd, "stage_stale");
    vkCmdCopyBuffer(cmd, b.handle(), a.handle(), 1, &cpy);
    profiler.endStage(cmd, "stage_stale");
    s_ctx.endSingleTimeCommands(cmd);
  }
  profiler.resolveTimingsMs(timings);
  ASSERT_EQ(timings.count("stage_one"), 1u);
  ASSERT_EQ(timings.count("stage_stale"), 1u);
  const double* stableAddr = &timings.at("stage_one");

  {
    VkCommandBuffer cmd = s_ctx.beginSingleTimeCommands();
    profiler.reset(cmd);
    profiler.beginStage(cmd, "stage_one");
    vkCmdCopyBuffer(cmd, a.handle(), b.handle(), 1, &cpy);
    profiler.endStage(cmd, "stage_one");
    s_ctx.endSingleTimeCommands(cmd);
  }
  profiler.resolveTimingsMs(timings);
  EXPECT_EQ(timings.count("stage_one"), 1u);
  EXPECT_EQ(timings.count("stage_stale"), 0u);
  EXPECT_EQ(&timings.at("stage_one"), stableAddr);

  b.destroy();
  a.destroy();
  profiler.destroy();
}

TEST_F(PerfOptimizationsGpuTest, BackboneCompactHistoryComputesMotionAndResetsCleanly) {
  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = "v15";
  cfg.initialResMode = "cybercab_binned";
  WorldEngine world(cfg);
  CameraRigRenderer rig;
  rig.init(s_ctx, cfg, world);
  SoilDetector soil;
  soil.init(s_ctx, cfg, rig.cameraTensorSSBO());
  BackboneRTDETR detr;
  detr.init(s_ctx, cfg, rig.cameraTensorSSBO(), soil.patchSSBO());

  auto maxMotChannel = [&]() -> float {
    std::vector<Vec4> feat(static_cast<size_t>(8 * cfg.featWidth * cfg.featHeight * 4));
    detr.featS4SSBO().downloadVector(feat);
    float maxM = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(8 * cfg.featWidth * cfg.featHeight); ++i) {
      maxM = std::max(maxM, feat[i * 4u + 2u].z);
    }
    return maxM;
  };

  auto runStep = [&](float simTime) {
    rig.renderAllCameras(world, cfg, simTime);
    detr.updateHorizonFromRig(rig);
    VkCommandBuffer cmd = s_ctx.beginSingleTimeCommands();
    soil.recordDispatch(cmd, cfg, rig.camWidth(), rig.camHeight());
    detr.recordBackbone(cmd, rig.camWidth(), rig.camHeight());
    detr.copyCurrToPrevTensor(cmd);
    s_ctx.endSingleTimeCommands(cmd);
  };

  runStep(0.0f);
  EXPECT_FLOAT_EQ(maxMotChannel(), 0.0f);

  world.stepAgents(0.5f);
  runStep(0.5f);
  EXPECT_GT(maxMotChannel(), 0.005f);

  detr.resetHistory();
  runStep(0.55f);
  EXPECT_FLOAT_EQ(maxMotChannel(), 0.0f);

  detr.destroy();
  soil.destroy();
  rig.destroy();
}

TEST_F(PerfOptimizationsGpuTest, FusedCamerasAndBatch1MatchesSplitDispatch) {
  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = "v15";
  cfg.photonNoiseEnabled = false;
  WorldEngine wSplit(cfg), wFused(cfg);
  CameraRigRenderer rigSplit, rigFused;
  rigSplit.init(s_ctx, cfg, wSplit);
  rigFused.init(s_ctx, cfg, wFused);
  PerceptionPipeline pipeSplit(cfg), pipeFused(cfg);
  pipeSplit.init(s_ctx, rigSplit);
  pipeFused.init(s_ctx, rigFused);

  GpuProfiler profSplit, profFused;
  profSplit.init(s_ctx, 64);
  profFused.init(s_ctx, 64);

  const float dt = 1.0f / cfg.controlHz;
  PerceptionFrameOutput outSplit{}, outFused{};
  for (int s = 0; s < 3; ++s) {
    const float simT = static_cast<float>(s) * dt;
    rigSplit.renderAllCameras(wSplit, cfg, simT, &profSplit);
    pipeSplit.runFrame(s_ctx, rigSplit, wSplit, dt, true, outSplit, &profSplit);
    pipeFused.runCamerasAndFrame(s_ctx, rigFused, wFused, simT, dt, true,
                                 outFused, &profFused);
    wSplit.stepAgents(dt);
    wFused.stepAgents(dt);
  }

  EXPECT_EQ(outFused.detections3D.size(), outSplit.detections3D.size());
  EXPECT_EQ(outFused.tracks.size(), outSplit.tracks.size());
  EXPECT_EQ(outFused.activeVoxels.size(), outSplit.activeVoxels.size());
  EXPECT_EQ(outFused.gpuStageMs.size(), outSplit.gpuStageMs.size());
  EXPECT_NEAR(outFused.forwardEpistemicSigma, outSplit.forwardEpistemicSigma, 1e-5f);
  EXPECT_NEAR(outFused.v15.latentNovelty, outSplit.v15.latentNovelty, 1e-5f);

  profFused.destroy();
  profSplit.destroy();
  pipeFused.destroy();
  pipeSplit.destroy();
  rigFused.destroy();
  rigSplit.destroy();
}

} // namespace
} // namespace cybercab
