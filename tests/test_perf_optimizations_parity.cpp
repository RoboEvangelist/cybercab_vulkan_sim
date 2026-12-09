#include "MetricsEvalHelpers.hpp"
#include "app/VisualWorldInterpolator.hpp"
#include "app/VulkanViewer.hpp"
#include "core/GpuProfiler.hpp"
#include "core/TraceLogger.hpp"
#include "perception/BackboneRTDETR.hpp"
#include "perception/GaussianSpatialFilter.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/SoilDetector.hpp"
#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "perception/v15/AudioTokenizer.hpp"
#include "perception/v15/CalibSolver.hpp"
#include "perception/v15/GaussianWorldModel.hpp"
#include "perception/v15/LatentPredictor.hpp"
#include "perception/v15/PatchTokenizer.hpp"
#include "perception/v15/RoadGaussianSoA.hpp"
#include "perception/v15/StaticSpatialMemory.hpp"
#include "perception/v15/V15Pipeline.hpp"
#include "perception/v15/VirtualCameraRectifier.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"

#include <gtest/gtest.h>
#include <json/json.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <malloc.h>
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

long heapUsedBytes() {
  return static_cast<long>(::mallinfo2().uordblks);
}

void verifyValidDynamicMesh(const std::vector<SceneVertex>& verts,
                            const std::vector<uint32_t>& indices,
                            float normalUnitTol) {
  ASSERT_FALSE(verts.empty());
  ASSERT_FALSE(indices.empty());
  EXPECT_EQ(indices.size() % 3u, 0u);
  const float minNorm = 1.0f - normalUnitTol;
  const float maxNorm = 1.0f + normalUnitTol;
  for (size_t i = 0u; i < verts.size(); ++i) {
    const SceneVertex& v = verts[i];
    ASSERT_TRUE(std::isfinite(v.px) && std::isfinite(v.py) && std::isfinite(v.pz)) << i;
    ASSERT_TRUE(std::isfinite(v.nx) && std::isfinite(v.ny) && std::isfinite(v.nz)) << i;
    ASSERT_TRUE(std::isfinite(v.r) && std::isfinite(v.g) && std::isfinite(v.b)) << i;
    ASSERT_TRUE(std::isfinite(v.a) && std::isfinite(v.emissive)) << i;
    const float nMag = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
    ASSERT_GE(nMag, minNorm) << i;
    ASSERT_LE(nMag, maxNorm) << i;
  }
  const uint32_t vCount = static_cast<uint32_t>(verts.size());
  for (size_t i = 0u; i < indices.size(); ++i) {
    ASSERT_LT(indices[i], vCount) << i;
  }
}

void extractSeedsExactReference(const SimConfig& cfg,
                                const EgoState& ego,
                                const spatial::BevPillarHostView& view,
                                const std::vector<TrackPriorGpu>& tracks,
                                std::vector<ActiveVoxel>& outSeeds) {
  constexpr size_t kMaxPriorTracks = 64u;
  constexpr float kValidTrackFlagThresh = 0.5f;
  constexpr float kNearTrackPadM = 1.80f;
  constexpr float kSingleCamMaxHitCount = 1.55f;
  constexpr float kMinRayTrackRangeM = 1.2f;
  constexpr float kRayBleedBackOffsetM = 0.60f;
  constexpr float kRayConeBasePadM = 0.55f;
  constexpr float kRayConeSlope = 0.14f;
  constexpr float kHalfCell = 0.5f;
  constexpr float kEgoMinXM = -1.35f, kEgoMaxXM = 3.75f, kEgoHalfYM = 1.25f;
  constexpr float kMinMetaX = 0.12f;
  constexpr float kSmoothThree = 3.0f, kSmoothTwo = 2.0f;
  constexpr float kSignSeedYM = 1.45f, kOverhangSeedYM = 3.55f, kPedSeedYM = 0.90f;
  constexpr float kLowGroundSeedYM = 0.55f, kHighGroundSeedYM = 1.05f;
  constexpr float kMinElevPoleFeat = 0.085f, kMinElevPoleGroundResp = 0.06f;
  constexpr float kMinSignalLedFeat = 0.08f, kStrongSignalLedFeat = 0.10f;
  constexpr float kMinElevUpperResp = 0.15f, kMinSignPoleLateralAbsYM = 2.1f;
  constexpr float kRoadCorridorMaxAbsYM = 4.2f, kOverhangCorridorMaxAbsYM = 4.8f;
  constexpr float kMinStaticVehGroundResp = 0.12f;
  constexpr float kMinOffRoadStaticGroundResp = 0.14f, kMinOffRoadStaticConf = 0.60f;

  auto smoothstep = [&](float e0, float e1, float x) -> float {
    const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (kSmoothThree - kSmoothTwo * t);
  };

  outSeeds.clear();
  if (!view.isValid()) return;
  const float stepX = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(view.nx);
  const float stepY = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(view.ny);
  const float sinEgo = std::sin(ego.yaw);
  const float cosEgo = std::cos(ego.yaw);

  for (int iy = 0; iy < view.ny; ++iy) {
    const float egoY = cfg.bevMinY + (static_cast<float>(iy) + kHalfCell) * stepY;
    for (int ix = 0; ix < view.nx; ++ix) {
      const float egoX = cfg.bevMinX + (static_cast<float>(ix) + kHalfCell) * stepX;
      if (egoX > kEgoMinXM && egoX < kEgoMaxXM && std::abs(egoY) < kEgoHalfYM) continue;
      const size_t cell = static_cast<size_t>(iy) * static_cast<size_t>(view.nx) +
                          static_cast<size_t>(ix);
      const Vec4 meta = view.meta[cell];
      if (meta.x <= kMinMetaX) continue;
      const Vec4 f0 = view.feat[cell * 4u + 0u];
      const Vec4 f1 = view.feat[cell * 4u + 1u];
      const Vec4 f2 = view.feat[cell * 4u + 2u];
      const Vec4 zResp = view.pillarZ[cell];

      const float skyRoadDyn =
        clampf(1.0f - f2.x * 1.5f - f1.w * 0.35f - f2.y * 0.65f, 0.15f, 1.0f);
      const float fSig = std::max(f1.z, f2.w);
      const bool isSigPillar =
        (f2.w > 0.08f && fSig >= f1.x * 0.70f && fSig >= f1.y * 1.15f && f1.y < 0.08f);
      const float skyRoadMask = isSigPillar
        ? std::max(skyRoadDyn, clampf(0.50f + fSig * 0.85f, 0.50f, 1.0f))
        : skyRoadDyn;
      const float structMask = std::max({
        smoothstep(0.008f, 0.035f, f0.z + f2.z * 0.5f),
        smoothstep(0.32f, 0.58f, f1.x) * 0.92f,
        smoothstep(0.08f, 0.22f, f2.w) * 0.95f});

      bool rayBleed = false;
      bool nearTrack = false;
      const size_t nTr = std::min<size_t>(tracks.size(), kMaxPriorTracks);
      for (size_t t = 0u; t < nTr; ++t) {
        const auto& tr = tracks[t];
        const int trSem = static_cast<int>(std::lround(tr.sizeMeta.z));
        if (tr.yawValid.w < kValidTrackFlagThresh ||
            trSem == static_cast<int>(SemanticClass::SignalSign)) {
          continue;
        }
        const float trRad = std::max(tr.sizeMeta.x, tr.sizeMeta.y);
        if (std::hypot(egoX - tr.posVel.x, egoY - tr.posVel.y) <= trRad + kNearTrackPadM) {
          nearTrack = true;
        }
        if (meta.z < kSingleCamMaxHitCount && !rayBleed) {
          const Vec2 cam = physicalHousingOriginIso(tr.posVel.y);
          const float vxT = tr.posVel.x - cam.x;
          const float vyT = tr.posVel.y - cam.y;
          const float rTr = std::hypot(vxT, vyT);
          const float vxP = egoX - cam.x;
          const float vyP = egoY - cam.y;
          const float rP = std::hypot(vxP, vyP);
          if (rTr > kMinRayTrackRangeM && rP > rTr + trRad + kRayBleedBackOffsetM) {
            const float dx = vxT / rTr;
            const float dy = vyT / rTr;
            const float along = vxP * dx + vyP * dy;
            const float perp = std::abs(vxP * dy - vyP * dx);
            const float coneHalf = trRad + kRayConeBasePadM + kRayConeSlope * (rP - rTr);
            if (along > rTr && perp <= coneHalf) {
              rayBleed = true;
            }
          }
        }
      }

      const float bleedMul = rayBleed ? 0.0f : 1.0f;
      const float baseTerm =
        f1.x * 0.85f + f1.y * 1.15f + std::max(f1.z * 0.70f, f2.w * 1.45f);
      const float gain = skyRoadMask * structMask * meta.x * bleedMul;
      const float wx = ego.pos.x + egoX * sinEgo + egoY * cosEgo;
      const float wz = ego.pos.z + egoX * cosEgo - egoY * sinEgo;
      const float sigma = std::sqrt(std::max(0.0f, meta.y));
      const float zGround = std::max(zResp.x, zResp.y * 0.90f);
      const float seedY = (zResp.x >= zResp.y) ? kLowGroundSeedYM : kHighGroundSeedYM;
      const bool isElevSign =
        (fSig > f1.x && fSig >= f1.y &&
         ((f2.w > kMinElevPoleFeat && zResp.x > kMinElevPoleGroundResp) ||
          (f1.z > kMinSignalLedFeat && std::max(zResp.z, zResp.w) > kMinElevUpperResp)));
      const float groundGate = isElevSign
        ? smoothstep(0.03f, 0.12f, zResp.x)
        : smoothstep(0.04f, 0.18f, zResp.x);
      const float zForGround =
        isElevSign ? std::max({zGround, zResp.z, zResp.w}) : zGround;
      const float occGround = clampf((zForGround * 1.25f + baseTerm) * gain * groundGate, 0.0f, 1.0f);
      const bool sigCol = (fSig > f1.x && fSig >= f1.y && f2.w > 0.12f);
      const float occGate = sigCol ? cfg.occThreshold : std::max(cfg.occThreshold, 0.46f);
      if (occGround > occGate && (zForGround > 0.15f || (sigCol && zForGround > 0.09f))) {
        const float conf = clampf(occGround * 1.15f, 0.35f, 0.95f);
        const bool tallVeh =
          (f1.x > 0.14f && (zResp.w > 0.16f || zResp.z > 0.22f)) ||
          (f1.x > 0.22f && zResp.y > 0.20f);
        if (f1.y > f1.x * 1.08f + 0.02f && f1.y > fSig && !tallVeh) {
          if (!nearTrack) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + kPedSeedYM, wx, wz,
                                SemanticClass::Pedestrian, conf, 0.0f, 0.0f, sigma});
          }
        } else if (isElevSign) {
          if (!nearTrack &&
              (f1.z > kStrongSignalLedFeat ||
               (std::abs(egoY) >= kMinSignPoleLateralAbsYM && zResp.x > kMinElevPoleGroundResp))) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + kSignSeedYM, wx, wz,
                                SemanticClass::SignalSign, conf, 0.0f, 0.0f, sigma});
          }
        } else if (f1.x > 0.25f) {
          if (!nearTrack && egoX > 0.0f && std::abs(egoY) < kRoadCorridorMaxAbsYM &&
              zResp.x > kMinStaticVehGroundResp) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + seedY, wx, wz,
                                SemanticClass::Static, conf, 0.0f, 0.0f, sigma});
          }
        } else {
          const bool offRoad = (egoX < 0.0f || std::abs(egoY) >= kRoadCorridorMaxAbsYM);
          if (!offRoad || (!nearTrack && zResp.x > kMinOffRoadStaticGroundResp &&
                           conf >= kMinOffRoadStaticConf)) {
            outSeeds.push_back({egoX, egoY, ego.pos.y + seedY, wx, wz,
                                SemanticClass::Static, conf, 0.0f, 0.0f, sigma});
          }
        }
      }
      const float zHi = zResp.w * 0.70f;
      const float gateHi = isSigPillar ? smoothstep(0.02f, 0.10f, zResp.x) : 1.0f;
      const float occHi = clampf((zHi * 1.25f + baseTerm) * gain * gateHi, 0.0f, 1.0f);
      if (egoX > 0.0f && std::abs(egoY) < kOverhangCorridorMaxAbsYM &&
          occHi > std::max(cfg.occThreshold, 0.46f) && zHi > 0.15f &&
          zResp.w > zResp.x * 1.4f && f1.x < 0.25f) {
        outSeeds.push_back({egoX, egoY, ego.pos.y + kOverhangSeedYM, wx, wz,
                            SemanticClass::Overhang, clampf(occHi * 1.15f, 0.35f, 0.95f),
                            0.0f, 0.0f, sigma});
      }
    }
  }
}

void buildSupportMaskExactReference(const SimConfig& cfg, int nx, int ny, const EgoState& ego,
                                    const std::vector<ActiveVoxel>& voxels,
                                    const std::vector<ActiveVoxel>* shadowVoxels,
                                    const std::vector<Track3D>& tracks,
                                    const ForegroundSignConeFilter& signFilter,
                                    BevSupportMask& outMask) {
  constexpr float kHalfCell = 0.5f;
  constexpr float kInvRangeEps = 1e-4f;
  outMask.clear();
  const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(nx);
  const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(ny);
  for (const auto& v : voxels) {
    if ((v.sem != SemanticClass::Static && v.sem != SemanticClass::SignalSign) ||
        !std::isfinite(v.confidence) || !std::isfinite(v.wy) ||
        v.wy > BevSupportMask::kMaxSupportVoxelYM ||
        v.confidence < BevSupportMask::kMinSupportVoxelConf ||
        signFilter.isRadialSignBleed(v) ||
        !std::isfinite(v.egoX) || !std::isfinite(v.egoY)) {
      continue;
    }
    const int ix = static_cast<int>(std::floor((v.egoX - cfg.bevMinX) / cellDx));
    const int iy = static_cast<int>(std::floor((v.egoY - cfg.bevMinY) / cellDy));
    outMask.markCell(ix, iy, nx, ny, 0);
  }
  if (shadowVoxels) {
    for (const auto& s : *shadowVoxels) {
      if (!std::isfinite(s.egoX) || !std::isfinite(s.egoY)) continue;
      if (std::hypot(s.egoX, s.egoY) > BevSupportMask::kMaxShadowRangeM) continue;
      const int ix = static_cast<int>(std::floor((s.egoX - cfg.bevMinX) / cellDx));
      const int iy = static_cast<int>(std::floor((s.egoY - cfg.bevMinY) / cellDy));
      outMask.markCell(ix, iy, nx, ny, 0);
    }
  }
  const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
  for (const auto& tr : tracks) {
    if (!isConfirmedVehicleTrack(tr)) continue;
    const Vec3 tIso = isoFromWorld.transformPoint(tr.worldPos);
    const float trRad = std::max(
      BevSupportMask::kMinTrackRadiusM, std::max(tr.halfExtents.x, tr.halfExtents.z));
    const Vec2 cam = physicalHousingOriginIso(tIso.y);
    const float vTrX = tIso.x - cam.x;
    const float vTrY = tIso.y - cam.y;
    const float rTr = std::hypot(vTrX, vTrY);
    const float invRTr = (rTr > kInvRangeEps) ? (1.0f / rTr) : 0.0f;
    const float dirX = vTrX * invRTr;
    const float dirY = vTrY * invRTr;
    for (int iy = 0; iy < ny; ++iy) {
      const float yIso = cfg.bevMinY + (static_cast<float>(iy) + kHalfCell) * cellDy;
      for (int ix = 0; ix < nx; ++ix) {
        const float xIso = cfg.bevMinX + (static_cast<float>(ix) + kHalfCell) * cellDx;
        if (rTr > BevSupportMask::kMinOcclusionTrackRangeM) {
          const float vCellX = xIso - cam.x;
          const float vCellY = yIso - cam.y;
          const float rCell = std::hypot(vCellX, vCellY);
          const float along = vCellX * dirX + vCellY * dirY;
          const float perp = std::abs(vCellX * dirY - vCellY * dirX);
          const float tailDist = rCell - rTr;
          const float coneHalf =
            trRad + BevSupportMask::kOccConeBasePadM +
            BevSupportMask::kOccConeSlope * std::max(0.0f, tailDist);
          if (rCell > rTr + trRad && tailDist <= BevSupportMask::kMaxOccTailDistM &&
              along > rTr + trRad && perp <= coneHalf) {
            outMask.markCell(ix, iy, nx, ny, 0);
          }
        }
      }
    }
  }
}

TEST(PerfOptUnitTest, PrebakedDynamicWorldAndCybercabMeshesValidAndZeroAlloc) {
  constexpr float kNormalUnitTol = 1e-4f;
  constexpr size_t kVertReserveCap = 32768u;
  constexpr size_t kIdxReserveCap = 65536u;
  constexpr float kRevBrakeSpeedMs = 0.0f;
  constexpr float kRevBrakeAccelMs2 = -5.0f;
  constexpr float kSteerTestRad = 0.25f;
  constexpr float kSpinTestRad = 1.4f;
  constexpr float kEgoShiftXM = 4.5f;
  constexpr float kVehShiftZM = 3.2f;
  constexpr float kPedShiftXM = -2.0f;
  constexpr float kShiftEpsM = 1e-4f;
  constexpr size_t kBenchIters = 24u;
  constexpr float kObsPosX = 12.0f, kObsPosZ = 40.0f;
  constexpr float kObsHalfExt = 0.6f;

  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);

  UnknownObstacleSpec obsWithStripe{};
  obsWithStripe.id = "OBS_STRIPE";
  obsWithStripe.cx = kObsPosX;
  obsWithStripe.cz = kObsPosZ;
  obsWithStripe.hx = kObsHalfExt;
  obsWithStripe.hz = kObsHalfExt;
  obsWithStripe.hazardStripe = true;
  world.addUnknownRoadObstacle(obsWithStripe);

  UnknownObstacleSpec obsPlain = obsWithStripe;
  obsPlain.id = "OBS_PLAIN";
  obsPlain.cx = kObsPosX + kEgoShiftXM;
  obsPlain.hazardStripe = false;
  world.addUnknownRoadObstacle(obsPlain);

  std::vector<SceneVertex> verts;
  std::vector<uint32_t> indices;
  verts.reserve(kVertReserveCap);
  indices.reserve(kIdxReserveCap);

  // Full dynamic scene with Ego, trucks/SUVs/sedans, unknown obstacles, and pedestrians.
  world.setSplitSignalPhase(SignalPhase::Red, SignalPhase::Green);
  world.appendDynamicGeometry(verts, indices, false, true);
  verifyValidDynamicMesh(verts, indices, kNormalUnitTol);
  const size_t fullVertCount = verts.size();
  const size_t fullIdxCount = indices.size();

  // Reverse + AEB + steered wheels branches in appendCybercabVehicleMesh.
  world.mutableEgo().gear = -1;
  world.mutableEgo().aebActive = true;
  world.mutableEgo().speed = kRevBrakeSpeedMs;
  world.mutableEgo().accel = kRevBrakeAccelMs2;
  world.mutableEgo().steerAngle = kSteerTestRad;
  world.mutableEgo().wheelSpin = kSpinTestRad;
  verts.clear();
  indices.clear();
  world.appendDynamicGeometry(verts, indices, false, true);
  verifyValidDynamicMesh(verts, indices, kNormalUnitTol);
  EXPECT_GT(verts.size(), fullVertCount);
  EXPECT_GT(indices.size(), fullIdxCount);

  // FSD wire mode + includeEgo = false check.
  verts.clear();
  indices.clear();
  world.appendDynamicGeometry(verts, indices, true, true);
  verifyValidDynamicMesh(verts, indices, kNormalUnitTol);
  EXPECT_LT(verts.size(), fullVertCount);

  verts.clear();
  indices.clear();
  world.appendDynamicGeometry(verts, indices, false, false);
  verifyValidDynamicMesh(verts, indices, kNormalUnitTol);
  EXPECT_LT(verts.size(), fullVertCount);

  // VisualWorldPoseView shifts centroids cleanly without mutating authoritative WorldEngine.
  const EgoState origEgo = world.ego();
  std::vector<VisualVehiclePose> vPoses(world.vehicles().size());
  for (size_t i = 0u; i < world.vehicles().size(); ++i) {
    vPoses[i] = {world.vehicles()[i].pos + Vec3{0.0f, 0.0f, kVehShiftZM},
                 world.vehicles()[i].yaw};
  }
  std::vector<VisualPedestrianPose> pPoses(world.pedestrians().size());
  for (size_t i = 0u; i < world.pedestrians().size(); ++i) {
    const auto& p = world.pedestrians()[i];
    pPoses[i] = {p.x + kPedShiftXM, p.z, p.yaw, p.legAngle, p.armAngle};
  }
  EgoState visEgo = origEgo;
  visEgo.pos.x += kEgoShiftXM;
  const VisualWorldPoseView poseView{
    &visEgo, vPoses.data(), vPoses.size(), pPoses.data(), pPoses.size()};

  verts.clear();
  indices.clear();
  world.appendDynamicGeometry(verts, indices, false, true);
  double baseMeanX = 0.0;
  for (const auto& v : verts) baseMeanX += v.px;
  baseMeanX /= static_cast<double>(verts.size());

  verts.clear();
  indices.clear();
  world.appendDynamicGeometry(verts, indices, false, true, &poseView);
  verifyValidDynamicMesh(verts, indices, kNormalUnitTol);
  double visMeanX = 0.0;
  for (const auto& v : verts) visMeanX += v.px;
  visMeanX /= static_cast<double>(verts.size());
  EXPECT_GT(std::abs(visMeanX - baseMeanX), kShiftEpsM);
  EXPECT_FLOAT_EQ(world.ego().pos.x, origEgo.pos.x);

  // Warmup + strict zero-heap-allocation verification on steady-state rebuilds.
  for (size_t i = 0u; i < kBenchIters; ++i) {
    verts.clear();
    indices.clear();
    world.appendDynamicGeometry(verts, indices, false, true, &poseView);
  }
  const long memBefore = heapUsedBytes();
  for (size_t i = 0u; i < kBenchIters; ++i) {
    verts.clear();
    indices.clear();
    world.appendDynamicGeometry(verts, indices, false, true, &poseView);
  }
  const long memAfter = heapUsedBytes();
  EXPECT_EQ(memAfter - memBefore, 0L);
}

TEST(PerfOptUnitTest, VisualWorldInterpolatorSubstepsWrapAngleAndTeleportFmeaZeroAlloc) {
  constexpr float kSubDt = 1.0f / 36.0f;
  constexpr float kAlphaZero = 0.0f;
  constexpr float kAlphaQuarter = 0.25f;
  constexpr float kAlphaHalf = 0.5f;
  constexpr float kAlphaOne = 1.0f;
  constexpr float kNegAlpha = -0.5f;
  constexpr float kOverAlpha = 2.5f;
  constexpr float kPoseTolM = 1e-4f;
  constexpr float kWrapPrevYawRad = 3.10f;
  constexpr float kWrapCurrYawRad = -3.10f;
  constexpr float kWrapTolRad = 0.05f;
  constexpr float kMoveX1 = 1.20f;
  constexpr float kMoveZ1 = 0.80f;
  constexpr size_t kZeroAllocIters = 64u;

  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);
  VisualWorldInterpolator interp;

  EXPECT_FALSE(interp.hasPreviousSnapshot());
  const VisualWorldPoseView cold = interp.interpolate(world, kAlphaHalf);
  ASSERT_NE(cold.ego, nullptr);
  EXPECT_NEAR(cold.ego->pos.x, world.ego().pos.x, kPoseTolM);
  EXPECT_EQ(cold.vehicleCount, world.vehicles().size());
  EXPECT_EQ(cold.pedestrianCount, world.pedestrians().size());

  // Capture prev snapshot, advance authoritative actors modestly, verify linear & wrapAngle substeps.
  interp.captureBeforeStep(world);
  EXPECT_TRUE(interp.hasPreviousSnapshot());
  const Vec3 prevEgoPos = world.ego().pos;
  const Vec3 prevVeh0Pos = world.vehicles()[0].pos;
  const float prevPed0X = world.pedestrians()[0].x;
  world.mutableEgo().pos.x += kMoveX1;
  world.mutableEgo().pos.z += kMoveZ1;
  world.mutableVehicles()[0].pos.x += kMoveX1;
  world.mutablePedestrians()[0].x += kMoveX1;

  const VisualWorldPoseView v0 = interp.interpolate(world, kAlphaZero);
  EXPECT_NEAR(v0.ego->pos.x, prevEgoPos.x, kPoseTolM);
  EXPECT_NEAR(v0.vehicles[0].pos.x, prevVeh0Pos.x, kPoseTolM);
  EXPECT_NEAR(v0.pedestrians[0].x, prevPed0X, kPoseTolM);

  const VisualWorldPoseView v25 = interp.interpolate(world, kAlphaQuarter);
  EXPECT_NEAR(v25.ego->pos.x, prevEgoPos.x + kAlphaQuarter * kMoveX1, kPoseTolM);
  EXPECT_NEAR(v25.ego->pos.z, prevEgoPos.z + kAlphaQuarter * kMoveZ1, kPoseTolM);
  EXPECT_NEAR(v25.vehicles[0].pos.x, prevVeh0Pos.x + kAlphaQuarter * kMoveX1, kPoseTolM);
  EXPECT_NEAR(v25.pedestrians[0].x, prevPed0X + kAlphaQuarter * kMoveX1, kPoseTolM);

  // Shortest-arc wrap across +-pi: +3.10 -> -3.10 must cross +-pi, not 0!
  world.mutableEgo().yaw = kWrapPrevYawRad;
  interp.captureBeforeStep(world);
  world.mutableEgo().yaw = kWrapCurrYawRad;
  const VisualWorldPoseView vWrap = interp.interpolate(world, kAlphaHalf);
  EXPECT_NEAR(std::abs(vWrap.ego->yaw), kPi, kWrapTolRad);

  // Non-finite and out-of-range alpha guards must stay finite and clamped.
  const float nanA = std::numeric_limits<float>::quiet_NaN();
  const float infA = std::numeric_limits<float>::infinity();
  EXPECT_NEAR(interp.interpolate(world, nanA).ego->pos.x, world.ego().pos.x, kPoseTolM);
  EXPECT_NEAR(interp.interpolate(world, infA).ego->pos.x, world.ego().pos.x, kPoseTolM);
  EXPECT_NEAR(interp.interpolate(world, kOverAlpha).ego->pos.x, world.ego().pos.x, kPoseTolM);
  EXPECT_TRUE(std::isfinite(interp.interpolate(world, kNegAlpha).ego->yaw));

  // Scenario teleport FMEA: >6m jump must snap rather than interpolating across scene.
  interp.captureBeforeStep(world);
  world.triggerJaywalkerCutIn();
  world.triggerLeadHardBrake();
  const VisualWorldPoseView vTele = interp.interpolate(world, kAlphaHalf);
  EXPECT_NEAR(vTele.pedestrians[7].x, world.pedestrians()[7].x, kPoseTolM);
  EXPECT_NEAR(vTele.pedestrians[7].z, world.pedestrians()[7].z, kPoseTolM);
  EXPECT_NEAR(vTele.vehicles[1].pos.x, world.vehicles()[1].pos.x, kPoseTolM);
  EXPECT_NEAR(vTele.vehicles[1].pos.z, world.vehicles()[1].pos.z, kPoseTolM);

  interp.reset();
  EXPECT_FALSE(interp.hasPreviousSnapshot());
  EXPECT_NEAR(interp.interpolate(world, kAlphaZero).ego->pos.x, world.ego().pos.x, kPoseTolM);

  // Zero-allocation check across 64 steady-state cycles (even with long behaviorState string).
  world.mutableEgo().behaviorState = "YIELDING_PEDESTRIAN_LONG_STATE_STRING";
  interp.captureBeforeStep(world);
  world.stepAgents(kSubDt);
  (void)interp.interpolate(world, kAlphaHalf);
  const long memBefore = heapUsedBytes();
  for (size_t i = 0u; i < kZeroAllocIters; ++i) {
    interp.captureBeforeStep(world);
    world.stepAgents(kSubDt);
    const VisualWorldPoseView pv = interp.interpolate(world, kAlphaOne);
    ASSERT_NE(pv.ego, nullptr);
  }
  const long memAfter = heapUsedBytes();
  EXPECT_EQ(memAfter - memBefore, 0L);
}

TEST(PerfOptUnitTest, BevPillarExtractorAndSupportMaskFastPathsMatchExactReference) {
  constexpr int kNx = 60;
  constexpr int kNy = 40;
  constexpr size_t kCells = static_cast<size_t>(kNx * kNy);
  constexpr uint32_t kSeed = 9001u;
  constexpr size_t kPriorCount = 24u;
  constexpr size_t kReserveSeeds = 2048u;
  constexpr float kExactTol = 1e-6f;
  constexpr int kActiveTrackCount = 8;
  constexpr int kShadowStride = 7;

  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);
  const EgoState& ego = world.ego();

  std::mt19937 rng(kSeed);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::uniform_real_distribution<float> uIsoX(-25.0f, 45.0f);
  std::uniform_real_distribution<float> uIsoY(-22.0f, 22.0f);

  std::vector<Vec4> feat(kCells * 4u);
  std::vector<Vec4> meta(kCells);
  std::vector<Vec4> pillarZ(kCells);
  for (size_t c = 0u; c < kCells; ++c) {
    feat[c * 4u + 0u] = {u01(rng), u01(rng), u01(rng) * 0.2f, u01(rng) * 0.1f};
    feat[c * 4u + 1u] = {u01(rng) * 0.9f, u01(rng) * 0.8f, u01(rng) * 0.35f, u01(rng) * 0.3f};
    feat[c * 4u + 2u] = {u01(rng) * 0.2f, u01(rng) * 0.2f, u01(rng) * 0.2f, u01(rng) * 0.35f};
    feat[c * 4u + 3u] = {};
    const float hitCnt = (c % 3u == 0u) ? 1.0f : 3.0f;
    meta[c] = {(c % 11u == 0u) ? 0.05f : (0.25f + u01(rng) * 0.75f), u01(rng) * 0.4f, hitCnt, 0.0f};
    pillarZ[c] = {u01(rng) * 0.8f, u01(rng) * 0.7f, u01(rng) * 0.6f, u01(rng) * 0.6f};
  }
  const spatial::BevPillarHostView hostView{feat.data(), meta.data(), pillarZ.data(), kNx, kNy};

  std::vector<TrackPriorGpu> priors(kPriorCount);
  for (size_t t = 0u; t < kPriorCount; ++t) {
    const SemanticClass sem = (t % 4u == 0u) ? SemanticClass::SignalSign
                            : (t % 3u == 0u) ? SemanticClass::Pedestrian
                                             : SemanticClass::Vehicle;
    const float validF = (t % 5u == 0u) ? 0.0f : 1.0f;
    priors[t].posVel = {uIsoX(rng), uIsoY(rng), 0.0f, 0.0f};
    priors[t].sizeMeta = {0.9f + u01(rng) * 0.5f, 1.5f + u01(rng) * 1.0f,
                          static_cast<float>(static_cast<int>(sem)), 0.0f};
    priors[t].yawValid = {0.0f, 0.0f, 0.0f, validF};
  }

  std::vector<ActiveVoxel> fastSeeds, refSeeds;
  fastSeeds.reserve(kReserveSeeds);
  refSeeds.reserve(kReserveSeeds);
  spatial::BevPillarSeedExtractor::extract(cfg, ego, hostView, priors, fastSeeds);
  extractSeedsExactReference(cfg, ego, hostView, priors, refSeeds);

  ASSERT_EQ(fastSeeds.size(), refSeeds.size());
  EXPECT_GT(fastSeeds.size(), 0u);
  for (size_t i = 0u; i < fastSeeds.size(); ++i) {
    EXPECT_EQ(fastSeeds[i].sem, refSeeds[i].sem) << i;
    EXPECT_FLOAT_EQ(fastSeeds[i].egoX, refSeeds[i].egoX) << i;
    EXPECT_FLOAT_EQ(fastSeeds[i].egoY, refSeeds[i].egoY) << i;
    EXPECT_NEAR(fastSeeds[i].confidence, refSeeds[i].confidence, kExactTol) << i;
  }

  // Zero-alloc check for steady-state BevPillarSeedExtractor::extract.
  const long memSeed0 = heapUsedBytes();
  spatial::BevPillarSeedExtractor::extract(cfg, ego, hostView, priors, fastSeeds);
  const long memSeed1 = heapUsedBytes();
  EXPECT_EQ(memSeed1 - memSeed0, 0L);

  // Now verify BevSupportMask fast AABB path is bit-for-bit identical across all 2,400 cells.
  std::vector<ActiveVoxel> shadows;
  for (size_t i = 0u; i < fastSeeds.size(); i += static_cast<size_t>(kShadowStride)) {
    shadows.push_back(fastSeeds[i]);
  }
  const float nanV = std::numeric_limits<float>::quiet_NaN();
  shadows.push_back({nanV, 0.0f, 0.5f, 0.0f, 0.0f, SemanticClass::OccShadow, 0.5f, 0.0f, 0.0f, 0.1f});

  const Mat4 worldFromIso = BEVFormer::worldFromIsoEgo(ego);
  std::vector<Track3D> trkList;
  for (int i = 0; i < kActiveTrackCount; ++i) {
    Track3D tr{};
    tr.trackId = i + 1;
    tr.semantic = SemanticClass::Vehicle;
    tr.state = (i == 0) ? TrackState::Lost : TrackState::Tracked;
    const float ix = (i == 1) ? 0.5f : (8.0f + u01(rng) * 24.0f);
    const float iy = uIsoY(rng) * 0.8f;
    tr.worldPos = worldFromIso.transformPoint({ix, iy, 0.8f});
    tr.halfExtents = {1.0f, 0.8f, 2.2f};
    trkList.push_back(tr);
  }

  ForegroundSignConeFilter signFilter;
  signFilter.build(fastSeeds);
  BevSupportMask fastMask, refMask;
  fastMask.buildFromVoxelsShadowsAndTracks(cfg, kNx, kNy, ego, fastSeeds, &shadows, trkList, signFilter);
  buildSupportMaskExactReference(cfg, kNx, kNy, ego, fastSeeds, &shadows, trkList, signFilter, refMask);

  const long memMask0 = heapUsedBytes();
  fastMask.buildFromVoxelsShadowsAndTracks(cfg, kNx, kNy, ego, fastSeeds, &shadows, trkList, signFilter);
  const long memMask1 = heapUsedBytes();
  EXPECT_EQ(memMask1 - memMask0, 0L);

  for (int iy = 0; iy < kNy; ++iy) {
    for (int ix = 0; ix < kNx; ++ix) {
      EXPECT_EQ(fastMask.hasSupport(ix, iy, kNx, kNy),
                refMask.hasSupport(ix, iy, kNx, kNy))
          << "ix=" << ix << " iy=" << iy;
    }
  }
}

TEST(PerfOptUnitTest, AudioTokenizerWindowedGoertzelAndCalibSolverSkipFallbackParity) {
  constexpr float kMaxQuietConf = 0.25f;
  constexpr float kMinSirenConf = 0.50f;
  constexpr float kMaxBearingErrRad = 0.25f;
  constexpr uint32_t kWarmupFrameIdx = 2u;
  constexpr size_t kAudioLoopCount = 8u;
  constexpr int kCamW = 320;
  constexpr int kCamH = 240;
  constexpr float kObsSumMag = 1.5f;
  constexpr float kObsCoher = 0.95f;
  constexpr float kChainStepPx = 12.0f;
  constexpr int kChainNodeCount = 6;
  constexpr size_t kCalibEqReserve = 32u;

  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);

  // Ambient noise only -> no false siren detection, zero heap allocs.
  const v15::AudioToken warmQuiet = v15::AudioTokenizer::stepFromWorld(world, 0u);
  EXPECT_FALSE(warmQuiet.sirenDetected);
  EXPECT_LT(warmQuiet.confidence, kMaxQuietConf);

  // Activate approaching emergency siren -> strong detection, closing Doppler, forward bearing.
  world.triggerEmergencySiren();
  const v15::AudioToken warmSiren =
    v15::AudioTokenizer::stepFromWorld(world, kWarmupFrameIdx);
  EXPECT_TRUE(warmSiren.sirenDetected);
  EXPECT_GT(warmSiren.confidence, kMinSirenConf);
  EXPECT_GT(warmSiren.dopplerShiftHz, 0.0f);
  const Vec3 toSiren = world.siren().pos - world.ego().pos;
  const Vec3 egoLocalSiren =
    WorldEngine::egoWorldMatrixFor(world.ego()).inverseRigid().transformVector(toSiren);
  const float expectedBearing = std::atan2(egoLocalSiren.x, egoLocalSiren.z);
  EXPECT_NEAR(wrapAngle(warmSiren.bearingVehRad - expectedBearing), 0.0f, kMaxBearingErrRad);

  const long memAudio0 = heapUsedBytes();
  for (size_t i = 0u; i < kAudioLoopCount; ++i) {
    const v15::AudioToken t =
      v15::AudioTokenizer::stepFromWorld(world, static_cast<uint32_t>(i));
    EXPECT_TRUE(t.sirenDetected);
  }
  const long memAudio1 = heapUsedBytes();
  EXPECT_EQ(memAudio1 - memAudio0, 0L);

  // CalibSolver::extractEdgeNormals: skip tile fallback vs enabled fallback parity + zero alloc.
  const auto& cam0 = cfg.cameras.at(0);
  const auto intr0 = cam0.intrinsics(kCamW, kCamH);
  std::vector<v15::CalibRayObs> obsChain;
  for (int i = 0; i < kChainNodeCount; ++i) {
    obsChain.push_back({0, intr0.cx, intr0.cy * 0.4f + static_cast<float>(i) * kChainStepPx,
                        kObsSumMag, 0.0f, kObsSumMag, kObsCoher});
  }
  v15::calib::EdgeNormalWorkspace ws;
  ws.reserve(static_cast<int>(cfg.cameras.size()), obsChain.size());
  std::vector<Vec4> eqNoFallback, eqWithFallback;
  eqNoFallback.reserve(kCalibEqReserve);
  eqWithFallback.reserve(kCalibEqReserve);

  v15::calib::extractEdgeNormals(cfg, kCamW, kCamH, obsChain, 0.0f, 0.0f, ws, eqNoFallback, false);
  EXPECT_TRUE(ws.tilePlanes.empty());
  const size_t chainCount = eqNoFallback.size();
  EXPECT_GT(chainCount, 0u);

  const long memCalib0 = heapUsedBytes();
  v15::calib::extractEdgeNormals(cfg, kCamW, kCamH, obsChain, 0.0f, 0.0f, ws, eqNoFallback, false);
  const long memCalib1 = heapUsedBytes();
  EXPECT_EQ(memCalib1 - memCalib0, 0L);

  // Fewer than 4 chains triggers tile fallback only when allowTileFallback == true.
  v15::calib::extractEdgeNormals(cfg, kCamW, kCamH, obsChain, 0.0f, 0.0f, ws, eqWithFallback, true);
  EXPECT_FALSE(ws.tilePlanes.empty());
  EXPECT_GE(eqWithFallback.size(), chainCount);
}

TEST(PerfOptUnitTest, ViewerChoosePreferredPresentModePrefersMailboxWithFifoFallback) {
  const std::vector<VkPresentModeKHR> withMailbox{
    VK_PRESENT_MODE_IMMEDIATE_KHR,
    VK_PRESENT_MODE_FIFO_KHR,
    VK_PRESENT_MODE_MAILBOX_KHR};
  EXPECT_EQ(VulkanViewer::choosePreferredPresentMode(withMailbox),
            VK_PRESENT_MODE_MAILBOX_KHR);

  const std::vector<VkPresentModeKHR> fifoOnly{
    VK_PRESENT_MODE_IMMEDIATE_KHR,
    VK_PRESENT_MODE_FIFO_KHR};
  EXPECT_EQ(VulkanViewer::choosePreferredPresentMode(fifoOnly),
            VK_PRESENT_MODE_FIFO_KHR);

  const std::vector<VkPresentModeKHR> emptyModes{};
  EXPECT_EQ(VulkanViewer::choosePreferredPresentMode(emptyModes),
            VK_PRESENT_MODE_FIFO_KHR);
}

TEST_F(PerfOptimizationsGpuTest, DeviceUploadBufferFallbackAndLatentPredictorZeroCopyParity) {
  constexpr VkDeviceSize kBufBytes = 1024u;
  constexpr size_t kWordCount = kBufBytes / sizeof(uint32_t);
  constexpr uint32_t kPatternMult = 17u;
  constexpr uint32_t kPatternBias = 5u;
  constexpr float kSubDt = 1.0f / 36.0f;
  constexpr int kNumFrames = 4;
  constexpr float kExactParityTol = 1e-6f;
  constexpr size_t kZeroCopyCheckIters = 6u;

  VulkanBuffer devUp;
  devUp.createDeviceUpload(s_ctx, kBufBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
  ASSERT_NE(devUp.handle(), VK_NULL_HANDLE);
  ASSERT_NE(devUp.mappedData(), nullptr);
  std::vector<uint32_t> src(kWordCount), dst(kWordCount, 0u);
  for (size_t i = 0u; i < kWordCount; ++i) {
    src[i] = static_cast<uint32_t>(i) * kPatternMult + kPatternBias;
  }
  devUp.uploadVector(src);
  devUp.invalidateCacheRange(0u, kBufBytes);
  devUp.downloadVector(dst);
  EXPECT_EQ(dst, src);
  devUp.destroy();

  // Verify LatentPredictor zero-copy mapped ring path matches explicit download + evaluateTokens.
  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = "v15";
  cfg.photonNoiseEnabled = false;
  WorldEngine world(cfg);
  CameraRigRenderer rig;
  rig.init(s_ctx, cfg, world);
  v15::V15Pipeline v15Pipe;
  v15Pipe.init(s_ctx, cfg, rig);
  v15::LatentPredictor predictor;
  predictor.reset();

  const auto& patches = v15Pipe.patchTokenizer();
  const auto& staticMem = v15Pipe.staticMemory();
  ASSERT_NE(patches.ringSSBO().mappedData(), nullptr);

  const std::vector<TrackPriorGpu> emptyPriors;
  v15::LatentEvalResult fastRes{};
  for (int f = 0; f < kNumFrames; ++f) {
    rig.renderAllCameras(world, cfg, static_cast<float>(f) * kSubDt);
    v15Pipe.beginFrameCpu(world, kSubDt);
    VkCommandBuffer cmd1 = s_ctx.beginSingleTimeCommands();
    v15Pipe.recordFrontEnd(cmd1, nullptr, kSubDt);
    s_ctx.endSingleTimeCommands(cmd1);
    v15Pipe.finishBatch1Cpu();
    VkCommandBuffer cmd2 = s_ctx.beginSingleTimeCommands();
    v15Pipe.recordBackEnd(cmd2, world.ego(), kSubDt, emptyPriors, nullptr);
    s_ctx.endSingleTimeCommands(cmd2);
    fastRes = predictor.evaluate(patches, staticMem);
    world.stepAgents(kSubDt);
  }

  // Recompute oracle from explicit download of currSlot and prevSlot.
  constexpr size_t kFrameN = static_cast<size_t>(v15::PatchTokenizer::kTokensPerFrame);
  constexpr VkDeviceSize kSlotBytes = kFrameN * sizeof(v15::PatchTokenGpu);
  const uint32_t currSlot = patches.latestWrittenSlot();
  const uint32_t prevSlot =
    (currSlot + v15::PatchTokenizer::kHistoryFrames - 1u) % v15::PatchTokenizer::kHistoryFrames;
  std::vector<v15::PatchTokenGpu> currCopy(kFrameN), prevCopy(kFrameN);
  patches.ringSSBO().download(
    currCopy.data(), kSlotBytes, static_cast<VkDeviceSize>(currSlot) * kSlotBytes);
  patches.ringSSBO().download(
    prevCopy.data(), kSlotBytes, static_cast<VkDeviceSize>(prevSlot) * kSlotBytes);
  const auto& egos = patches.slotEgoStates();
  const float skipRatio = staticMem.readbackStats().selectiveRefreshSkipRatio;
  const v15::LatentEvalResult oracleRes = v15::LatentPredictor::evaluateTokens(
    prevCopy.data(), currCopy.data(), egos[prevSlot], egos[currSlot],
    patches.validSlots(), skipRatio);

  EXPECT_NEAR(fastRes.latentNovelty, oracleRes.latentNovelty, kExactParityTol);
  EXPECT_NEAR(fastRes.surpriseSigmaDelta, oracleRes.surpriseSigmaDelta, kExactParityTol);
  EXPECT_NEAR(fastRes.telemetry.tokenSparsityRatio, oracleRes.telemetry.tokenSparsityRatio, kExactParityTol);
  EXPECT_NEAR(fastRes.telemetry.kvCacheReuseRatio, oracleRes.telemetry.kvCacheReuseRatio, kExactParityTol);
  EXPECT_NEAR(fastRes.telemetry.effectiveSpeedupX, oracleRes.telemetry.effectiveSpeedupX, kExactParityTol);

  // Zero-allocation invariant on repeated mapped evaluate() calls.
  const long mem0 = heapUsedBytes();
  for (size_t i = 0u; i < kZeroCopyCheckIters; ++i) {
    const v15::LatentEvalResult r = predictor.evaluate(patches, staticMem);
    EXPECT_NEAR(r.latentNovelty, oracleRes.latentNovelty, kExactParityTol);
  }
  const long mem1 = heapUsedBytes();
  EXPECT_EQ(mem1 - mem0, 0L);

  v15Pipe.destroy();
  rig.destroy();
}

} // namespace
} // namespace cybercab
