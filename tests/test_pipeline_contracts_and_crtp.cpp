#include "MetricsEvalHelpers.hpp"
#include "config/SimConfig.hpp"
#include "core/BackendRegistry.hpp"
#include "core/VulkanImage.hpp"
#include "core/VulkanPipeline.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/pipeline/IBevBackend.hpp"
#include "perception/pipeline/IDetectorBackend.hpp"
#include "perception/pipeline/IFrontEndBackend.hpp"
#include "perception/pipeline/ISoilBackend.hpp"
#include "perception/pipeline/ITrackerBackend.hpp"
#include "perception/pipeline/IWorldModelBackend.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include "planning/pipeline/IPlannerBackend.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"
#include <gtest/gtest.h>
#include <malloc.h>
#include <cmath>
#include <limits>

namespace cybercab::pipeline {
namespace {

using PipelineContractsAndCrtpTest = testutil::SharedGpuMetricsTest;

long heapBytes() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
  return static_cast<long>(::mallinfo2().uordblks);
#else
  return static_cast<long>(::mallinfo().uordblks);
#endif
}

struct StubSoil final : public SoilBackendBase<StubSoil> {
  const char* backendId() const noexcept override { return "stub_soil"; }
  bool usesGpuShader() const noexcept override { return false; }
  void inferSoil(const SimConfig& c, std::array<SoilCameraSummary, 8>& cams, std::vector<SoilPatchStats>& p, float& f) {
    for (int i = 0; i < 8; ++i) cams[i] = {i, 0.05f, 0.95f, c.soilBaseEpistemicVar, 0.2f};
    p.resize(static_cast<size_t>(std::max(1, 8 * c.soilPatchCols * c.soilPatchRows)));
    for (auto& x : p) x = {0.05f, 0.95f, c.soilBaseEpistemicVar, 0.2f};
    f = 0.25f;
  }
};
struct StubFront final : public FrontEndBackendBase<StubFront> {
  const char* backendId() const noexcept override { return "stub_front"; }
  bool isActive() const noexcept override { return true; }
  void onFinishBatch2(const VulkanContext&, const EgoState&, PerceptionFrameOutput& o,
                      GpuProfiler*, const std::vector<V15Gaussian3D>*, const std::vector<ActiveVoxel>*) {
    o.v15.active = true; o.v15.latentNovelty = 0.1f;
  }
};
struct StubDet final : public DetectorBackendBase<StubDet> {
  const char* backendId() const noexcept override { return "stub_det"; }
  void inferDetections(const SimConfig&, const CameraRigRenderer&, const EgoState& ego,
                       std::vector<Detection2D>& d2, std::vector<Detection3D>& d3) {
    Detection2D a{}; a.camIndex = 0; a.wNorm = 0.1f; a.hNorm = 0.2f; a.score = 0.85f; d2.push_back(a);
    Detection3D b{}; b.camIndex = 0; b.worldPos = {ego.pos.x + 10.0f, 0.7f, 0.0f}; b.egoPos = {10.0f, 0.0f, 0.7f};
    b.halfExtents = {1.0f, 0.7f, 2.1f}; b.rangeM = 10.0f; b.score = 0.85f; b.camWeight = 1.0f; d3.push_back(b);
  }
};
struct StubTrack final : public TrackerBackendBase<StubTrack> {
  const char* backendId() const noexcept override { return "stub_track"; }
  void inferTracks(const SimConfig&, float, const EgoState&, const std::vector<Detection3D>& d, std::vector<Track3D>& o) {
    for (size_t i = 0; i < d.size(); ++i) {
      Track3D t{}; t.trackId = static_cast<int>(i + 1); t.state = TrackState::Tracked; t.semantic = d[i].semantic;
      t.worldPos = d[i].worldPos; t.egoPos = d[i].egoPos; t.halfExtents = d[i].halfExtents;
      t.score = d[i].score; t.posSigmaM = 0.2f; o.push_back(t);
    }
  }
};
struct StubBev final : public BevBackendBase<StubBev> {
  const char* backendId() const noexcept override { return "stub_bev"; }
  bool usesGpuShader() const noexcept override { return false; }
  void populateCpuPillars(const SimConfig&, const EgoState&, float,
                          std::vector<Vec4>&, std::vector<Vec4>& m, std::vector<Vec4>&) {
    if (!m.empty()) m[0] = {0.8f, 1.0f, 0.1f, 0.2f};
  }
};
struct StubWorld final : public WorldModelBackendBase<StubWorld> {
  const char* backendId() const noexcept override { return "stub_world"; }
  bool usesGpuShader() const noexcept override { return false; }
  void inferWorldModel(const SimConfig&, const WorldEngine&, float, PerceptionFrameOutput&, std::vector<WorldGhost>& og) {
    og.push_back({{12.0f, 0.7f, 0.0f, 1.5f}, {1.0f, 0.3f, 0.2f, 0.6f}, {}});
  }
};
struct StubPlanner final : public planning::PlannerBackendBase<StubPlanner> {
  const char* backendId() const noexcept override { return "stub_planner"; }
  void computePlan(const SimConfig&, WorldEngine& w, const PerceptionFrameOutput&, PlannerCommand& cmd) {
    cmd.targetSpeed = 8.0f; cmd.rssSafeDist = 4.0f; cmd.minObstacleDist = 18.0f;
    cmd.rssCarpetHalfWidth = 1.08f; cmd.behaviorState = "CRUISING"; cmd.optimalTrajectory.resize(4u, w.ego().pos);
  }
};

TEST_F(PipelineContractsAndCrtpTest, RegistryAndAllEightConfigModeValidators) {
  CustomModeSet ms; ms.registerMode(""); EXPECT_FALSE(ms.contains(""));
  ms.registerMode("custom_a"); EXPECT_TRUE(ms.contains("custom_a"));
  ms.unregisterMode("custom_a"); EXPECT_FALSE(ms.contains("custom_a"));

  BackendRegistry<int (*)(int)> reg;
  reg.registerCreator("", [](int x) { return x; }); reg.registerCreator("null_fn", nullptr);
  EXPECT_EQ(reg.findCreator(""), nullptr); EXPECT_EQ(reg.findCreator("null_fn"), nullptr);
  reg.registerCreator("mul2", [](int x) { return x * 2; });
  ASSERT_NE(reg.findCreator("mul2"), nullptr); EXPECT_EQ(reg.findCreator("mul2")(7), 14);
  reg.unregisterCreator("mul2"); EXPECT_EQ(reg.findCreator("mul2"), nullptr);

  EXPECT_TRUE(SimConfig::isValidSoilMode("auto") && SimConfig::isValidSoilMode("gpu_soil") &&
              SimConfig::isValidFrontEndMode("none") && SimConfig::isValidFrontEndMode("v15_photon_plucker") &&
              SimConfig::isValidDetectorMode("rtdetr") && SimConfig::isValidTrackerMode("bytetrack") &&
              SimConfig::isValidBevMode("bevformer") && SimConfig::isValidSpatialRepMode("gaussianformer3d") &&
              SimConfig::isValidWorldModelMode("auto") && SimConfig::isValidWorldModelMode("hjepa") &&
              SimConfig::isValidPlannerMode("quintic_rss") && SimConfig::isValidPlannerMode("autoreg"));

  SimConfig::registerCustomSoilMode("c1"); SimConfig::registerCustomFrontEndMode("c2"); SimConfig::registerCustomDetectorMode("c3");
  SimConfig::registerCustomTrackerMode("c4"); SimConfig::registerCustomBevMode("c5"); SimConfig::registerCustomSpatialRepMode("c6");
  SimConfig::registerCustomWorldModelMode("c7"); SimConfig::registerCustomPlannerMode("c8");
  EXPECT_TRUE(SimConfig::isValidSoilMode("c1") && SimConfig::isValidFrontEndMode("c2") &&
              SimConfig::isValidDetectorMode("c3") && SimConfig::isValidTrackerMode("c4") &&
              SimConfig::isValidBevMode("c5") && SimConfig::isValidSpatialRepMode("c6") &&
              SimConfig::isValidWorldModelMode("c7") && SimConfig::isValidPlannerMode("c8"));
  SimConfig::unregisterCustomSoilMode("c1"); SimConfig::unregisterCustomFrontEndMode("c2"); SimConfig::unregisterCustomDetectorMode("c3");
  SimConfig::unregisterCustomTrackerMode("c4"); SimConfig::unregisterCustomBevMode("c5"); SimConfig::unregisterCustomSpatialRepMode("c6");
  SimConfig::unregisterCustomWorldModelMode("c7"); SimConfig::unregisterCustomPlannerMode("c8");
  EXPECT_FALSE(SimConfig::isValidSoilMode("c1") || SimConfig::isValidPlannerMode("c8"));
}

TEST_F(PipelineContractsAndCrtpTest, BoundaryValidatorsAndSanitizersRejectCorruptOutputs) {
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(isFiniteVec3({1.0f, 2.0f, 3.0f}) && !isFiniteVec3({1.0f, qnan, 3.0f}));
  EXPECT_TRUE(isValidHalfExtents({1.0f, 0.7f, 2.0f}) && !isValidHalfExtents({0.0f, 0.7f, 2.0f}));
  Detection2D d2{}; d2.camIndex = 0; d2.wNorm = 0.2f; d2.hNorm = 0.2f; d2.score = 0.8f;
  EXPECT_TRUE(isValidDetection2D(d2)); d2.score = qnan; EXPECT_FALSE(isValidDetection2D(d2));
  Detection3D d3{}; d3.camIndex = 1; d3.halfExtents = {1.0f, 0.7f, 2.0f}; d3.score = 0.9f;
  EXPECT_TRUE(isValidDetection3D(d3)); d3.camIndex = 9; EXPECT_FALSE(isValidDetection3D(d3));
  Track3D tr{}; tr.trackId = 1; tr.state = TrackState::Tracked; tr.halfExtents = {1.0f, 0.7f, 2.0f}; tr.score = 0.9f;
  EXPECT_TRUE(isValidTrack3D(tr)); tr.state = TrackState::Removed; EXPECT_FALSE(isValidTrack3D(tr));
  WorldGhost wg{{1.0f, 0.5f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 0.5f}, {}};
  EXPECT_TRUE(isValidWorldGhost(wg)); wg.colorAlpha.w = 1.5f; EXPECT_FALSE(isValidWorldGhost(wg));

  const SimConfig cfg = SimConfig::defaultConfig();
  std::array<SoilCameraSummary, 8> cams{}; cams[0] = {-1, qnan, 2.0f, -1.0f, qnan};
  std::vector<SoilPatchStats> patches(2u); patches[0] = {qnan, 0.0f, 99.0f, -1.0f};
  float fwd = qnan;
  EXPECT_GT(sanitizeSoilOutputs(cfg, cams, patches, fwd), 0u);
  EXPECT_TRUE(std::isfinite(fwd) && cams[0].camIndex == 0);
  BevSummary bs{qnan, qnan, -4}; EXPECT_TRUE(sanitizeBevSummary(bs)); EXPECT_FALSE(sanitizeBevSummary(bs));
  V15PerceptionSummary v15{}; EXPECT_FALSE(sanitizeV15Summary(v15));
  v15.active = true; v15.latentNovelty = qnan; v15.rearClearanceM = qnan;
  EXPECT_TRUE(sanitizeV15Summary(v15)); EXPECT_EQ(v15.latentNovelty, 0.0f);
  WorldModelSotaSummary wm{}; EXPECT_FALSE(sanitizeWorldModelSotaSummary(wm));
  wm.active = true; wm.recommendedLatM = qnan; wm.sigregLoss = qnan;
  EXPECT_TRUE(sanitizeWorldModelSotaSummary(wm)); EXPECT_TRUE(wm.fmeaFallbackTriggered);
  PlannerCommand rev{}; rev.gear = -1; rev.targetSpeed = -1.5f; rev.rssSafeDist = 3.0f; rev.minObstacleDist = 10.0f;
  EXPECT_FALSE(sanitizePlannerCommand(cfg, EgoState{}, rev)); EXPECT_EQ(rev.targetSpeed, -1.5f);
  PlannerCommand cmd{}; cmd.targetSpeed = -1.0f; cmd.rssSafeDist = qnan; cmd.optimalTrajectory = {{0.0f, qnan, 0.0f}};
  EXPECT_TRUE(sanitizePlannerCommand(cfg, EgoState{}, cmd));
  EXPECT_EQ(cmd.targetSpeed, 0.0f); EXPECT_TRUE(cmd.optimalTrajectory.empty()); EXPECT_EQ(cmd.behaviorState, "AEB_EMERGENCY_BRAKE");
}

TEST_F(PipelineContractsAndCrtpTest, AllSevenCrtpBasesAreZeroAllocInSteadyState) {
  const SimConfig cfg = SimConfig::defaultConfig(); WorldEngine world(cfg); CameraRigRenderer rig; VulkanBuffer dummy;
  dummy.create(s_ctx, 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  StubSoil soil; StubFront front; StubDet det; StubTrack trk; StubBev bev; StubWorld wm; StubPlanner pl;
  soil.init(s_ctx, cfg, dummy); front.init(s_ctx, cfg, rig); det.init(s_ctx, cfg, dummy, soil.patchSSBO());
  trk.init(cfg); bev.init(s_ctx, cfg, det.encMemorySSBO(), soil.patchSSBO(), false);
  std::vector<TrackPriorGpu> priors(static_cast<size_t>(std::max(1, cfg.btMaxTracks)));
  wm.init(s_ctx, cfg, dummy); pl.init(cfg);
  PerceptionFrameOutput out{}; out.soilPatches.reserve(256u); out.detections2D.reserve(32u); out.detections3D.reserve(32u);
  out.tracks.reserve(64u); out.worldGhosts.reserve(64u); PlannerCommand cmd{}; cmd.optimalTrajectory.reserve(16u);
  spatial::BevPillarHostView hv{};
  auto step = [&]() {
    out.pipelineModules.active = true; front.beginFrameCpu(world, 0.02f); soil.stepCpu(cfg, out);
    det.stepCpu(cfg, rig, world.ego(), out); trk.stepCpu(cfg, 0.02f, world.ego(), out, priors);
    bev.recordGpu(VK_NULL_HANDLE, cfg, rig, world.ego(), 0.02f, out.soilCameras); bev.stepCpu(cfg, out, hv);
    front.finishBatch1Cpu(); front.finishBatch2(s_ctx, world.ego(), out, nullptr, nullptr, nullptr);
    wm.stepCpu(cfg, world, 0.02f, out); pl.plan(cfg, world, out, cmd);
  };
  step(); step(); const long h0 = heapBytes(); for (int i = 0; i < 32; ++i) step();
  EXPECT_EQ(heapBytes() - h0, 0L);
  EXPECT_STREQ(out.pipelineModules.soil.backendId, "stub_soil"); EXPECT_STREQ(out.pipelineModules.frontEnd.backendId, "stub_front");
  EXPECT_STREQ(out.pipelineModules.detector.backendId, "stub_det"); EXPECT_STREQ(out.pipelineModules.tracker.backendId, "stub_track");
  EXPECT_STREQ(out.pipelineModules.bev.backendId, "stub_bev"); EXPECT_STREQ(out.pipelineModules.worldModel.backendId, "stub_world");
  EXPECT_STREQ(cmd.plannerBackend.backendId, "stub_planner"); EXPECT_NE(hv.meta, nullptr);
  wm.destroy(); bev.destroy(); det.destroy(); front.destroy(); soil.destroy(); dummy.destroy();
}

TEST_F(PipelineContractsAndCrtpTest,
       BevFormerVoxelModeSkipsDeviceLocalHostReadbackAndStaysFast) {
  constexpr int kWarmupSteps = 3;
  constexpr int kMeasuredSteps = 12;
  constexpr int kSteadyStateIters = 12;
  constexpr float kMaxBevStepCpuMs = 0.50f;
  constexpr uint64_t kZeroSeq = 0u;
  constexpr long kZeroHeapDeltaBytes = 0L;

  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = "v14";
  cfg.spatialRepMode = "auto";
  cfg.initialResMode = "half";

  WorldEngine world(cfg);
  CameraRigRenderer rig;
  rig.init(s_ctx, cfg, world);
  PerceptionPipeline pipe(cfg);
  pipe.init(s_ctx, rig);

  EXPECT_FALSE(pipe.bevFormer().hasHostPillars());

  PerceptionFrameOutput out{};
  const float dt = 1.0f / cfg.controlHz;
  uint64_t prevSeq = kZeroSeq;
  double sumBevCpuMs = 0.0;
  for (int step = 0; step < kWarmupSteps + kMeasuredSteps; ++step) {
    pipe.runCamerasAndFrame(
      s_ctx, rig, world, static_cast<float>(step) * dt, dt,
      cfg.occEnableShadows, out, nullptr);
    EXPECT_GT(out.frameSeq, prevSeq);
    prevSeq = out.frameSeq;
    if (step >= kWarmupSteps) {
      sumBevCpuMs += static_cast<double>(out.pipelineModules.bev.stageCpuMs);
    }
    world.stepAgents(dt);
  }
  const double meanBevCpuMs =
    sumBevCpuMs / static_cast<double>(kMeasuredSteps);
  EXPECT_LT(meanBevCpuMs, static_cast<double>(kMaxBevStepCpuMs));

  spatial::BevPillarHostView hv{};
  const BevSummary refSummary = pipe.bevFormer().readbackSummary();
  const BevSummary fusedSummary =
    pipe.bevFormer().readbackSummaryAndHostView(&hv);
  EXPECT_FALSE(hv.isValid());
  EXPECT_EQ(fusedSummary.observedCells, refSummary.observedCells);

  const long heapBefore = heapBytes();
  for (int i = 0; i < kSteadyStateIters; ++i) {
    const BevSummary s = pipe.bevFormer().readbackSummaryAndHostView(&hv);
    EXPECT_EQ(s.observedCells, refSummary.observedCells);
    EXPECT_FALSE(hv.isValid());
  }
  EXPECT_EQ(heapBytes() - heapBefore, kZeroHeapDeltaBytes);

  const spatial::BevPillarHostView explicitView =
    pipe.bevFormer().acquireHostView();
  EXPECT_TRUE(explicitView.isValid());

  pipe.destroy();
  rig.destroy();
}

TEST_F(PipelineContractsAndCrtpTest,
       BevFormerPureGaussianModeProvidesZeroAllocHostView) {
  constexpr int kWarmupSteps = 3;
  constexpr int kMeasuredSteps = 10;
  constexpr int kSteadyStateIters = 12;
  constexpr float kMaxBevStepCpuMs = 0.50f;
  constexpr long kZeroHeapDeltaBytes = 0L;

  SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = "v15";
  cfg.spatialRepMode = "auto";
  cfg.initialResMode = "half";

  WorldEngine world(cfg);
  CameraRigRenderer rig;
  rig.init(s_ctx, cfg, world);
  PerceptionPipeline pipe(cfg);
  pipe.init(s_ctx, rig);

  EXPECT_TRUE(pipe.bevFormer().hasHostPillars());
  ASSERT_NE(pipe.v15(), nullptr);

  PerceptionFrameOutput out{};
  const float dt = 1.0f / cfg.controlHz;
  double sumBevCpuMs = 0.0;
  for (int step = 0; step < kWarmupSteps + kMeasuredSteps; ++step) {
    pipe.runCamerasAndFrame(
      s_ctx, rig, world, static_cast<float>(step) * dt, dt,
      cfg.occEnableShadows, out, nullptr);
    if (step >= kWarmupSteps) {
      sumBevCpuMs += static_cast<double>(out.pipelineModules.bev.stageCpuMs);
    }
    world.stepAgents(dt);
  }
  const double meanBevCpuMs =
    sumBevCpuMs / static_cast<double>(kMeasuredSteps);
  EXPECT_LT(meanBevCpuMs, static_cast<double>(kMaxBevStepCpuMs));
  EXPECT_FALSE(out.v15Gaussians.empty());
  EXPECT_EQ(out.v15Gaussians.size(),
            pipe.v15()->gaussianWorld().gaussians().size());

  spatial::BevPillarHostView hv{};
  const BevSummary refSummary = pipe.bevFormer().readbackSummary();
  const BevSummary fusedSummary =
    pipe.bevFormer().readbackSummaryAndHostView(&hv);
  EXPECT_TRUE(hv.isValid());
  EXPECT_EQ(fusedSummary.observedCells, refSummary.observedCells);

  const long heapBefore = heapBytes();
  for (int i = 0; i < kSteadyStateIters; ++i) {
    const BevSummary s = pipe.bevFormer().readbackSummaryAndHostView(&hv);
    EXPECT_EQ(s.observedCells, refSummary.observedCells);
    EXPECT_TRUE(hv.isValid());
  }
  EXPECT_EQ(heapBytes() - heapBefore, kZeroHeapDeltaBytes);

  pipe.destroy();
  rig.destroy();
}

TEST_F(PipelineContractsAndCrtpTest,
       VulkanImageRecordUploadFromBufferMatchesImmediateUploadZeroAlloc) {
  constexpr uint32_t kTestImgW = 16u;
  constexpr uint32_t kTestImgH = 8u;
  constexpr size_t kRgbaChannels = 4u;
  constexpr size_t kImgBytes =
    static_cast<size_t>(kTestImgW) * kTestImgH * kRgbaChannels;
  constexpr uint32_t kStrideR = 17u;
  constexpr uint32_t kStrideG = 31u;
  constexpr uint32_t kStrideB = 53u;
  constexpr uint32_t kByteMask = 255u;
  constexpr uint8_t kOpaqueAlpha = 255u;
  constexpr size_t kChanR = 0u;
  constexpr size_t kChanG = 1u;
  constexpr size_t kChanB = 2u;
  constexpr size_t kChanA = 3u;
  constexpr int kWarmupUploads = 2;
  constexpr int kSteadyUploads = 8;
  constexpr long kZeroHeapDeltaBytes = 0L;

  std::vector<uint8_t> pixels(kImgBytes);
  for (uint32_t p = 0u; p < kTestImgW * kTestImgH; ++p) {
    const size_t base = static_cast<size_t>(p) * kRgbaChannels;
    pixels[base + kChanR] = static_cast<uint8_t>((p * kStrideR) & kByteMask);
    pixels[base + kChanG] = static_cast<uint8_t>((p * kStrideG) & kByteMask);
    pixels[base + kChanB] = static_cast<uint8_t>((p * kStrideB) & kByteMask);
    pixels[base + kChanA] = kOpaqueAlpha;
  }

  VulkanImage refImg;
  VulkanImage asyncImg;
  refImg.create(s_ctx, kTestImgW, kTestImgH, VK_FORMAT_R8G8B8A8_UNORM,
                VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                true, VK_FILTER_LINEAR);
  asyncImg.create(s_ctx, kTestImgW, kTestImgH, VK_FORMAT_R8G8B8A8_UNORM,
                  VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                  true, VK_FILTER_LINEAR);
  VulkanBuffer staging;
  staging.create(
    s_ctx, static_cast<VkDeviceSize>(kImgBytes),
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  staging.map();

  const uint32_t issuesBefore = s_ctx.validationIssueCount();
  refImg.uploadRGBA8(pixels.data(), kTestImgW, kTestImgH);

  auto runAsyncUpload = [&]() {
    staging.upload(pixels.data(), static_cast<VkDeviceSize>(kImgBytes));
    VkCommandBuffer cmd = s_ctx.beginSingleTimeCommands();
    asyncImg.recordUploadFromBuffer(cmd, staging, kTestImgW, kTestImgH);
    s_ctx.endSingleTimeCommands(cmd);
  };
  for (int i = 0; i < kWarmupUploads; ++i) runAsyncUpload();
  const long heapBefore = heapBytes();
  for (int i = 0; i < kSteadyUploads; ++i) runAsyncUpload();
  EXPECT_EQ(heapBytes() - heapBefore, kZeroHeapDeltaBytes);

  EXPECT_EQ(asyncImg.layout(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  EXPECT_EQ(asyncImg.downloadRGBA8(), refImg.downloadRGBA8());
  EXPECT_EQ(s_ctx.validationIssueCount(), issuesBefore);

  staging.destroy();
  asyncImg.destroy();
  refImg.destroy();
}

}  // namespace
}  // namespace cybercab::pipeline
