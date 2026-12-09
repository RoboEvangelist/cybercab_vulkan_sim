#include "perception/v15/V15Pipeline.hpp"
#include "perception/BEVFormer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cybercab::v15 {
namespace {

template <typename Fn>
void runStage(VkCommandBuffer cmd, GpuProfiler* profiler, const char* name, Fn&& fn) {
    if (profiler) profiler->beginStage(cmd, name, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    fn();
    if (profiler) profiler->endStage(cmd, name, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

} // namespace

V15Pipeline::~V15Pipeline() {
    destroy();
}

void V15Pipeline::init(const VulkanContext& ctx, const SimConfig& cfg, const CameraRigRenderer& rig) {
    destroy();
    if (!cfg.isV15()) {
        throw std::runtime_error("V15Pipeline::init requires simulation.pipeline_version == v15");
    }
    if (!rig.linearHdrEnabled()) {
        throw std::runtime_error("V15Pipeline::init requires HDR linear cameraLinearSSBO()");
    }
    cfg_ = &cfg;
    const int numCams = cfg.cameras.empty() ? 8 : static_cast<int>(cfg.cameras.size());
    const int w = rig.camWidth(), h = rig.camHeight();
    downsampler_.init(ctx, rig.cameraLinearSSBO(), w, h, numCams);
    const VulkanBuffer& linBuf =
      downsampler_.isActive() ? downsampler_.outputSSBO() : rig.cameraLinearSSBO();
    const int effW = downsampler_.dstWidth();
    const int effH = downsampler_.dstHeight();
    freqSplit_.init(ctx, linBuf, effW, effH, numCams, FreqSplitParams::forConfig(effW, cfg));
    selfCalib_.init(ctx, cfg, freqSplit_.bandsSSBO(), effW, effH);
    rectifier_.init(ctx, cfg, linBuf, freqSplit_.bandsSSBO(), effW, effH);
    patchTokenizer_.init(ctx, rectifier_);
    staticMem_.init(ctx, cfg, rectifier_, patchTokenizer_);
    gaussianWorld_.initSplatGpu(ctx);
    initialized_ = true;
}

void V15Pipeline::onCameraResized(const CameraRigRenderer& rig) {
    if (!initialized_ || !cfg_) return;
    const int numCams = cfg_->cameras.empty() ? 8 : static_cast<int>(cfg_->cameras.size());
    const int w = rig.camWidth(), h = rig.camHeight();
    downsampler_.rebind(rig.cameraLinearSSBO(), w, h, numCams);
    const VulkanBuffer& linBuf =
      downsampler_.isActive() ? downsampler_.outputSSBO() : rig.cameraLinearSSBO();
    const int effW = downsampler_.dstWidth();
    const int effH = downsampler_.dstHeight();
    freqSplit_.rebind(linBuf, effW, effH, FreqSplitParams::forConfig(effW, *cfg_));
    selfCalib_.rebind(freqSplit_.bandsSSBO(), effW, effH);
    rectifier_.rebind(*cfg_, linBuf, freqSplit_.bandsSSBO(), effW, effH);
    rectifier_.updateViews(*cfg_, effW, effH, selfCalib_.vehicleCalibMatrix());
    patchTokenizer_.updateSpecs(rectifier_);
    patchTokenizer_.reset();
}

void V15Pipeline::reset() {
    selfCalib_.reset();
    patchTokenizer_.reset();
    staticMem_.reset();
    gaussianWorld_.reset();
    latentPred_.reset();
    kinNav_.reset();
    audioToken_ = {};
    frameIdx_ = 0;
    hasPrevEgo_ = false;
    if (initialized_ && cfg_) {
        rectifier_.updateViews(*cfg_, freqSplit_.width(), freqSplit_.height(), selfCalib_.vehicleCalibMatrix());
        patchTokenizer_.updateSpecs(rectifier_);
    }
}

void V15Pipeline::destroy() {
    gaussianWorld_.destroy();
    staticMem_.destroy();
    patchTokenizer_.destroy();
    rectifier_.destroy();
    selfCalib_.destroy();
    freqSplit_.destroy();
    downsampler_.destroy();
    latentPred_.reset();
    kinNav_.reset();
    audioToken_ = {};
    frameIdx_ = 0;
    hasPrevEgo_ = false;
    initialized_ = false;
    cfg_ = nullptr;
}

void V15Pipeline::beginFrameCpu(const WorldEngine& world, float dt) {
    if (!initialized_) return;
    audioToken_ = AudioTokenizer::stepFromWorld(world, frameIdx_++);
    const EgoState& curr = world.ego();
    kinNav_.pushControlStep(hasPrevEgo_ ? prevEgo_ : curr, curr, dt);
    kinNav_.encodeNavigation(world, (curr.currentLateralOffset >= 0.0f) ? 1.0f : -1.0f);
    prevEgo_ = curr;
    hasPrevEgo_ = true;
}

void V15Pipeline::recordFrontEnd(VkCommandBuffer cmd, GpuProfiler* profiler, float dt) {
    if (!initialized_ || !cfg_) return;
    rectifier_.updateViews(*cfg_, freqSplit_.width(), freqSplit_.height(), selfCalib_.vehicleCalibMatrix());
    patchTokenizer_.updateSpecs(rectifier_);
    if (downsampler_.isActive()) {
      runStage(cmd, profiler, "1b_v15_box_downsample", [&] { downsampler_.recordDispatch(cmd); });
    }
    runStage(cmd, profiler, "1c_v15_freq_split", [&] { freqSplit_.recordDispatch(cmd); });
    runStage(cmd, profiler, "2a_v15_self_calib", [&] { selfCalib_.recordDispatch(cmd); });
    runStage(cmd, profiler, "2b_v15_virt_rectify", [&] { rectifier_.recordDispatch(cmd); });
    runStage(cmd, profiler, "3_v15_patch_tokens", [&] { patchTokenizer_.recordDispatch(cmd, dt); });
}

void V15Pipeline::finishBatch1Cpu() {
    if (!initialized_ || !cfg_) return;
    selfCalib_.solveAndUpdate(*cfg_);
    if (hasPrevEgo_) patchTokenizer_.recordSlotEgo(prevEgo_);
}

void V15Pipeline::recordBackEnd(VkCommandBuffer cmd, const EgoState& ego, float dt,
                                const std::vector<TrackPriorGpu>& tracks, GpuProfiler* profiler) {
    if (!initialized_ || !cfg_) return;
    runStage(cmd, profiler, "5_v15_static_mem",
             [&] { staticMem_.recordDispatch(cmd, *cfg_, ego, dt, rectifier_, patchTokenizer_, tracks); });
}

void V15Pipeline::finishBackEnd(
    const VulkanContext& ctx, const EgoState& ego, PerceptionFrameOutput& out,
    GpuProfiler* profiler, const std::vector<V15Gaussian3D>* externalGaussians,
    const std::vector<ActiveVoxel>* structureSeeds) {
    if (!initialized_ || !cfg_) return;
    if (externalGaussians != nullptr) {
      if (externalGaussians != &gaussianWorld_.gaussians()) {
        gaussianWorld_.setExternalGaussians(*externalGaussians);
      }
    } else {
        gaussianWorld_.updateFromPerception(
          *cfg_, ego, staticMem_, patchTokenizer_, out, structureSeeds);
    }
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    runStage(cmd, profiler, "6_v15_gaussian_splat",
             [&] { gaussianWorld_.dispatchRealitySplat(cmd, *cfg_, ego); });
    ctx.endSingleTimeCommands(cmd);

    const LatentEvalResult lat = latentPred_.evaluate(patchTokenizer_, staticMem_, cfg_->v15Policy);
    const Mat4 isoFromWorld = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
    float rearClearM = 40.0f;
    for (const auto& g : gaussianWorld_.gaussians()) {
      if (g.meanOpacity.w < 0.25f) continue;
      const auto sem = static_cast<SemanticClass>(static_cast<int>(std::lround(g.scaleSem.w)));
      if (sem == SemanticClass::Empty || sem == SemanticClass::SignalSign ||
          sem == SemanticClass::Overhang || sem == SemanticClass::Curb ||
          sem == SemanticClass::OccShadow) {
        continue;
      }
      const Vec3 pIso = isoFromWorld.transformPoint({g.meanOpacity.x, g.meanOpacity.y, g.meanOpacity.z});
      if (pIso.z > 2.2f) continue;
      if (sem == SemanticClass::Static && pIso.z + g.scaleSem.y < 0.28f) continue;
      if (pIso.x < -0.6f && std::abs(pIso.y) < 1.65f) {
        const float relYaw = g.velYaw.z - ego.yaw;
        const float longExt = std::abs(std::sin(relYaw)) * g.scaleSem.x +
                              std::abs(std::cos(relYaw)) * g.scaleSem.z;
        rearClearM = std::min(rearClearM, std::max(0.0f, (-0.94f - pIso.x) - longExt));
      }
    }
  const bool alreadySynced =
    externalGaussians != nullptr &&
    (externalGaussians == &out.v15Gaussians ||
     externalGaussians == &gaussianWorld_.gaussians()) &&
    out.v15Gaussians.size() == gaussianWorld_.gaussians().size();
  if (!alreadySynced) {
    out.v15Gaussians.assign(gaussianWorld_.gaussians().begin(),
                            gaussianWorld_.gaussians().end());
  }
  gaussianWorld_.downloadRealityViewRGBA(out.v15RealityRgba);
  out.forwardEpistemicSigma += lat.surpriseSigmaDelta;
  out.v15 = {true,
             audioToken_.sirenDetected,
             audioToken_.confidence,
             audioToken_.bearingVehRad,
             audioToken_.dopplerShiftHz,
             lat.latentNovelty,
             lat.surpriseSigmaDelta,
             lat.telemetry.staticSkipRatio,
             lat.telemetry.tokenSparsityRatio,
             lat.telemetry.kvCacheReuseRatio,
             lat.telemetry.effectiveSpeedupX,
             kinNav_.navTokens()[0].laneCenterOffsetM,
             rearClearM,
             radToDeg(selfCalib_.state().pitchRad),
             radToDeg(selfCalib_.state().rollRad)};
}

} // namespace cybercab::v15
