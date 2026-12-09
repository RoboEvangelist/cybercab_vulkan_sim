#include "perception/PerceptionPipeline.hpp"
#include "perception/ConfidenceCalibrator.hpp"
#include "perception/pipeline/PerceptionPipelineFactories.hpp"
#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "perception/spatial/SpatialBackendFactory.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cybercab {
namespace {

constexpr uint64_t kFrameSeqIncrement = 1u;
std::atomic<uint64_t> s_nextPerceptionFrameSeq{0u};

template <typename T>
const T& requireModule(const T* ptr, const char* name) {
  if (!ptr) {
    throw std::logic_error(std::string("Requested concrete module not active: ") + name);
  }
  return *ptr;
}

}  // namespace

PerceptionPipeline::PerceptionPipeline(const SimConfig& cfg,
                                       PerceptionPipelineModules modules)
    : cfg_(cfg),
      soilBackend_(std::move(modules.soil)),
      frontEndBackend_(std::move(modules.frontEnd)),
      detectorBackend_(std::move(modules.detector)),
      trackerBackend_(std::move(modules.tracker)),
      bevBackend_(std::move(modules.bev)),
      spatialBackend_(std::move(modules.spatial)),
      worldModelBackend_(std::move(modules.worldModel)) {
  trackPriorsScratch_.resize(static_cast<size_t>(cfg.btMaxTracks));
  pillarSeedScratch_.reserve(
    static_cast<size_t>(std::max(1, cfg.bevNx * cfg.bevNy)) * 2u);
  gtDynScratch_.reserve(32);
  gtInRangeScratch_.reserve(32);
}

const SoilDetector& PerceptionPipeline::soilDetector() const {
  return requireModule(
    pipeline::SoilBackendFactory::tryGetGpuSoilDetector(soilBackend_.get()),
    "SoilDetector");
}
const BackboneRTDETR& PerceptionPipeline::backboneRtdetr() const {
  return requireModule(
    pipeline::DetectorBackendFactory::tryGetRtDetr(detectorBackend_.get()),
    "BackboneRTDETR");
}
const ByteTracker& PerceptionPipeline::byteTracker() const {
  return requireModule(
    pipeline::TrackerBackendFactory::tryGetByteTracker(trackerBackend_.get()),
    "ByteTracker");
}
const BEVFormer& PerceptionPipeline::bevFormer() const {
  return requireModule(
    pipeline::BevBackendFactory::tryGetBevFormer(bevBackend_.get()),
    "BEVFormer");
}
const WorldModel& PerceptionPipeline::worldModel() const {
  return requireModule(
    pipeline::WorldModelBackendFactory::tryGetGpuWorldModel(worldModelBackend_.get()),
    "WorldModel");
}
const v15::V15Pipeline* PerceptionPipeline::v15() const {
  return pipeline::FrontEndBackendFactory::tryGetV15(frontEndBackend_.get());
}
const sota::GaussianFormer3DPipeline* PerceptionPipeline::gaussianFormer3D() const {
  return spatial::SpatialBackendFactory::tryGetGaussianFormer3D(
    spatialBackend_.get());
}
const sota::LeWmLatentModel* PerceptionPipeline::worldModelSota() const {
  return pipeline::WorldModelBackendFactory::tryGetLeWm(worldModelBackend_.get());
}
const sota::HJepaHierarchy* PerceptionPipeline::hjepaHierarchy() const {
  return pipeline::WorldModelBackendFactory::tryGetHJepa(worldModelBackend_.get());
}

void PerceptionPipeline::init(const VulkanContext& ctx, const CameraRigRenderer& rig) {
  if (!soilBackend_) soilBackend_ = pipeline::SoilBackendFactory::create(cfg_);
  if (!frontEndBackend_) frontEndBackend_ = pipeline::FrontEndBackendFactory::create(cfg_);
  if (!detectorBackend_) detectorBackend_ = pipeline::DetectorBackendFactory::create(cfg_);
  if (!trackerBackend_) trackerBackend_ = pipeline::TrackerBackendFactory::create(cfg_);
  if (!bevBackend_) bevBackend_ = pipeline::BevBackendFactory::create(cfg_);

  soilBackend_->init(ctx, cfg_, rig.cameraTensorSSBO());
  frontEndBackend_->init(ctx, cfg_, rig);
  detectorBackend_->init(ctx, cfg_, rig.cameraTensorSSBO(), soilBackend_->patchSSBO());
  trackerBackend_->init(cfg_);

  if (!spatialBackend_) {
    spatialBackend_ = spatial::SpatialBackendFactory::create(
      cfg_, frontEndBackend_->mutableGaussianWorld());
  }
  const bool pureGauss =
    cfg_.isPureGaussian() || (spatialBackend_ && !spatialBackend_->usesVoxelGrid());
  bevBackend_->init(
    ctx, cfg_, detectorBackend_->encMemorySSBO(), soilBackend_->patchSSBO(), pureGauss);
  if (pureGauss) {
    occ_.initTrackPriorsOnly(ctx, cfg_);
  } else {
    occ_.init(ctx, cfg_, bevBackend_->currBevFeatSSBO(),
              bevBackend_->currBevMetaSSBO(), bevBackend_->pillarHeightSSBO());
  }
  if (!worldModelBackend_) {
    worldModelBackend_ = pipeline::WorldModelBackendFactory::create(cfg_);
  }
  worldModelBackend_->init(ctx, cfg_, occ_.trackPriorsSSBO());
  if (spatialBackend_) spatialBackend_->init(cfg_);
}

void PerceptionPipeline::onCameraResized(const CameraRigRenderer& rig) {
  if (soilBackend_) soilBackend_->onCameraResized(rig.cameraTensorSSBO());
  if (detectorBackend_) {
    detectorBackend_->onCameraResized(
      rig.cameraTensorSSBO(), rig.camWidth(), rig.camHeight());
  }
  if (frontEndBackend_) frontEndBackend_->onCameraResized(rig);
}

void PerceptionPipeline::reset() {
  if (trackerBackend_) trackerBackend_->reset();
  if (detectorBackend_) detectorBackend_->reset();
  if (bevBackend_) bevBackend_->reset();
  occ_.resetVoxels();
  pillarSeedScratch_.clear();
  if (spatialBackend_) spatialBackend_->reset();
  if (frontEndBackend_) frontEndBackend_->reset();
  if (worldModelBackend_) worldModelBackend_->reset();
}

void PerceptionPipeline::destroy() {
  if (worldModelBackend_) { worldModelBackend_->destroy(); worldModelBackend_.reset(); }
  if (spatialBackend_) { spatialBackend_->reset(); spatialBackend_.reset(); }
  if (frontEndBackend_) { frontEndBackend_->destroy(); frontEndBackend_.reset(); }
  occ_.destroy();
  if (bevBackend_) { bevBackend_->destroy(); bevBackend_.reset(); }
  if (trackerBackend_) { trackerBackend_->reset(); trackerBackend_.reset(); }
  if (detectorBackend_) { detectorBackend_->destroy(); detectorBackend_.reset(); }
  if (soilBackend_) { soilBackend_->destroy(); soilBackend_.reset(); }
}

void PerceptionPipeline::prepareFrameCpu(const WorldEngine& world, float dt,
                                           PerceptionFrameOutput& out) {
  out.reserveCoreScratch(
    static_cast<size_t>(cfg_.soilPatchCols) * cfg_.soilPatchRows * 8u,
    static_cast<size_t>(cfg_.btMaxTracks),
    static_cast<size_t>(WorldModel::kMaxGhosts));
  if (frontEndBackend_) frontEndBackend_->beginFrameCpu(world, dt);
  if (frontEndBackend_ && frontEndBackend_->isActive()) {
    out.reserveV15Scratch(
      static_cast<size_t>(v15::GaussianWorldModel::kMaxGaussians),
      static_cast<size_t>(v15::GaussianWorldModel::kRealityW) *
        static_cast<size_t>(v15::GaussianWorldModel::kRealityH) * 4u);
  } else {
    out.v15 = {};
    if (spatialBackend_ && spatialBackend_->producesGaussians()) {
      out.spatialGaussians().reserve(spatial::kMaxPublishedPrimitives);
    }
  }
}

void PerceptionPipeline::recordBatch1Gpu(VkCommandBuffer cmd,
                                           const CameraRigRenderer& rig,
                                           float dt, GpuProfiler* profiler) {
  if (frontEndBackend_) frontEndBackend_->recordBatch1Gpu(cmd, profiler, dt);
  const bool soilGpu = soilBackend_ && soilBackend_->usesGpuShader();
  if (profiler && soilGpu) {
    profiler->beginStage(cmd, "2_soil_detect", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  if (soilBackend_) soilBackend_->recordGpu(cmd, cfg_, rig.camWidth(), rig.camHeight());
  if (profiler && soilGpu) {
    profiler->endStage(cmd, "2_soil_detect", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  if (detectorBackend_) {
    detectorBackend_->recordGpu(cmd, rig.camWidth(), rig.camHeight(), profiler);
  }
}

void PerceptionPipeline::finishBatch1AndRunBatch2(const VulkanContext& ctx,
                                                    const CameraRigRenderer& rig,
                                                    const WorldEngine& world,
                                                    float dt,
                                                    bool enableShadows,
                                                    PerceptionFrameOutput& out,
                                                    GpuProfiler* profiler) {
  const EgoState& ego = world.ego();
  out.pipelineModules = {};
  out.pipelineModules.active = true;
  if (frontEndBackend_) frontEndBackend_->finishBatch1Cpu();
  if (soilBackend_) soilBackend_->stepCpu(cfg_, out);
  if (detectorBackend_) detectorBackend_->stepCpu(cfg_, rig, ego, out);
  if (trackerBackend_) {
    trackerBackend_->stepCpu(cfg_, dt, ego, out, trackPriorsScratch_);
  }

  const bool pureGauss =
    cfg_.isPureGaussian() || (spatialBackend_ && !spatialBackend_->usesVoxelGrid());
  if (pureGauss || (worldModelBackend_ && worldModelBackend_->usesGpuShader())) {
    occ_.uploadTrackPriors(trackPriorsScratch_);
  }

  {
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    const bool bevGpu = bevBackend_ && bevBackend_->usesGpuShader();
    if (profiler && bevGpu) {
      profiler->beginStage(cmd, "5_bevformer", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (bevBackend_) {
      bevBackend_->recordGpu(cmd, cfg_, rig, ego, dt, out.soilCameras);
    }
    if (profiler && bevGpu) {
      profiler->endStage(cmd, "5_bevformer", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (frontEndBackend_) {
      frontEndBackend_->recordBatch2Gpu(cmd, ego, dt, trackPriorsScratch_, profiler);
    }
    if (!pureGauss) {
      if (profiler) {
        profiler->beginStage(cmd, "6_occ_flow", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      }
      occ_.recordDispatch(cmd, cfg_, ego, dt, trackPriorsScratch_, enableShadows);
      if (profiler) {
        profiler->endStage(cmd, "6_occ_flow", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      }
    }
    const bool wmGpu = worldModelBackend_ && worldModelBackend_->usesGpuShader();
    if (profiler && wmGpu) {
      profiler->beginStage(cmd, "7_world_model", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (worldModelBackend_) {
      worldModelBackend_->recordGpu(
        cmd, cfg_, ego, static_cast<uint32_t>(trackPriorsScratch_.size()));
    }
    if (profiler && wmGpu) {
      profiler->endStage(cmd, "7_world_model", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (bevBackend_) bevBackend_->copyCurrToPrev(cmd);
    ctx.endSingleTimeCommands(cmd);
  }

  spatial::BevPillarHostView bevHostView{};
  if (bevBackend_) bevBackend_->stepCpu(cfg_, out, bevHostView);
  const std::vector<ActiveVoxel>* structureSeeds = nullptr;
  if (pureGauss) {
    out.activeVoxels.clear();
    out.shadowVoxels.clear();
    if (bevBackend_ && !bevHostView.isValid()) {
      bevHostView = bevBackend_->acquireHostView();
    }
    spatial::BevPillarSeedExtractor::extract(
      cfg_, ego, bevHostView, trackPriorsScratch_, pillarSeedScratch_);
    structureSeeds = &pillarSeedScratch_;
  } else {
    occ_.readbackVoxels(cfg_, ego, out.activeVoxels, out.shadowVoxels);
  }

  if (cfg_.isV15()) calib::calibrateFrame(cfg_, out);
  out.gaussianFormer3D = {};
  if (spatialBackend_) {
    const spatial::SpatialBackendContext sCtx{
      cfg_, ego, &rig, structureSeeds,
      frontEndBackend_ ? frontEndBackend_->staticMemory() : nullptr,
      frontEndBackend_ ? frontEndBackend_->patchTokenizer() : nullptr, dt};
    spatialBackend_->step(sCtx, out);
    out.pipelineModules.spatial = {
      out.spatialBackend.active, out.spatialBackend.backendId,
      out.spatialBackend.seedCount, out.spatialBackend.primitiveCount,
      out.spatialBackend.rejectedInvalidCount, false,
      out.spatialBackend.stageCpuMs};
  }
  if (frontEndBackend_) {
    const std::vector<V15Gaussian3D>* externalPtr = nullptr;
    if (spatialBackend_ && spatialBackend_->producesGaussians()) {
      const auto* sharedWorld =
        spatialBackend_->sharesV15WorldModel()
          ? frontEndBackend_->mutableGaussianWorld()
          : nullptr;
      externalPtr = sharedWorld ? &sharedWorld->gaussians()
                                : &out.spatialGaussians();
    }
    frontEndBackend_->finishBatch2(
      ctx, ego, out, profiler, externalPtr, structureSeeds);
  }
  if (worldModelBackend_) {
    worldModelBackend_->stepCpu(cfg_, world, dt, out);
  }

  if (profiler) {
    profiler->resolveTimingsMs(out.gpuStageMs);
  } else {
    out.gpuStageMs.clear();
  }
  out.eval = evaluateAgainstGroundTruth(world, out);
  double sumMs = 0.0;
  for (const auto& kv : out.gpuStageMs) {
    sumMs += kv.second;
  }
  out.eval.totalPipelineMs = sumMs;
  out.frameSeq =
    s_nextPerceptionFrameSeq.fetch_add(
      kFrameSeqIncrement, std::memory_order_relaxed) +
    kFrameSeqIncrement;
}

void PerceptionPipeline::runCamerasAndFrame(const VulkanContext& ctx,
                                            CameraRigRenderer& rig,
                                            const WorldEngine& world,
                                            float simTime,
                                            float dt,
                                            bool enableShadows,
                                            PerceptionFrameOutput& out,
                                            GpuProfiler* profiler) {
  prepareFrameCpu(world, dt, out);
  {
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    rig.recordRenderAllCameras(cmd, world, cfg_, simTime, profiler);
    if (detectorBackend_) detectorBackend_->updateHorizon(rig);
    recordBatch1Gpu(cmd, rig, dt, profiler);
    ctx.endSingleTimeCommands(cmd);
  }
  finishBatch1AndRunBatch2(ctx, rig, world, dt, enableShadows, out, profiler);
}

void PerceptionPipeline::runFrame(const VulkanContext& ctx,
                                  const CameraRigRenderer& rig,
                                  const WorldEngine& world,
                                  float dt,
                                  bool enableShadows,
                                  PerceptionFrameOutput& out,
                                  GpuProfiler* profiler) {
  if (detectorBackend_) detectorBackend_->updateHorizon(rig);
  prepareFrameCpu(world, dt, out);
  {
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    recordBatch1Gpu(cmd, rig, dt, profiler);
    ctx.endSingleTimeCommands(cmd);
  }
  finishBatch1AndRunBatch2(ctx, rig, world, dt, enableShadows, out, profiler);
}

PerceptionFrameOutput PerceptionPipeline::runFrame(const VulkanContext& ctx,
                                                   const CameraRigRenderer& rig,
                                                   const WorldEngine& world,
                                                   float dt,
                                                   bool enableShadows,
                                                   GpuProfiler* profiler) {
    PerceptionFrameOutput out;
    runFrame(ctx, rig, world, dt, enableShadows, out, profiler);
    return out;
}

EvalMetrics PerceptionPipeline::evaluateAgainstGroundTruth(const WorldEngine& world, const PerceptionFrameOutput& out) const {
    EvalMetrics m{};
    world.collectDynamicGroundTruthOBBs(gtDynScratch_);
    const EgoState& ego = world.ego();
    gtInRangeScratch_.clear();
    for (const auto& g : gtDynScratch_) {
        if (std::hypot(g.cx - ego.pos.x, g.cz - ego.pos.z) <= 42.0f) {
            gtInRangeScratch_.push_back(g);
        }
    }
    m.totalGtDynamic = static_cast<int>(gtInRangeScratch_.size());

    int matchedGt = 0;
    double sqErrSum = 0.0;
    for (const auto& g : gtInRangeScratch_) {
        float bestD = std::numeric_limits<float>::infinity();
        for (const auto& d : out.detections3D) {
            if (d.semantic == SemanticClass::SignalSign) continue;
            const float dist = std::hypot(d.worldPos.x - g.cx, d.worldPos.z - g.cz);
            bestD = std::min(bestD, dist);
        }
        if (bestD < 6.0f) {
            matchedGt++;
            sqErrSum += bestD * bestD;
        }
    }

    int validDets = 0;
    int tpDets = 0;
    for (const auto& d : out.detections3D) {
        if (d.semantic == SemanticClass::SignalSign || d.rangeM > 42.0f) continue;
        validDets++;
        bool matchedSameClass = false;
        for (const auto& g : gtInRangeScratch_) {
            const float dist = std::hypot(d.worldPos.x - g.cx, d.worldPos.z - g.cz);
            if (g.semantic == d.semantic && dist < ((d.semantic == SemanticClass::Pedestrian) ? 3.5f : 5.0f)) {
                matchedSameClass = true;
            }
        }
        if (matchedSameClass) tpDets++;
        if (!matchedSameClass) {
            if (d.semantic == SemanticClass::Pedestrian) m.ghostPedDetections++;
            else if (d.semantic == SemanticClass::Vehicle) m.ghostVehDetections++;
        }
    }

    if (!world.vehicles().empty()) {
        const auto& truck = world.vehicles().at(0);
        const float truckRange = std::hypot(truck.pos.x - ego.pos.x, truck.pos.z - ego.pos.z);
        if (truckRange <= 42.0f) {
            for (const auto& d : out.detections3D) {
                if (d.semantic == SemanticClass::Pedestrian &&
                    std::hypot(d.worldPos.x - truck.pos.x, d.worldPos.z - truck.pos.z) < 5.5f) {
                    m.misclassifiedTrucks++;
                }
            }
        }
    }
    spatial::accumulateGroundTruthSpatialCounts(
      out, world, 42.0f, m.truckVehVoxels, m.truckPedVoxels, m.signPoleVoxels);

    m.matchedGtObjects = matchedGt;
    m.detRecall = (!gtInRangeScratch_.empty()) ? (static_cast<float>(matchedGt) / static_cast<float>(gtInRangeScratch_.size())) : 0.0f;
    m.detPrecision = (validDets > 0) ? (static_cast<float>(tpDets) / static_cast<float>(validDets)) : 0.0f;
    m.trackPosRmseM = (matchedGt > 0) ? static_cast<float>(std::sqrt(sqErrSum / matchedGt)) : 0.0f;
    return m;
}

} // namespace cybercab
