#include "perception/PerceptionPipeline.hpp"
#include "perception/ConfidenceCalibrator.hpp"
#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "perception/spatial/SpatialBackendFactory.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include <cmath>
#include <limits>

namespace cybercab {

PerceptionPipeline::PerceptionPipeline(const SimConfig& cfg)
    : cfg_(cfg), tracker_(cfg) {
    trackPriorsScratch_.resize(static_cast<size_t>(cfg.btMaxTracks));
    pillarSeedScratch_.reserve(
      static_cast<size_t>(std::max(1, cfg.bevNx * cfg.bevNy)) * 2u);
    gtDynScratch_.reserve(32);
    gtInRangeScratch_.reserve(32);
}

const sota::GaussianFormer3DPipeline* PerceptionPipeline::gaussianFormer3D() const {
    return spatial::SpatialBackendFactory::tryGetGaussianFormer3D(
      spatialBackend_.get());
}

void PerceptionPipeline::init(const VulkanContext& ctx, const CameraRigRenderer& rig) {
    soil_.init(ctx, cfg_, rig.cameraTensorSSBO());
    detr_.init(ctx, cfg_, rig.cameraTensorSSBO(), soil_.patchSSBO());
    bev_.init(ctx, cfg_, detr_.encMemorySSBO(), soil_.patchSSBO());
    if (cfg_.isPureGaussian()) {
      occ_.initTrackPriorsOnly(ctx, cfg_);
    } else {
      occ_.init(ctx, cfg_, bev_.currBevFeatSSBO(), bev_.currBevMetaSSBO(), bev_.pillarHeightSSBO());
    }
    wm_.init(ctx, cfg_, occ_.trackPriorsSSBO());
    if (cfg_.isV15() && rig.linearHdrEnabled()) {
        v15_ = std::make_unique<v15::V15Pipeline>();
        v15_->init(ctx, cfg_, rig);
    }
    spatialBackend_ = spatial::SpatialBackendFactory::create(
      cfg_, v15_ ? &v15_->mutableGaussianWorld() : nullptr);
    if (spatialBackend_) {
      spatialBackend_->init(cfg_);
    }
    if (cfg_.usesSotaWorldModel()) {
        wmSota_ = std::make_unique<sota::LeWmLatentModel>();
        wmSota_->init(cfg_);
        if (cfg_.isHJepa()) {
            hjepa_ = std::make_unique<sota::HJepaHierarchy>();
            hjepa_->reset();
        }
    }
}

void PerceptionPipeline::onCameraResized(const CameraRigRenderer& rig) {
    soil_.updateCameraTensorBinding(rig.cameraTensorSSBO());
    detr_.updateCameraTensorBinding(rig.cameraTensorSSBO(), rig.camWidth(), rig.camHeight());
    if (v15_) v15_->onCameraResized(rig);
}

void PerceptionPipeline::reset() {
    tracker_.reset();
    detr_.resetHistory();
    bev_.resetHistory();
    occ_.resetVoxels();
    pillarSeedScratch_.clear();
    if (spatialBackend_) spatialBackend_->reset();
    if (v15_) v15_->reset();
    if (wmSota_) wmSota_->reset();
    if (hjepa_) hjepa_->reset();
}

void PerceptionPipeline::destroy() {
    if (hjepa_) {
        hjepa_->reset();
        hjepa_.reset();
    }
    if (wmSota_) {
        wmSota_->reset();
        wmSota_.reset();
    }
    if (spatialBackend_) {
        spatialBackend_->reset();
        spatialBackend_.reset();
    }
    if (v15_) {
        v15_->destroy();
        v15_.reset();
    }
    wm_.destroy();
    occ_.destroy();
    bev_.destroy();
    detr_.destroy();
    soil_.destroy();
}

void PerceptionPipeline::prepareFrameCpu(const WorldEngine& world, float dt,
                                           PerceptionFrameOutput& out) {
  out.reserveCoreScratch(
    static_cast<size_t>(cfg_.soilPatchCols) * cfg_.soilPatchRows * 8u,
    static_cast<size_t>(cfg_.btMaxTracks),
    static_cast<size_t>(WorldModel::kMaxGhosts));
  if (v15_) {
    out.reserveV15Scratch(
      static_cast<size_t>(v15::GaussianWorldModel::kMaxGaussians),
      static_cast<size_t>(v15::GaussianWorldModel::kRealityW) *
        static_cast<size_t>(v15::GaussianWorldModel::kRealityH) * 4u);
    v15_->beginFrameCpu(world, dt);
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
  if (v15_) {
    v15_->recordFrontEnd(cmd, profiler, dt);
  }
  if (profiler) {
    profiler->beginStage(cmd, "2_soil_detect", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  soil_.recordDispatch(cmd, cfg_, rig.camWidth(), rig.camHeight());
  if (profiler) {
    profiler->endStage(cmd, "2_soil_detect", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    profiler->beginStage(cmd, "3_backbone_fpn", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }

  detr_.recordBackbone(cmd, rig.camWidth(), rig.camHeight());
  if (profiler) {
    profiler->endStage(cmd, "3_backbone_fpn", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    profiler->beginStage(cmd, "4_rtdetr", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }

  detr_.recordRTDETR(cmd);
  detr_.copyCurrToPrevTensor(cmd);
  if (profiler) {
    profiler->endStage(cmd, "4_rtdetr", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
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
  if (v15_) {
    v15_->finishBatch1Cpu();
  }

  soil_.readbackResults(out.soilCameras, out.soilPatches, out.forwardEpistemicSigma);
  detr_.decodeAndLift3D(cfg_, rig, ego, out.detections2D, out.detections3D);
  tracker_.update(dt, ego, out.detections3D);
  tracker_.collectActiveTracks(out.tracks);
  tracker_.exportTrackPriorsGpu(ego, trackPriorsScratch_);

  const bool pureGauss = cfg_.isPureGaussian();
  if (pureGauss) {
    occ_.uploadTrackPriors(trackPriorsScratch_);
  }

  // GPU Batch 2: BEVFormer -> (optional Voxel OccFlow) -> World Model
  {
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    if (profiler) {
      profiler->beginStage(cmd, "5_bevformer", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    bev_.recordDispatch(cmd, cfg_, rig, ego, dt, out.soilCameras);
    if (profiler) {
      profiler->endStage(cmd, "5_bevformer", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (v15_) {
      v15_->recordBackEnd(cmd, ego, dt, trackPriorsScratch_, profiler);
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
    if (profiler) {
      profiler->beginStage(cmd, "7_world_model", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

    wm_.recordDispatch(cmd, cfg_, ego, static_cast<uint32_t>(trackPriorsScratch_.size()));
    bev_.copyCurrToPrev(cmd);
    if (profiler) {
      profiler->endStage(cmd, "7_world_model", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    ctx.endSingleTimeCommands(cmd);
  }

  out.bevSummary = bev_.readbackSummary();
  const std::vector<ActiveVoxel>* structureSeeds = nullptr;
  if (pureGauss) {
    out.activeVoxels.clear();
    out.shadowVoxels.clear();
    spatial::BevPillarSeedExtractor::extract(
      cfg_, ego, bev_.acquireHostView(), trackPriorsScratch_, pillarSeedScratch_);
    structureSeeds = &pillarSeedScratch_;
  } else {
    occ_.readbackVoxels(cfg_, ego, out.activeVoxels, out.shadowVoxels);
  }
  wm_.readbackGhosts(out.worldGhosts);
  if (cfg_.isV15()) calib::calibrateFrame(cfg_, out);
  out.gaussianFormer3D = {};
  if (spatialBackend_) {
    const spatial::SpatialBackendContext sCtx{
      cfg_, ego, &rig, structureSeeds,
      v15_ ? &v15_->staticMemory() : nullptr,
      v15_ ? &v15_->patchTokenizer() : nullptr, dt};
    spatialBackend_->step(sCtx, out);
  }
  if (v15_) {
    const std::vector<V15Gaussian3D>* externalPtr =
      (spatialBackend_ && spatialBackend_->producesGaussians())
        ? &out.spatialGaussians()
        : nullptr;
    v15_->finishBackEnd(ctx, ego, out, profiler, externalPtr, structureSeeds);
  }
  if (wmSota_) {
    wmSota_->stepFrame(cfg_, world, out, dt, out.worldModelSota);
    if (hjepa_) {
      hjepa_->runHierarchy(cfg_, world, out, *wmSota_, wmSota_->lastLatent(),
                           out.worldModelSota);
    }
    if (!out.worldModelSota.fmeaFallbackTriggered) {
      out.forwardEpistemicSigma += std::max(
        0.0f, out.worldModelSota.surpriseSigmaDelta - out.v15.surpriseSigmaDelta);
    }
  } else {
    out.worldModelSota = {};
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
    detr_.updateHorizonFromRig(rig);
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
  detr_.updateHorizonFromRig(rig);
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
