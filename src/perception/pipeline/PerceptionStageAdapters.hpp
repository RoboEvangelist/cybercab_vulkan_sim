#pragma once
// Built-in CRTP stage adapters wrapping v14/v15 perception modules behind the
// polymorphic pipeline contracts (Soil, FrontEnd, Detector, Tracker, BEV).

#include "perception/BEVFormer.hpp"
#include "perception/BackboneRTDETR.hpp"
#include "perception/ByteTrack.hpp"
#include "perception/SoilDetector.hpp"
#include "perception/pipeline/IBevBackend.hpp"
#include "perception/pipeline/IDetectorBackend.hpp"
#include "perception/pipeline/IFrontEndBackend.hpp"
#include "perception/pipeline/ISoilBackend.hpp"
#include "perception/pipeline/ITrackerBackend.hpp"
#include "perception/v15/V15Pipeline.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include <memory>

namespace cybercab::pipeline {

class GpuSoilDetectorAdapter final : public SoilBackendBase<GpuSoilDetectorAdapter> {
public:
  const char* backendId() const noexcept override { return "gpu_soil_v14"; }
  bool usesGpuShader() const noexcept override { return true; }
  void onInit(const VulkanContext& ctx, const SimConfig& cfg, const VulkanBuffer& cam) {
    soil_.init(ctx, cfg, cam);
  }
  void onResize(const VulkanBuffer& cam) { soil_.updateCameraTensorBinding(cam); }
  void onDestroy() { soil_.destroy(); }
  void onRecordGpu(VkCommandBuffer cmd, const SimConfig& cfg, int w, int h) {
    soil_.recordDispatch(cmd, cfg, w, h);
  }
  void inferSoil(const SimConfig&, std::array<SoilCameraSummary, 8>& cams,
                 std::vector<SoilPatchStats>& patches, float& fwdSigma) {
    soil_.readbackResults(cams, patches, fwdSigma);
  }
  const VulkanBuffer* customPatchSSBO() const { return &soil_.patchSSBO(); }
  const SoilDetector& soil() const noexcept { return soil_; }

private:
  SoilDetector soil_;
};

class NullFrontEndAdapter final : public FrontEndBackendBase<NullFrontEndAdapter> {
public:
  const char* backendId() const noexcept override { return "none_v14"; }
  bool isActive() const noexcept override { return false; }
};

class V15FrontEndAdapter final : public FrontEndBackendBase<V15FrontEndAdapter> {
public:
  const char* backendId() const noexcept override { return "v15_photon_plucker"; }
  bool isActive() const noexcept override { return v15_.isInitialized(); }
  void onInit(const VulkanContext& ctx, const SimConfig& cfg, const CameraRigRenderer& rig) {
    if (rig.linearHdrEnabled()) v15_.init(ctx, cfg, rig);
  }
  void onResize(const CameraRigRenderer& rig) {
    if (v15_.isInitialized()) v15_.onCameraResized(rig);
  }
  void onReset() { if (v15_.isInitialized()) v15_.reset(); }
  void onDestroy() { v15_.destroy(); }
  void onBeginFrameCpu(const WorldEngine& w, float dt) { v15_.beginFrameCpu(w, dt); }
  void onRecordBatch1Gpu(VkCommandBuffer cmd, GpuProfiler* p, float dt) {
    v15_.recordFrontEnd(cmd, p, dt);
  }
  void onFinishBatch1Cpu() { v15_.finishBatch1Cpu(); }
  void onRecordBatch2Gpu(VkCommandBuffer cmd, const EgoState& ego, float dt,
                         const std::vector<TrackPriorGpu>& tr, GpuProfiler* p) {
    v15_.recordBackEnd(cmd, ego, dt, tr, p);
  }
  void onFinishBatch2(const VulkanContext& ctx, const EgoState& ego,
                      PerceptionFrameOutput& out, GpuProfiler* p,
                      const std::vector<V15Gaussian3D>* ext,
                      const std::vector<ActiveVoxel>* seeds) {
    if (v15_.isInitialized()) v15_.finishBackEnd(ctx, ego, out, p, ext, seeds);
  }
  const v15::StaticSpatialMemory* staticMemory() const noexcept override {
    return v15_.isInitialized() ? &v15_.staticMemory() : nullptr;
  }
  const v15::PatchTokenizer* patchTokenizer() const noexcept override {
    return v15_.isInitialized() ? &v15_.patchTokenizer() : nullptr;
  }
  v15::GaussianWorldModel* mutableGaussianWorld() noexcept override {
    return v15_.isInitialized() ? &v15_.mutableGaussianWorld() : nullptr;
  }
  const v15::V15Pipeline* v15Pipeline() const noexcept override {
    return v15_.isInitialized() ? &v15_ : nullptr;
  }
  v15::V15Pipeline* mutableV15Pipeline() noexcept {
    return v15_.isInitialized() ? &v15_ : nullptr;
  }

private:
  v15::V15Pipeline v15_;
};

class RtDetrDetectorAdapter final : public DetectorBackendBase<RtDetrDetectorAdapter> {
public:
  const char* backendId() const noexcept override { return "rtdetr_v14"; }
  void onInit(const VulkanContext& ctx, const SimConfig& cfg,
              const VulkanBuffer& cam, const VulkanBuffer& patch) {
    detr_.init(ctx, cfg, cam, patch);
  }
  void onResize(const VulkanBuffer& cam, int w, int h) {
    detr_.updateCameraTensorBinding(cam, w, h);
  }
  void onUpdateHorizon(const CameraRigRenderer& rig) { detr_.updateHorizonFromRig(rig); }
  void onReset() { detr_.resetHistory(); }
  void onDestroy() { detr_.destroy(); }
  void onRecordGpu(VkCommandBuffer cmd, int w, int h, GpuProfiler* p) {
    if (p) p->beginStage(cmd, "3_backbone_fpn", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    detr_.recordBackbone(cmd, w, h);
    if (p) {
      p->endStage(cmd, "3_backbone_fpn", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
      p->beginStage(cmd, "4_rtdetr", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    detr_.recordRTDETR(cmd);
    detr_.copyCurrToPrevTensor(cmd);
    if (p) p->endStage(cmd, "4_rtdetr", VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  }
  void inferDetections(const SimConfig& cfg, const CameraRigRenderer& rig,
                       const EgoState& ego, std::vector<Detection2D>& d2,
                       std::vector<Detection3D>& d3) {
    detr_.decodeAndLift3D(cfg, rig, ego, d2, d3);
  }
  const VulkanBuffer* customEncMemorySSBO() const { return &detr_.encMemorySSBO(); }
  const BackboneRTDETR& rtdetr() const noexcept { return detr_; }

private:
  BackboneRTDETR detr_;
};

class ByteTrackBackendAdapter final : public TrackerBackendBase<ByteTrackBackendAdapter> {
public:
  const char* backendId() const noexcept override { return "bytetrack_v14"; }
  void onInit(const SimConfig& cfg) { tracker_ = std::make_unique<ByteTracker>(cfg); }
  void onReset() { if (tracker_) tracker_->reset(); }
  void inferTracks(const SimConfig&, float dt, const EgoState& ego,
                   const std::vector<Detection3D>& dets, std::vector<Track3D>& out) {
    if (!tracker_) return;
    tracker_->update(dt, ego, dets);
    tracker_->collectActiveTracks(out);
  }
  void exportPriors(const SimConfig&, const EgoState& ego,
                    const std::vector<Track3D>&, std::vector<TrackPriorGpu>& out) const {
    if (tracker_) tracker_->exportTrackPriorsGpu(ego, out);
  }
  const ByteTracker* tracker() const noexcept { return tracker_.get(); }

private:
  std::unique_ptr<ByteTracker> tracker_;
};

class BevFormerBackendAdapter final : public BevBackendBase<BevFormerBackendAdapter> {
public:
  const char* backendId() const noexcept override { return "bevformer_v14"; }
  bool usesGpuShader() const noexcept override { return true; }
  void onInit(const VulkanContext& ctx, const SimConfig& cfg,
              const VulkanBuffer& enc, const VulkanBuffer& patch, bool pureGaussian) {
    bev_.init(ctx, cfg, enc, patch, pureGaussian);
  }
  void onReset() { bev_.resetHistory(); }
  void onDestroy() { bev_.destroy(); }
  void onRecordGpu(VkCommandBuffer cmd, const SimConfig& cfg, const CameraRigRenderer& rig,
                   const EgoState& ego, float dt,
                   const std::array<SoilCameraSummary, 8>& soilCams) {
    bev_.recordDispatch(cmd, cfg, rig, ego, dt, soilCams);
  }
  void onCopyCurrToPrev(VkCommandBuffer cmd) const { bev_.copyCurrToPrev(cmd); }
  void inferBev(const SimConfig&, BevSummary& s, spatial::BevPillarHostView& hv) {
    s = bev_.readbackSummary();
    hv = bev_.acquireHostView();
  }
  spatial::BevPillarHostView onAcquireHostView() const { return bev_.acquireHostView(); }
  const VulkanBuffer* customCurrBevFeatSSBO() const { return &bev_.currBevFeatSSBO(); }
  const VulkanBuffer* customCurrBevMetaSSBO() const { return &bev_.currBevMetaSSBO(); }
  const VulkanBuffer* customPillarHeightSSBO() const { return &bev_.pillarHeightSSBO(); }
  const BEVFormer& bev() const noexcept { return bev_; }

private:
  BEVFormer bev_;
};

}  // namespace cybercab::pipeline
