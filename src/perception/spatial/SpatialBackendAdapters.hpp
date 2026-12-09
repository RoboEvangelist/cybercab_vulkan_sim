#pragma once
// Concrete CRTP spatial backend adapters wrapping v14 VoxelGrid, v15
// GaussianFormer-2, and SOTA GaussianFormer3D behind ISpatialBackend.

#include "perception/sota/GaussianFormer3DPipeline.hpp"
#include "perception/spatial/ISpatialBackend.hpp"
#include "perception/v15/GaussianWorldModel.hpp"

namespace cybercab::spatial {

class VoxelGridBackendAdapter final
    : public SpatialBackendBase<VoxelGridBackendAdapter> {
public:
  const char* backendId() const noexcept override {
    return "voxel_occ_flow_v14";
  }
  bool usesVoxelGrid() const noexcept override { return true; }
  bool producesGaussians() const noexcept override { return false; }
  bool splatsToVoxels() const noexcept override { return false; }
};

class GaussianFormer2BackendAdapter final
    : public SpatialBackendBase<GaussianFormer2BackendAdapter> {
public:
  GaussianFormer2BackendAdapter(v15::GaussianWorldModel& model,
                                bool useVoxelGrid)
      : model_(model), useVoxelGrid_(useVoxelGrid) {}

  const char* backendId() const noexcept override {
    return "gaussianformer2_v15";
  }
  bool usesVoxelGrid() const noexcept override { return useVoxelGrid_; }
  bool producesGaussians() const noexcept override { return true; }
  bool splatsToVoxels() const noexcept override { return false; }
  bool sharesV15WorldModel() const noexcept override { return true; }

  void onReset() { model_.reset(); }

  void inferPrimitives(const SpatialBackendContext& ctx,
                       PerceptionFrameOutput& out,
                       std::vector<GaussianPrimitive3D>& outPrimitives) {
    if (!ctx.staticMemory || !ctx.patchTokens) return;
    model_.updateFromPerception(ctx.cfg, ctx.ego, *ctx.staticMemory,
                                *ctx.patchTokens, out, ctx.structureSeeds);
    outPrimitives.assign(model_.gaussians().begin(), model_.gaussians().end());
  }

  void onPrimitivesPublished(
      const std::vector<GaussianPrimitive3D>& published) {
    if (published.size() != model_.gaussians().size()) {
      model_.setExternalGaussians(published);
    }
  }

private:
  v15::GaussianWorldModel& model_;
  bool useVoxelGrid_ = false;
};

class GaussianFormer3DBackendAdapter final
    : public SpatialBackendBase<GaussianFormer3DBackendAdapter> {
public:
  explicit GaussianFormer3DBackendAdapter(bool pureGaussianMode)
      : pureGaussianMode_(pureGaussianMode) {}

  const char* backendId() const noexcept override {
    return "gaussianformer3d_sota";
  }
  bool usesVoxelGrid() const noexcept override { return !pureGaussianMode_; }
  bool producesGaussians() const noexcept override { return true; }
  bool splatsToVoxels() const noexcept override { return !pureGaussianMode_; }

  void onInit(const SimConfig& cfg) { pipeline_.init(cfg); }
  void onReset() { pipeline_.reset(); }

  void inferPrimitives(const SpatialBackendContext& ctx,
                       PerceptionFrameOutput& out,
                       std::vector<GaussianPrimitive3D>& outPrimitives) {
    pipeline_.runStage(ctx.cfg, ctx.ego, ctx.rig, ctx.staticMemory, out,
                       ctx.structureSeeds, pureGaussianMode_);
    outPrimitives.assign(pipeline_.v15Gaussians().begin(),
                         pipeline_.v15Gaussians().end());
  }

  const sota::GaussianFormer3DPipeline& pipeline() const noexcept {
    return pipeline_;
  }

private:
  sota::GaussianFormer3DPipeline pipeline_;
  bool pureGaussianMode_ = false;
};

}  // namespace cybercab::spatial
