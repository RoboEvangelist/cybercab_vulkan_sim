#pragma once
// Built-in CRTP world-model adapters wrapping GPU WorldModel, SIGReg LeWM,
// and hierarchical H-JEPA behind IWorldModelBackend.

#include "perception/WorldModel.hpp"
#include "perception/pipeline/IWorldModelBackend.hpp"
#include "perception/sota/HJepaHierarchy.hpp"
#include "perception/sota/LeWmLatentModel.hpp"

namespace cybercab::pipeline {

class KinematicGhostWorldModelAdapter final
    : public WorldModelBackendBase<KinematicGhostWorldModelAdapter> {
public:
  const char* backendId() const noexcept override { return "kinematic_ghost_v14"; }
  bool usesGpuShader() const noexcept override { return true; }
  void onInit(const VulkanContext& ctx, const SimConfig& cfg,
              const VulkanBuffer& trackPriorsSSBO) {
    wm_.init(ctx, cfg, trackPriorsSSBO);
  }
  void onDestroy() { wm_.destroy(); }
  void onRecordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                   const EgoState& ego, uint32_t trackBufSize) {
    wm_.recordDispatch(cmd, cfg, ego, trackBufSize);
  }
  void inferWorldModel(const SimConfig&, const WorldEngine&, float,
                       PerceptionFrameOutput&, std::vector<WorldGhost>& outGhosts) {
    wm_.readbackGhosts(outGhosts);
  }
  const WorldModel& gpuWorld() const noexcept { return wm_; }

private:
  WorldModel wm_;
};

class SotaWorldModelAdapter final
    : public WorldModelBackendBase<SotaWorldModelAdapter> {
public:
  explicit SotaWorldModelAdapter(bool hierarchical) : hierarchical_(hierarchical) {}

  const char* backendId() const noexcept override {
    return hierarchical_ ? "hjepa_cem" : "lewm_sigreg";
  }
  bool usesGpuShader() const noexcept override { return true; }

  void onInit(const VulkanContext& ctx, const SimConfig& cfg,
              const VulkanBuffer& trackPriorsSSBO) {
    wm_.init(ctx, cfg, trackPriorsSSBO);
    lewm_.init(cfg);
    if (hierarchical_) hjepa_.reset();
  }
  void onReset() {
    lewm_.reset();
    if (hierarchical_) hjepa_.reset();
  }
  void onDestroy() { wm_.destroy(); }
  void onRecordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                   const EgoState& ego, uint32_t trackBufSize) {
    wm_.recordDispatch(cmd, cfg, ego, trackBufSize);
  }
  void inferWorldModel(const SimConfig& cfg, const WorldEngine& world, float dt,
                       PerceptionFrameOutput& out, std::vector<WorldGhost>& outGhosts) {
    wm_.readbackGhosts(outGhosts);
    lewm_.stepFrame(cfg, world, out, dt, out.worldModelSota);
    if (hierarchical_) {
      hjepa_.runHierarchy(cfg, world, out, lewm_, lewm_.lastLatent(),
                          out.worldModelSota);
    }
  }

  const WorldModel& gpuWorld() const noexcept { return wm_; }
  const sota::LeWmLatentModel& lewm() const noexcept { return lewm_; }
  const sota::HJepaHierarchy* hjepa() const noexcept {
    return hierarchical_ ? &hjepa_ : nullptr;
  }

private:
  bool hierarchical_ = false;
  WorldModel wm_;
  sota::LeWmLatentModel lewm_;
  sota::HJepaHierarchy hjepa_;
};

}  // namespace cybercab::pipeline
