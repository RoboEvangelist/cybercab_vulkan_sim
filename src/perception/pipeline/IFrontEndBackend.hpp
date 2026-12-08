#pragma once
// Polymorphic multimodal front-end interface and zero-alloc CRTP base
// (e.g., none for v14, Photon/Calib/Rectify/Patch/StaticMem for v15, or custom).

#include "config/SimConfig.hpp"
#include "core/GpuProfiler.hpp"
#include "core/VulkanContext.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include <chrono>
#include <vector>

namespace cybercab {
class CameraRigRenderer;
class WorldEngine;
namespace v15 {
class GaussianWorldModel;
class PatchTokenizer;
class StaticSpatialMemory;
class V15Pipeline;
}  // namespace v15
}  // namespace cybercab

namespace cybercab::pipeline {

class IFrontEndBackend {
public:
  virtual ~IFrontEndBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual bool isActive() const noexcept = 0;
  virtual void init(const VulkanContext& ctx, const SimConfig& cfg,
                    const CameraRigRenderer& rig) = 0;
  virtual void onCameraResized(const CameraRigRenderer& rig) = 0;
  virtual void reset() = 0;
  virtual void destroy() = 0;
  virtual void beginFrameCpu(const WorldEngine& world, float dt) = 0;
  virtual void recordBatch1Gpu(VkCommandBuffer cmd, GpuProfiler* profiler, float dt) = 0;
  virtual void finishBatch1Cpu() = 0;
  virtual void recordBatch2Gpu(VkCommandBuffer cmd, const EgoState& ego, float dt,
                               const std::vector<TrackPriorGpu>& tracks,
                               GpuProfiler* profiler) = 0;
  virtual void finishBatch2(const VulkanContext& ctx, const EgoState& ego,
                            PerceptionFrameOutput& out, GpuProfiler* profiler,
                            const std::vector<V15Gaussian3D>* externalGaussians,
                            const std::vector<ActiveVoxel>* structureSeeds) = 0;
  virtual const v15::StaticSpatialMemory* staticMemory() const noexcept = 0;
  virtual const v15::PatchTokenizer* patchTokenizer() const noexcept = 0;
  virtual v15::GaussianWorldModel* mutableGaussianWorld() noexcept = 0;
  virtual const v15::V15Pipeline* v15Pipeline() const noexcept = 0;
};

template <typename Derived>
class FrontEndBackendBase : public IFrontEndBackend {
public:
  void init(const VulkanContext& ctx, const SimConfig& cfg,
            const CameraRigRenderer& rig) final {
    cpuMsAcc_ = 0.0f;
    derived().onInit(ctx, cfg, rig);
  }
  void onCameraResized(const CameraRigRenderer& rig) final { derived().onResize(rig); }
  void reset() final { cpuMsAcc_ = 0.0f; derived().onReset(); }
  void destroy() final { cpuMsAcc_ = 0.0f; derived().onDestroy(); }

  void beginFrameCpu(const WorldEngine& world, float dt) final {
    const auto t0 = std::chrono::steady_clock::now();
    derived().onBeginFrameCpu(world, dt);
    cpuMsAcc_ = std::chrono::duration<float, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  }
  void recordBatch1Gpu(VkCommandBuffer cmd, GpuProfiler* prof, float dt) final {
    derived().onRecordBatch1Gpu(cmd, prof, dt);
  }
  void finishBatch1Cpu() final {
    const auto t0 = std::chrono::steady_clock::now();
    derived().onFinishBatch1Cpu();
    cpuMsAcc_ += std::chrono::duration<float, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  }
  void recordBatch2Gpu(VkCommandBuffer cmd, const EgoState& ego, float dt,
                       const std::vector<TrackPriorGpu>& tracks, GpuProfiler* prof) final {
    derived().onRecordBatch2Gpu(cmd, ego, dt, tracks, prof);
  }
  void finishBatch2(const VulkanContext& ctx, const EgoState& ego,
                    PerceptionFrameOutput& out, GpuProfiler* prof,
                    const std::vector<V15Gaussian3D>* externalGaussians,
                    const std::vector<ActiveVoxel>* structureSeeds) final {
    const auto t0 = std::chrono::steady_clock::now();
    out.v15 = {};
    derived().onFinishBatch2(ctx, ego, out, prof, externalGaussians, structureSeeds);
    const bool fault = pipeline::sanitizeV15Summary(out.v15);
    const float elapsed = std::chrono::duration<float, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
    out.pipelineModules.frontEnd = {
      isActive(), backendId(), 0u, isActive() ? 1u : 0u,
      fault ? 1u : 0u, fault, cpuMsAcc_ + elapsed};
    cpuMsAcc_ = 0.0f;
  }

  const v15::StaticSpatialMemory* staticMemory() const noexcept override { return nullptr; }
  const v15::PatchTokenizer* patchTokenizer() const noexcept override { return nullptr; }
  v15::GaussianWorldModel* mutableGaussianWorld() noexcept override { return nullptr; }
  const v15::V15Pipeline* v15Pipeline() const noexcept override { return nullptr; }

protected:
  void onInit(const VulkanContext&, const SimConfig&, const CameraRigRenderer&) {}
  void onResize(const CameraRigRenderer&) {}
  void onReset() {}
  void onDestroy() {}
  void onBeginFrameCpu(const WorldEngine&, float) {}
  void onRecordBatch1Gpu(VkCommandBuffer, GpuProfiler*, float) {}
  void onFinishBatch1Cpu() {}
  void onRecordBatch2Gpu(VkCommandBuffer, const EgoState&, float,
                         const std::vector<TrackPriorGpu>&, GpuProfiler*) {}
  void onFinishBatch2(const VulkanContext&, const EgoState&, PerceptionFrameOutput&,
                      GpuProfiler*, const std::vector<V15Gaussian3D>*,
                      const std::vector<ActiveVoxel>*) {}

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
  float cpuMsAcc_ = 0.0f;
};

}  // namespace cybercab::pipeline
