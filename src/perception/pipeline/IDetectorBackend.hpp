#pragma once
// Polymorphic 2D/3D object detector interface and zero-alloc CRTP base
// so RT-DETR or future vision/multi-modal detectors swap behind one contract.

#include "config/SimConfig.hpp"
#include "core/GpuProfiler.hpp"
#include "core/VulkanBuffer.hpp"
#include "core/VulkanContext.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include <algorithm>
#include <chrono>
#include <vector>

namespace cybercab {
class CameraRigRenderer;
}

namespace cybercab::pipeline {

class IDetectorBackend {
public:
  virtual ~IDetectorBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual void init(const VulkanContext& ctx, const SimConfig& cfg,
                    const VulkanBuffer& camTensorSSBO,
                    const VulkanBuffer& soilPatchSSBO) = 0;
  virtual void onCameraResized(const VulkanBuffer& camTensorSSBO,
                               int camW, int camH) = 0;
  virtual void updateHorizon(const CameraRigRenderer& rig) = 0;
  virtual void reset() = 0;
  virtual void destroy() = 0;
  virtual void recordGpu(VkCommandBuffer cmd, int camW, int camH,
                         GpuProfiler* profiler) = 0;
  virtual void stepCpu(const SimConfig& cfg, const CameraRigRenderer& rig,
                       const EgoState& ego, PerceptionFrameOutput& out) = 0;
  virtual const VulkanBuffer& encMemorySSBO() const = 0;
};

template <typename Derived>
class DetectorBackendBase : public IDetectorBackend {
public:
  void init(const VulkanContext& ctx, const SimConfig& cfg,
            const VulkanBuffer& camTensorSSBO,
            const VulkanBuffer& soilPatchSSBO) final {
    cand2dScratch_.reserve(128u);
    cand3dScratch_.reserve(128u);
    derived().onInit(ctx, cfg, camTensorSSBO, soilPatchSSBO);
    fallbackEncSSBO_.destroy();
    if (derived().customEncMemorySSBO() == nullptr) {
      const size_t nVec =
        static_cast<size_t>(std::max(1, 8 * cfg.featHeight * cfg.featWidth * 4));
      fallbackZeros_.assign(nVec, Vec4{});
      fallbackEncSSBO_.create(
        ctx, static_cast<VkDeviceSize>(nVec) * sizeof(Vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      fallbackEncSSBO_.uploadVector(fallbackZeros_);
    }
  }

  void onCameraResized(const VulkanBuffer& camTensorSSBO, int camW, int camH) final {
    derived().onResize(camTensorSSBO, camW, camH);
  }
  void updateHorizon(const CameraRigRenderer& rig) final { derived().onUpdateHorizon(rig); }
  void reset() final {
    cand2dScratch_.clear();
    cand3dScratch_.clear();
    derived().onReset();
  }
  void destroy() final {
    derived().onDestroy();
    fallbackEncSSBO_.destroy();
  }
  void recordGpu(VkCommandBuffer cmd, int camW, int camH, GpuProfiler* prof) final {
    derived().onRecordGpu(cmd, camW, camH, prof);
  }

  void stepCpu(const SimConfig& cfg, const CameraRigRenderer& rig,
               const EgoState& ego, PerceptionFrameOutput& out) final {
    const auto t0 = std::chrono::steady_clock::now();
    cand2dScratch_.clear();
    cand3dScratch_.clear();
    out.detections2D.clear();
    out.detections3D.clear();

    derived().inferDetections(cfg, rig, ego, cand2dScratch_, cand3dScratch_);

    uint32_t rejected = 0u;
    for (const auto& d2 : cand2dScratch_) {
      if (pipeline::isValidDetection2D(d2)) {
        out.detections2D.push_back(d2);
      } else {
        ++rejected;
      }
    }
    for (const auto& d3 : cand3dScratch_) {
      if (pipeline::isValidDetection3D(d3)) {
        out.detections3D.push_back(d3);
      } else {
        ++rejected;
      }
    }
    out.pipelineModules.detector = {
      true, backendId(),
      static_cast<uint32_t>(cand2dScratch_.size() + cand3dScratch_.size()),
      static_cast<uint32_t>(out.detections3D.size()),
      rejected, rejected > 0u,
      std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count()};
  }

  const VulkanBuffer& encMemorySSBO() const final {
    const VulkanBuffer* p = derived().customEncMemorySSBO();
    return p ? *p : fallbackEncSSBO_;
  }

protected:
  void onInit(const VulkanContext&, const SimConfig&,
              const VulkanBuffer&, const VulkanBuffer&) {}
  void onResize(const VulkanBuffer&, int, int) {}
  void onUpdateHorizon(const CameraRigRenderer&) {}
  void onReset() {}
  void onDestroy() {}
  void onRecordGpu(VkCommandBuffer, int, int, GpuProfiler*) {}
  void inferDetections(const SimConfig&, const CameraRigRenderer&, const EgoState&,
                       std::vector<Detection2D>&, std::vector<Detection3D>&) {}
  const VulkanBuffer* customEncMemorySSBO() const { return nullptr; }

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
  const Derived& derived() const noexcept { return static_cast<const Derived&>(*this); }
  std::vector<Detection2D> cand2dScratch_;
  std::vector<Detection3D> cand3dScratch_;
  VulkanBuffer fallbackEncSSBO_;
  std::vector<Vec4> fallbackZeros_;
};

}  // namespace cybercab::pipeline
