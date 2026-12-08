#pragma once
// Polymorphic soil/sensor-integrity interface and zero-alloc CRTP base.

#include "config/SimConfig.hpp"
#include "core/VulkanBuffer.hpp"
#include "core/VulkanContext.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include <algorithm>
#include <chrono>
#include <vector>

namespace cybercab::pipeline {

class ISoilBackend {
public:
  virtual ~ISoilBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual bool usesGpuShader() const noexcept = 0;
  virtual void init(const VulkanContext& ctx, const SimConfig& cfg,
                    const VulkanBuffer& camTensorSSBO) = 0;
  virtual void onCameraResized(const VulkanBuffer& camTensorSSBO) = 0;
  virtual void reset() = 0;
  virtual void destroy() = 0;
  virtual void recordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                         int camW, int camH) = 0;
  virtual void stepCpu(const SimConfig& cfg, PerceptionFrameOutput& out) = 0;
  virtual const VulkanBuffer& patchSSBO() const = 0;
};

template <typename Derived>
class SoilBackendBase : public ISoilBackend {
public:
  void init(const VulkanContext& ctx, const SimConfig& cfg,
            const VulkanBuffer& camTensorSSBO) final {
    derived().onInit(ctx, cfg, camTensorSSBO);
    fallbackPatchSSBO_.destroy();
    const size_t nPatches =
      static_cast<size_t>(std::max(1, 8 * cfg.soilPatchCols * cfg.soilPatchRows));
    fallbackScratch_.assign(nPatches, Vec4{0.0f, 1.0f, cfg.soilBaseEpistemicVar, 0.1f});
    if (derived().customPatchSSBO() == nullptr) {
      fallbackPatchSSBO_.create(
        ctx, static_cast<VkDeviceSize>(nPatches) * sizeof(Vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
      fallbackPatchSSBO_.uploadVector(fallbackScratch_);
    }
  }

  void onCameraResized(const VulkanBuffer& camTensorSSBO) final {
    derived().onResize(camTensorSSBO);
  }
  void reset() final { derived().onReset(); }
  void destroy() final {
    derived().onDestroy();
    fallbackPatchSSBO_.destroy();
  }

  void recordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                 int camW, int camH) final {
    derived().onRecordGpu(cmd, cfg, camW, camH);
  }

  void stepCpu(const SimConfig& cfg, PerceptionFrameOutput& out) final {
    const auto t0 = std::chrono::steady_clock::now();
    derived().inferSoil(cfg, out.soilCameras, out.soilPatches, out.forwardEpistemicSigma);
    const uint32_t fixed = pipeline::sanitizeSoilOutputs(
      cfg, out.soilCameras, out.soilPatches, out.forwardEpistemicSigma);
    if (derived().customPatchSSBO() == nullptr &&
        fallbackPatchSSBO_.handle() != VK_NULL_HANDLE) {
      const size_t n = fallbackScratch_.size();
      for (size_t i = 0u; i < n; ++i) {
        if (i < out.soilPatches.size()) {
          const auto& p = out.soilPatches[i];
          fallbackScratch_[i] = {p.soilProb, p.patchConfidence, p.epistemicVar, p.meanEdge};
        } else {
          const auto& c = out.soilCameras[std::min<size_t>(7u, (i * 8u) / n)];
          fallbackScratch_[i] = {c.meanSoilProb, c.tokenWeight, c.meanEpistemicVar, c.meanEdge};
        }
      }
      fallbackPatchSSBO_.uploadVector(fallbackScratch_);
    }
    auto& tel = out.pipelineModules.soil;
    tel = {true, backendId(), 8u, static_cast<uint32_t>(out.soilPatches.size()),
           fixed, fixed > 0u,
           std::chrono::duration<float, std::milli>(
             std::chrono::steady_clock::now() - t0).count()};
  }

  const VulkanBuffer& patchSSBO() const final {
    const VulkanBuffer* p = derived().customPatchSSBO();
    return p ? *p : fallbackPatchSSBO_;
  }

protected:
  void onInit(const VulkanContext&, const SimConfig&, const VulkanBuffer&) {}
  void onResize(const VulkanBuffer&) {}
  void onReset() {}
  void onDestroy() {}
  void onRecordGpu(VkCommandBuffer, const SimConfig&, int, int) {}
  void inferSoil(const SimConfig& cfg, std::array<SoilCameraSummary, 8>& cams,
                 std::vector<SoilPatchStats>& patches, float& fwdSigma) {
    for (int i = 0; i < 8; ++i) {
      cams[static_cast<size_t>(i)] = {i, 0.0f, 1.0f, cfg.soilBaseEpistemicVar, 0.1f};
    }
    const size_t n = static_cast<size_t>(std::max(1, 8 * cfg.soilPatchCols * cfg.soilPatchRows));
    patches.assign(n, {0.0f, 1.0f, cfg.soilBaseEpistemicVar, 0.1f});
    fwdSigma = std::sqrt(std::max(0.0f, cfg.soilBaseEpistemicVar));
  }
  const VulkanBuffer* customPatchSSBO() const { return nullptr; }

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
  const Derived& derived() const noexcept { return static_cast<const Derived&>(*this); }
  VulkanBuffer fallbackPatchSSBO_;
  std::vector<Vec4> fallbackScratch_;
};

}  // namespace cybercab::pipeline
