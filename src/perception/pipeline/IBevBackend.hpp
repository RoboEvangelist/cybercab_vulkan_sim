#pragma once
// Polymorphic BEV spatial-temporal encoder interface and zero-alloc CRTP base
// with host-visible fallback SSBO bridging for pure-CPU BEV drop-ins.

#include "config/SimConfig.hpp"
#include "core/VulkanBuffer.hpp"
#include "core/VulkanContext.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include "perception/spatial/SpatialContract.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <vector>

namespace cybercab {
class CameraRigRenderer;
}

namespace cybercab::pipeline {

class IBevBackend {
public:
  virtual ~IBevBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual bool usesGpuShader() const noexcept = 0;
  virtual void init(const VulkanContext& ctx, const SimConfig& cfg,
                    const VulkanBuffer& encMemorySSBO,
                    const VulkanBuffer& soilPatchSSBO,
                    bool pureGaussian) = 0;
  virtual void reset() = 0;
  virtual void destroy() = 0;
  virtual void recordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                         const CameraRigRenderer& rig, const EgoState& ego,
                         float dt, const std::array<SoilCameraSummary, 8>& soilCams) = 0;
  virtual void copyCurrToPrev(VkCommandBuffer cmd) const = 0;
  virtual void stepCpu(const SimConfig& cfg, PerceptionFrameOutput& out,
                       spatial::BevPillarHostView& outHostView) = 0;
  virtual spatial::BevPillarHostView acquireHostView() const = 0;
  virtual const VulkanBuffer& currBevFeatSSBO() const = 0;
  virtual const VulkanBuffer& currBevMetaSSBO() const = 0;
  virtual const VulkanBuffer& pillarHeightSSBO() const = 0;
};

template <typename Derived>
class BevBackendBase : public IBevBackend {
public:
  void init(const VulkanContext& ctx, const SimConfig& cfg,
            const VulkanBuffer& encMemorySSBO, const VulkanBuffer& soilPatchSSBO,
            bool pureGaussian) final {
    nx_ = std::max(1, cfg.bevNx);
    ny_ = std::max(1, cfg.bevNy);
    derived().onInit(ctx, cfg, encMemorySSBO, soilPatchSSBO, pureGaussian);
    destroyFallback();
    if (derived().customCurrBevFeatSSBO() == nullptr) {
      const size_t n = static_cast<size_t>(nx_ * ny_);
      fbFeat_.assign(n * 4u, Vec4{});
      fbMeta_.assign(n, Vec4{});
      fbPillar_.assign(n, Vec4{});
      constexpr VkMemoryPropertyFlags kHost =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      fbFeatSSBO_.create(ctx, static_cast<VkDeviceSize>(n * 4u) * sizeof(Vec4),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost);
      fbMetaSSBO_.create(ctx, static_cast<VkDeviceSize>(n) * sizeof(Vec4),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost);
      fbPillarSSBO_.create(ctx, static_cast<VkDeviceSize>(n) * sizeof(Vec4),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost);
      fbFeatSSBO_.uploadVector(fbFeat_);
      fbMetaSSBO_.uploadVector(fbMeta_);
      fbPillarSSBO_.uploadVector(fbPillar_);
    }
  }

  void reset() final { derived().onReset(); }
  void destroy() final {
    derived().onDestroy();
    destroyFallback();
  }

  void recordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                 const CameraRigRenderer& rig, const EgoState& ego,
                 float dt, const std::array<SoilCameraSummary, 8>& soilCams) final {
    derived().onRecordGpu(cmd, cfg, rig, ego, dt, soilCams);
    if (derived().customCurrBevFeatSSBO() == nullptr &&
        fbFeatSSBO_.handle() != VK_NULL_HANDLE) {
      derived().populateCpuPillars(cfg, ego, dt, fbFeat_, fbMeta_, fbPillar_);
      fbFeatSSBO_.uploadVector(fbFeat_);
      fbMetaSSBO_.uploadVector(fbMeta_);
      fbPillarSSBO_.uploadVector(fbPillar_);
    }
  }

  void copyCurrToPrev(VkCommandBuffer cmd) const final {
    derived().onCopyCurrToPrev(cmd);
  }

  void stepCpu(const SimConfig& cfg, PerceptionFrameOutput& out,
               spatial::BevPillarHostView& outHostView) final {
    const auto t0 = std::chrono::steady_clock::now();
    derived().inferBev(cfg, out.bevSummary, outHostView);
    const bool fault = pipeline::sanitizeBevSummary(out.bevSummary);
    out.pipelineModules.bev = {
      true, backendId(), static_cast<uint32_t>(nx_ * ny_),
      static_cast<uint32_t>(out.bevSummary.observedCells),
      fault ? 1u : 0u, fault,
      std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count()};
  }

  spatial::BevPillarHostView acquireHostView() const final {
    if (derived().customCurrBevFeatSSBO() == nullptr) {
      return {fbFeat_.data(), fbMeta_.data(), fbPillar_.data(), nx_, ny_};
    }
    return derived().onAcquireHostView();
  }

  const VulkanBuffer& currBevFeatSSBO() const final {
    const auto* p = derived().customCurrBevFeatSSBO();
    return p ? *p : fbFeatSSBO_;
  }
  const VulkanBuffer& currBevMetaSSBO() const final {
    const auto* p = derived().customCurrBevMetaSSBO();
    return p ? *p : fbMetaSSBO_;
  }
  const VulkanBuffer& pillarHeightSSBO() const final {
    const auto* p = derived().customPillarHeightSSBO();
    return p ? *p : fbPillarSSBO_;
  }

protected:
  void onInit(const VulkanContext&, const SimConfig&, const VulkanBuffer&,
              const VulkanBuffer&, bool) {}
  void onReset() {}
  void onDestroy() {}
  void onRecordGpu(VkCommandBuffer, const SimConfig&, const CameraRigRenderer&,
                   const EgoState&, float, const std::array<SoilCameraSummary, 8>&) {}
  void onCopyCurrToPrev(VkCommandBuffer) const {}
  void populateCpuPillars(const SimConfig&, const EgoState&, float,
                          std::vector<Vec4>&, std::vector<Vec4>&,
                          std::vector<Vec4>&) {}
  void inferBev(const SimConfig&, BevSummary& s, spatial::BevPillarHostView& hv) {
    hv = acquireHostView();
    int obs = 0;
    for (const auto& m : fbMeta_) {
      if (m.x > 0.25f) ++obs;
    }
    s = {fbMeta_.empty() ? 0.0f : static_cast<float>(obs) / fbMeta_.size(), 0.04f, obs};
  }
  spatial::BevPillarHostView onAcquireHostView() const { return {}; }
  const VulkanBuffer* customCurrBevFeatSSBO() const { return nullptr; }
  const VulkanBuffer* customCurrBevMetaSSBO() const { return nullptr; }
  const VulkanBuffer* customPillarHeightSSBO() const { return nullptr; }

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
  const Derived& derived() const noexcept { return static_cast<const Derived&>(*this); }
  void destroyFallback() {
    fbFeatSSBO_.destroy();
    fbMetaSSBO_.destroy();
    fbPillarSSBO_.destroy();
  }
  int nx_ = 60, ny_ = 40;
  VulkanBuffer fbFeatSSBO_, fbMetaSSBO_, fbPillarSSBO_;
  std::vector<Vec4> fbFeat_, fbMeta_, fbPillar_;
};

}  // namespace cybercab::pipeline
