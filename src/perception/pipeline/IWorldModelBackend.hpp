#pragma once
// Polymorphic predictive world-model interface and zero-alloc CRTP base
// unifying GPU WorldModel, LeWM, H-JEPA, and custom latent/rollout drop-ins.

#include "config/SimConfig.hpp"
#include "core/VulkanBuffer.hpp"
#include "core/VulkanContext.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/WorldModel.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include <algorithm>
#include <chrono>
#include <vector>

namespace cybercab {
class WorldEngine;
}

namespace cybercab::pipeline {

class IWorldModelBackend {
public:
  virtual ~IWorldModelBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual bool usesGpuShader() const noexcept = 0;
  virtual void init(const VulkanContext& ctx, const SimConfig& cfg,
                    const VulkanBuffer& trackPriorsSSBO) = 0;
  virtual void reset() = 0;
  virtual void destroy() = 0;
  virtual void recordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                         const EgoState& ego, uint32_t trackBufSize) = 0;
  virtual void stepCpu(const SimConfig& cfg, const WorldEngine& world,
                       float dt, PerceptionFrameOutput& out) = 0;
};

template <typename Derived>
class WorldModelBackendBase : public IWorldModelBackend {
public:
  void init(const VulkanContext& ctx, const SimConfig& cfg,
            const VulkanBuffer& trackPriorsSSBO) final {
    candGhosts_.reserve(static_cast<size_t>(WorldModel::kMaxGhosts));
    derived().onInit(ctx, cfg, trackPriorsSSBO);
  }
  void reset() final {
    candGhosts_.clear();
    derived().onReset();
  }
  void destroy() final { derived().onDestroy(); }

  void recordGpu(VkCommandBuffer cmd, const SimConfig& cfg,
                 const EgoState& ego, uint32_t trackBufSize) final {
    derived().onRecordGpu(cmd, cfg, ego, trackBufSize);
  }

  void stepCpu(const SimConfig& cfg, const WorldEngine& world,
               float dt, PerceptionFrameOutput& out) final {
    const auto t0 = std::chrono::steady_clock::now();
    candGhosts_.clear();
    out.worldGhosts.clear();
    out.worldModelSota = {};

    derived().inferWorldModel(cfg, world, dt, out, candGhosts_);

    uint32_t rejected = 0u;
    for (const auto& g : candGhosts_) {
      if (out.worldGhosts.size() >= static_cast<size_t>(WorldModel::kMaxGhosts)) {
        ++rejected;
        continue;
      }
      if (pipeline::isValidWorldGhost(g)) {
        out.worldGhosts.push_back(g);
      } else {
        ++rejected;
      }
    }
    const bool sotaFault = pipeline::sanitizeWorldModelSotaSummary(out.worldModelSota);
    if (out.worldModelSota.active && !out.worldModelSota.fmeaFallbackTriggered) {
      out.forwardEpistemicSigma += std::max(
        0.0f, out.worldModelSota.surpriseSigmaDelta - out.v15.surpriseSigmaDelta);
    }

    out.pipelineModules.worldModel = {
      true, backendId(),
      static_cast<uint32_t>(out.tracks.size()),
      static_cast<uint32_t>(out.worldGhosts.size()),
      rejected + (sotaFault ? 1u : 0u),
      sotaFault || rejected > 0u,
      std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count()};
  }

protected:
  void onInit(const VulkanContext&, const SimConfig&, const VulkanBuffer&) {}
  void onReset() {}
  void onDestroy() {}
  void onRecordGpu(VkCommandBuffer, const SimConfig&, const EgoState&, uint32_t) {}
  void inferWorldModel(const SimConfig&, const WorldEngine&, float,
                       PerceptionFrameOutput&, std::vector<WorldGhost>&) {}

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
  std::vector<WorldGhost> candGhosts_;
};

}  // namespace cybercab::pipeline
