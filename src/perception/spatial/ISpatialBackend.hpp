#pragma once
// Polymorphic spatial backend interface and zero-overhead CRTP template base
// so GaussianFormer-2, GaussianFormer3D, voxel grids, or future GaussianFormer-3
// backends swap cleanly behind one FMEA-verified, allocation-free contract.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace cybercab {
class CameraRigRenderer;
namespace v15 {
class StaticSpatialMemory;
class PatchTokenizer;
}  // namespace v15
}  // namespace cybercab

namespace cybercab::spatial {

struct SpatialBackendContext {
  const SimConfig& cfg;
  const EgoState& ego;
  const CameraRigRenderer* rig = nullptr;
  const std::vector<ActiveVoxel>* structureSeeds = nullptr;
  const v15::StaticSpatialMemory* staticMemory = nullptr;
  const v15::PatchTokenizer* patchTokens = nullptr;
  float dt = 0.0f;
};

class ISpatialBackend {
public:
  virtual ~ISpatialBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual bool usesVoxelGrid() const noexcept = 0;
  virtual bool producesGaussians() const noexcept = 0;
  virtual bool splatsToVoxels() const noexcept = 0;
  virtual bool sharesV15WorldModel() const noexcept { return false; }
  virtual void init(const SimConfig& cfg) = 0;
  virtual void reset() = 0;
  virtual void step(const SpatialBackendContext& ctx,
                    PerceptionFrameOutput& out) = 0;
};

/// CRTP Template Method: pre-allocates scratch once at init(), eliminates
/// inner-loop virtual dispatch, enforces FMEA primitive sanitization, and
/// records uniform SpatialBackendTelemetry per frame.
template <typename Derived>
class SpatialBackendBase : public ISpatialBackend {
public:
  void init(const SimConfig& cfg) final {
    candidateScratch_.reserve(kMaxPublishedPrimitives);
    derived().onInit(cfg);
  }

  void reset() final {
    candidateScratch_.clear();
    derived().onReset();
  }

  void step(const SpatialBackendContext& ctx,
            PerceptionFrameOutput& out) final {
    const auto t0 = std::chrono::steady_clock::now();
    SpatialBackendTelemetry& tel = out.spatialBackend;
    tel = {};
    tel.active = true;
    tel.backendId = backendId();
    tel.usesVoxelGrid = usesVoxelGrid();
    tel.producesGaussians = producesGaussians();
    tel.splatsToVoxels = splatsToVoxels();
    tel.seedCount = ctx.structureSeeds
      ? static_cast<uint32_t>(ctx.structureSeeds->size())
      : static_cast<uint32_t>(out.activeVoxels.size());

    auto& pub = out.spatialGaussians();
    pub.clear();
    if (producesGaussians()) {
      candidateScratch_.clear();
      derived().inferPrimitives(ctx, out, candidateScratch_);
      publishSanitized(candidateScratch_, pub, tel);
      derived().onPrimitivesPublished(pub);
    }

    tel.stageCpuMs = std::chrono::duration<float, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  }

protected:
  void onInit(const SimConfig&) {}
  void onReset() {}
  void inferPrimitives(const SpatialBackendContext&,
                       PerceptionFrameOutput&,
                       std::vector<GaussianPrimitive3D>&) {}
  void onPrimitivesPublished(const std::vector<GaussianPrimitive3D>&) {}

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }

  static void publishSanitized(const std::vector<GaussianPrimitive3D>& src,
                               std::vector<GaussianPrimitive3D>& dst,
                               SpatialBackendTelemetry& tel) {
    double opSum = 0.0;
    double confSum = 0.0;
    for (const auto& g : src) {
      if (!isValidGaussianPrimitive(g)) {
        ++tel.rejectedInvalidCount;
        continue;
      }
      if (dst.size() >= kMaxPublishedPrimitives) {
        ++tel.rejectedInvalidCount;
        continue;
      }
      dst.push_back(g);
      opSum += g.meanOpacity.w;
      confSum += clampf(g.colorConf.w, 0.0f, 1.0f);
      if (g.velYaw.w > 0.5f) {
        ++tel.dynamicPrimitiveCount;
      } else {
        ++tel.staticPrimitiveCount;
      }
    }
    tel.primitiveCount = static_cast<uint32_t>(dst.size());
    if (tel.primitiveCount > 0u) {
      const double invN = 1.0 / static_cast<double>(tel.primitiveCount);
      tel.meanOpacity = static_cast<float>(opSum * invN);
      tel.meanConfidence = static_cast<float>(confSum * invN);
    }
  }

  std::vector<GaussianPrimitive3D> candidateScratch_;
};

}  // namespace cybercab::spatial
