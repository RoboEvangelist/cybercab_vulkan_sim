#include "perception/spatial/SpatialBackendFactory.hpp"
#include "core/BackendRegistry.hpp"
#include "perception/spatial/SpatialBackendAdapters.hpp"

namespace cybercab::spatial {
namespace {

BackendRegistry<SpatialBackendFactory::CreatorFn>& backendRegistry() {
  static BackendRegistry<SpatialBackendFactory::CreatorFn> r;
  return r;
}

}  // namespace

void SpatialBackendFactory::registerBackend(const std::string& modeName,
                                            CreatorFn creator) {
  backendRegistry().registerCreator(modeName, std::move(creator));
  SimConfig::registerCustomSpatialRepMode(modeName);
}

void SpatialBackendFactory::unregisterBackend(const std::string& modeName) {
  backendRegistry().unregisterCreator(modeName);
  SimConfig::unregisterCustomSpatialRepMode(modeName);
}

std::unique_ptr<ISpatialBackend> SpatialBackendFactory::create(
    const SimConfig& cfg, v15::GaussianWorldModel* v15World) {
  if (auto creator = backendRegistry().findCreator(cfg.spatialRepMode)) {
    return creator(cfg, v15World);
  }
  if (cfg.usesGaussianFormerStage()) {
    return std::make_unique<GaussianFormer3DBackendAdapter>(
      cfg.isPureGaussian());
  }
  if (cfg.isV15() && v15World != nullptr) {
    return std::make_unique<GaussianFormer2BackendAdapter>(
      *v15World, cfg.usesVoxelGrid());
  }
  return std::make_unique<VoxelGridBackendAdapter>();
}

const sota::GaussianFormer3DPipeline*
SpatialBackendFactory::tryGetGaussianFormer3D(
    const ISpatialBackend* backend) noexcept {
  const auto* gfAdapter =
    dynamic_cast<const GaussianFormer3DBackendAdapter*>(backend);
  return gfAdapter ? &gfAdapter->pipeline() : nullptr;
}

}  // namespace cybercab::spatial
