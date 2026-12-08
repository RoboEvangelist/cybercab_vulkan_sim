#include "perception/spatial/SpatialBackendFactory.hpp"
#include "perception/spatial/SpatialBackendAdapters.hpp"
#include <mutex>
#include <unordered_map>

namespace cybercab::spatial {
namespace {

std::mutex& registryMutex() {
  static std::mutex m;
  return m;
}

std::unordered_map<std::string, SpatialBackendFactory::CreatorFn>&
backendRegistry() {
  static std::unordered_map<std::string, SpatialBackendFactory::CreatorFn> r;
  return r;
}

}  // namespace

void SpatialBackendFactory::registerBackend(const std::string& modeName,
                                            CreatorFn creator) {
  if (modeName.empty() || !creator) return;
  {
    std::lock_guard<std::mutex> lock(registryMutex());
    backendRegistry()[modeName] = std::move(creator);
  }
  SimConfig::registerCustomSpatialRepMode(modeName);
}

void SpatialBackendFactory::unregisterBackend(const std::string& modeName) {
  {
    std::lock_guard<std::mutex> lock(registryMutex());
    backendRegistry().erase(modeName);
  }
  SimConfig::unregisterCustomSpatialRepMode(modeName);
}

std::unique_ptr<ISpatialBackend> SpatialBackendFactory::create(
    const SimConfig& cfg, v15::GaussianWorldModel* v15World) {
  {
    std::lock_guard<std::mutex> lock(registryMutex());
    const auto it = backendRegistry().find(cfg.spatialRepMode);
    if (it != backendRegistry().end()) {
      return it->second(cfg, v15World);
    }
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
