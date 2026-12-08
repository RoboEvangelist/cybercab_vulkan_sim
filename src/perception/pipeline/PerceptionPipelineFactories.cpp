#include "perception/pipeline/PerceptionPipelineFactories.hpp"
#include "core/BackendRegistry.hpp"
#include "perception/pipeline/PerceptionStageAdapters.hpp"
#include "perception/pipeline/WorldModelStageAdapters.hpp"

namespace cybercab::pipeline {
namespace {

template <typename FactoryT>
BackendRegistry<typename FactoryT::CreatorFn>& stageRegistry() {
  static BackendRegistry<typename FactoryT::CreatorFn> reg;
  return reg;
}

}  // namespace

void SoilBackendFactory::registerBackend(const std::string& mode, CreatorFn creator) {
  stageRegistry<SoilBackendFactory>().registerCreator(mode, std::move(creator));
  SimConfig::registerCustomSoilMode(mode);
}
void SoilBackendFactory::unregisterBackend(const std::string& mode) {
  stageRegistry<SoilBackendFactory>().unregisterCreator(mode);
  SimConfig::unregisterCustomSoilMode(mode);
}
std::unique_ptr<ISoilBackend> SoilBackendFactory::create(const SimConfig& cfg) {
  if (auto fn = stageRegistry<SoilBackendFactory>().findCreator(cfg.soilMode)) {
    return fn(cfg);
  }
  return std::make_unique<GpuSoilDetectorAdapter>();
}
const SoilDetector* SoilBackendFactory::tryGetGpuSoilDetector(const ISoilBackend* b) noexcept {
  const auto* a = dynamic_cast<const GpuSoilDetectorAdapter*>(b);
  return a ? &a->soil() : nullptr;
}

void FrontEndBackendFactory::registerBackend(const std::string& mode, CreatorFn creator) {
  stageRegistry<FrontEndBackendFactory>().registerCreator(mode, std::move(creator));
  SimConfig::registerCustomFrontEndMode(mode);
}
void FrontEndBackendFactory::unregisterBackend(const std::string& mode) {
  stageRegistry<FrontEndBackendFactory>().unregisterCreator(mode);
  SimConfig::unregisterCustomFrontEndMode(mode);
}
std::unique_ptr<IFrontEndBackend> FrontEndBackendFactory::create(const SimConfig& cfg) {
  if (auto fn = stageRegistry<FrontEndBackendFactory>().findCreator(cfg.frontEndMode)) {
    return fn(cfg);
  }
  if (cfg.frontEndMode == "v15_photon_plucker" ||
      (cfg.frontEndMode == "auto" && cfg.isV15())) {
    return std::make_unique<V15FrontEndAdapter>();
  }
  return std::make_unique<NullFrontEndAdapter>();
}
const v15::V15Pipeline* FrontEndBackendFactory::tryGetV15(const IFrontEndBackend* b) noexcept {
  return b ? b->v15Pipeline() : nullptr;
}

void DetectorBackendFactory::registerBackend(const std::string& mode, CreatorFn creator) {
  stageRegistry<DetectorBackendFactory>().registerCreator(mode, std::move(creator));
  SimConfig::registerCustomDetectorMode(mode);
}
void DetectorBackendFactory::unregisterBackend(const std::string& mode) {
  stageRegistry<DetectorBackendFactory>().unregisterCreator(mode);
  SimConfig::unregisterCustomDetectorMode(mode);
}
std::unique_ptr<IDetectorBackend> DetectorBackendFactory::create(const SimConfig& cfg) {
  if (auto fn = stageRegistry<DetectorBackendFactory>().findCreator(cfg.detectorMode)) {
    return fn(cfg);
  }
  return std::make_unique<RtDetrDetectorAdapter>();
}
const BackboneRTDETR* DetectorBackendFactory::tryGetRtDetr(const IDetectorBackend* b) noexcept {
  const auto* a = dynamic_cast<const RtDetrDetectorAdapter*>(b);
  return a ? &a->rtdetr() : nullptr;
}

void TrackerBackendFactory::registerBackend(const std::string& mode, CreatorFn creator) {
  stageRegistry<TrackerBackendFactory>().registerCreator(mode, std::move(creator));
  SimConfig::registerCustomTrackerMode(mode);
}
void TrackerBackendFactory::unregisterBackend(const std::string& mode) {
  stageRegistry<TrackerBackendFactory>().unregisterCreator(mode);
  SimConfig::unregisterCustomTrackerMode(mode);
}
std::unique_ptr<ITrackerBackend> TrackerBackendFactory::create(const SimConfig& cfg) {
  if (auto fn = stageRegistry<TrackerBackendFactory>().findCreator(cfg.trackerMode)) {
    return fn(cfg);
  }
  return std::make_unique<ByteTrackBackendAdapter>();
}
const ByteTracker* TrackerBackendFactory::tryGetByteTracker(const ITrackerBackend* b) noexcept {
  const auto* a = dynamic_cast<const ByteTrackBackendAdapter*>(b);
  return a ? a->tracker() : nullptr;
}

void BevBackendFactory::registerBackend(const std::string& mode, CreatorFn creator) {
  stageRegistry<BevBackendFactory>().registerCreator(mode, std::move(creator));
  SimConfig::registerCustomBevMode(mode);
}
void BevBackendFactory::unregisterBackend(const std::string& mode) {
  stageRegistry<BevBackendFactory>().unregisterCreator(mode);
  SimConfig::unregisterCustomBevMode(mode);
}
std::unique_ptr<IBevBackend> BevBackendFactory::create(const SimConfig& cfg) {
  if (auto fn = stageRegistry<BevBackendFactory>().findCreator(cfg.bevMode)) {
    return fn(cfg);
  }
  return std::make_unique<BevFormerBackendAdapter>();
}
const BEVFormer* BevBackendFactory::tryGetBevFormer(const IBevBackend* b) noexcept {
  const auto* a = dynamic_cast<const BevFormerBackendAdapter*>(b);
  return a ? &a->bev() : nullptr;
}

void WorldModelBackendFactory::registerBackend(const std::string& mode, CreatorFn creator) {
  stageRegistry<WorldModelBackendFactory>().registerCreator(mode, std::move(creator));
  SimConfig::registerCustomWorldModelMode(mode);
}
void WorldModelBackendFactory::unregisterBackend(const std::string& mode) {
  stageRegistry<WorldModelBackendFactory>().unregisterCreator(mode);
  SimConfig::unregisterCustomWorldModelMode(mode);
}
std::unique_ptr<IWorldModelBackend> WorldModelBackendFactory::create(const SimConfig& cfg) {
  if (auto fn = stageRegistry<WorldModelBackendFactory>().findCreator(cfg.worldModelMode)) {
    return fn(cfg);
  }
  if (cfg.isLeWorldModel()) return std::make_unique<SotaWorldModelAdapter>(false);
  if (cfg.isHJepa()) return std::make_unique<SotaWorldModelAdapter>(true);
  return std::make_unique<KinematicGhostWorldModelAdapter>();
}
const WorldModel* WorldModelBackendFactory::tryGetGpuWorldModel(const IWorldModelBackend* b) noexcept {
  if (const auto* k = dynamic_cast<const KinematicGhostWorldModelAdapter*>(b)) return &k->gpuWorld();
  if (const auto* s = dynamic_cast<const SotaWorldModelAdapter*>(b)) return &s->gpuWorld();
  return nullptr;
}
const sota::LeWmLatentModel* WorldModelBackendFactory::tryGetLeWm(const IWorldModelBackend* b) noexcept {
  const auto* s = dynamic_cast<const SotaWorldModelAdapter*>(b);
  return s ? &s->lewm() : nullptr;
}
const sota::HJepaHierarchy* WorldModelBackendFactory::tryGetHJepa(const IWorldModelBackend* b) noexcept {
  const auto* s = dynamic_cast<const SotaWorldModelAdapter*>(b);
  return s ? s->hjepa() : nullptr;
}

}  // namespace cybercab::pipeline
