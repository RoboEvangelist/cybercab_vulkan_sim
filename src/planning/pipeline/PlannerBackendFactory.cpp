#include "planning/pipeline/PlannerBackendFactory.hpp"
#include "core/BackendRegistry.hpp"
#include "planning/pipeline/PlannerBackendAdapters.hpp"

namespace cybercab::planning {
namespace {

BackendRegistry<PlannerBackendFactory::CreatorFn>& plannerRegistry() {
  static BackendRegistry<PlannerBackendFactory::CreatorFn> reg;
  return reg;
}

}  // namespace

void PlannerBackendFactory::registerBackend(const std::string& modeName,
                                            CreatorFn creator) {
  plannerRegistry().registerCreator(modeName, std::move(creator));
  SimConfig::registerCustomPlannerMode(modeName);
}

void PlannerBackendFactory::unregisterBackend(const std::string& modeName) {
  plannerRegistry().unregisterCreator(modeName);
  SimConfig::unregisterCustomPlannerMode(modeName);
}

std::unique_ptr<IPlannerBackend> PlannerBackendFactory::create(const SimConfig& cfg) {
  if (auto creator = plannerRegistry().findCreator(cfg.plannerMode)) {
    auto b = creator(cfg);
    if (b) b->init(cfg);
    return b;
  }
  std::unique_ptr<IPlannerBackend> backend;
  if (cfg.plannerMode == "autoreg" || (cfg.plannerMode == "auto" && cfg.isV15())) {
    backend = std::make_unique<AutoregressivePlannerAdapter>();
  } else {
    backend = std::make_unique<QuinticRssPlannerAdapter>();
  }
  backend->init(cfg);
  return backend;
}

}  // namespace cybercab::planning
