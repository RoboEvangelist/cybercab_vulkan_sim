#include "planning/TrajectoryPlanner.hpp"
#include "planning/pipeline/PlannerBackendFactory.hpp"
#include <utility>

namespace cybercab {

TrajectoryPlanner::TrajectoryPlanner(const SimConfig& cfg)
    : cfg_(cfg), backend_(planning::PlannerBackendFactory::create(cfg)) {}

TrajectoryPlanner::TrajectoryPlanner(
    const SimConfig& cfg,
    std::unique_ptr<planning::IPlannerBackend> customBackend)
    : cfg_(cfg), backend_(std::move(customBackend)) {
  if (!backend_) {
    backend_ = planning::PlannerBackendFactory::create(cfg_);
  } else {
    backend_->init(cfg_);
  }
}

void TrajectoryPlanner::setBackend(
    std::unique_ptr<planning::IPlannerBackend> customBackend) {
  backend_ = std::move(customBackend);
  if (!backend_) {
    backend_ = planning::PlannerBackendFactory::create(cfg_);
  } else {
    backend_->init(cfg_);
  }
}

void TrajectoryPlanner::reset() {
  if (backend_) backend_->reset();
}

void TrajectoryPlanner::plan(WorldEngine& world,
                             const PerceptionFrameOutput& perc,
                             PlannerCommand& cmd) const {
  if (backend_) {
    backend_->plan(cfg_, world, perc, cmd);
  }
}

PlannerCommand TrajectoryPlanner::plan(WorldEngine& world,
                                       const PerceptionFrameOutput& perc) const {
  PlannerCommand cmd;
  plan(world, perc, cmd);
  return cmd;
}

} // namespace cybercab
