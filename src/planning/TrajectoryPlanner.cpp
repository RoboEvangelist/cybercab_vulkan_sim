#include "planning/TrajectoryPlanner.hpp"
#include "planning/v15/AutoregressivePolicy.hpp"

namespace cybercab {

TrajectoryPlanner::TrajectoryPlanner(const SimConfig& cfg) : cfg_(cfg) {
  quinticPolicy_.init(cfg);
}

void TrajectoryPlanner::plan(WorldEngine& world, const PerceptionFrameOutput& perc, PlannerCommand& cmd) const {
    if (cfg_.isV15()) {
        v15::AutoregressivePolicy::plan(cfg_, world, perc, cmd);
        return;
    }
    quinticPolicy_.plan(cfg_, world, perc, cmd);
}

PlannerCommand TrajectoryPlanner::plan(WorldEngine& world, const PerceptionFrameOutput& perc) const {
    PlannerCommand cmd;
    plan(world, perc, cmd);
    return cmd;
}

} // namespace cybercab
