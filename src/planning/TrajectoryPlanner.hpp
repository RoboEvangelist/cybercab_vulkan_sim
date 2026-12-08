#pragma once

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "planning/pipeline/IPlannerBackend.hpp"
#include "world/WorldEngine.hpp"
#include <memory>

namespace cybercab {

class TrajectoryPlanner {
public:
    explicit TrajectoryPlanner(const SimConfig& cfg);
    TrajectoryPlanner(const SimConfig& cfg,
                      std::unique_ptr<planning::IPlannerBackend> customBackend);

    void setBackend(std::unique_ptr<planning::IPlannerBackend> customBackend);
    void reset();
    const planning::IPlannerBackend* backend() const noexcept {
      return backend_.get();
    }

    // Zero-allocation hot-path planner writing into pre-allocated cmd
    void plan(WorldEngine& world, const PerceptionFrameOutput& perc, PlannerCommand& cmd) const;
    PlannerCommand plan(WorldEngine& world, const PerceptionFrameOutput& perc) const;

private:
    const SimConfig& cfg_;
    std::unique_ptr<planning::IPlannerBackend> backend_;
};

} // namespace cybercab
