#pragma once
// Built-in CRTP planner adapters wrapping v14 Quintic+RSS and v15 AutoregressivePolicy.

#include "planning/pipeline/IPlannerBackend.hpp"
#include "planning/pipeline/QuinticRssPolicy.hpp"
#include "planning/v15/AutoregressivePolicy.hpp"

namespace cybercab::planning {

class QuinticRssPlannerAdapter final
    : public PlannerBackendBase<QuinticRssPlannerAdapter> {
public:
  const char* backendId() const noexcept override { return "quintic_rss_v14"; }
  void onInit(const SimConfig& cfg) { policy_.init(cfg); }
  void onReset() { policy_.reset(); }
  void computePlan(const SimConfig& cfg, WorldEngine& world,
                   const PerceptionFrameOutput& perc, PlannerCommand& cmd) {
    policy_.plan(cfg, world, perc, cmd);
  }

private:
  QuinticRssPolicy policy_;
};

class AutoregressivePlannerAdapter final
    : public PlannerBackendBase<AutoregressivePlannerAdapter> {
public:
  const char* backendId() const noexcept override { return "autoreg_v15"; }
  void computePlan(const SimConfig& cfg, WorldEngine& world,
                   const PerceptionFrameOutput& perc, PlannerCommand& cmd) {
    v15::AutoregressivePolicy::plan(cfg, world, perc, cmd);
  }
};

}  // namespace cybercab::planning
