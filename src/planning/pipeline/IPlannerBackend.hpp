#pragma once
// Polymorphic motion planner interface and zero-alloc CRTP base enforcing
// output FMEA sanitization and deterministic stage telemetry across planners.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include "world/WorldEngine.hpp"
#include <chrono>

namespace cybercab::planning {

class IPlannerBackend {
public:
  virtual ~IPlannerBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual void init(const SimConfig& cfg) = 0;
  virtual void reset() = 0;
  virtual void plan(const SimConfig& cfg, WorldEngine& world,
                    const PerceptionFrameOutput& perc,
                    PlannerCommand& cmd) = 0;
};

template <typename Derived>
class PlannerBackendBase : public IPlannerBackend {
public:
  void init(const SimConfig& cfg) final { derived().onInit(cfg); }
  void reset() final { derived().onReset(); }

  void plan(const SimConfig& cfg, WorldEngine& world,
            const PerceptionFrameOutput& perc, PlannerCommand& cmd) final {
    const auto t0 = std::chrono::steady_clock::now();
    cmd.plannerBackend = {};
    derived().computePlan(cfg, world, perc, cmd);
    const bool fault = pipeline::sanitizePlannerCommand(cfg, world.ego(), cmd);
    cmd.plannerBackend = {
      true, backendId(),
      static_cast<uint32_t>(cmd.optimalTrajectory.size()),
      fault,
      std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count()};
  }

protected:
  void onInit(const SimConfig&) {}
  void onReset() {}
  void computePlan(const SimConfig&, WorldEngine&, const PerceptionFrameOutput&,
                   PlannerCommand&) {}

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
};

}  // namespace cybercab::planning
