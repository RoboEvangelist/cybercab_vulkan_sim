#pragma once
// v14 quintic lateral rollout candidate scorer delegating safety shield to QuinticRssSafety.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include "world/WorldEngine.hpp"
#include <vector>

namespace cybercab::planning {

class QuinticRssPolicy {
public:
  void init(const SimConfig& cfg);
  void reset();
  void plan(const SimConfig& cfg, WorldEngine& world,
            const PerceptionFrameOutput& perc, PlannerCommand& cmd);

private:
  std::vector<Vec3> corridorScratch_;
  std::vector<float> corridorArcScratch_;
  std::vector<Vec3> candCenterScratch_;
  std::vector<Vec3> candLeftScratch_;
  std::vector<spatial::RoadObstacleSample> candObsScratch_;
};

}  // namespace cybercab::planning
