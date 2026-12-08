#pragma once
// Uncertainty-aware RSS stopping-envelope safety evaluator for v14 quintic planner.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "world/WorldEngine.hpp"
#include <vector>

namespace cybercab::planning {

struct QuinticSafetyInput {
  const SimConfig& cfg;
  const EgoState& ego;
  const PerceptionFrameOutput& perc;
  const ClosedCatmullRomCurve3& centerline;
  float totalLoopLen = 1.0f;
  float loopU = 0.0f;
  float lookaheadDist = 18.0f;
  float currentLat = -1.9f;
  float bestTargetOffset = -1.9f;
  float bestLeadGap = 999.0f;
  float maxRoadKappa = 0.0f;
  float excessSigma = 0.0f;
  bool forwardRedundancyLost = false;
  bool degradedSoilCaution = false;
};

class QuinticRssSafety {
public:
  static void evaluate(WorldEngine& world, const QuinticSafetyInput& in,
                       std::vector<Vec3>& corridorScratch,
                       std::vector<float>& corridorArcScratch,
                       PlannerCommand& cmd);
};

}  // namespace cybercab::planning
