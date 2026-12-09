#pragma once
// FMEA boundary validators and sanitizers shared across all pluggable
// perception and planner stage contracts (allocation-free and deterministic).

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineTelemetry.hpp"
#include "world/WorldTypes.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cybercab::pipeline {

inline constexpr float kMinUnitScore = 0.0f;
inline constexpr float kMaxUnitScore = 1.0f;
inline constexpr float kMinYawSigmaRad = 0.0f;

inline bool isFiniteVec3(const Vec3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool isValidHalfExtents(const Vec3& he) noexcept {
  return isFiniteVec3(he) &&
         he.x > 1e-3f && he.y > 1e-3f && he.z > 1e-3f &&
         he.x <= 25.0f && he.y <= 25.0f && he.z <= 25.0f;
}

inline bool isValidDetection2D(const Detection2D& d) noexcept {
  return d.camIndex >= 0 && d.camIndex < 8 &&
         std::isfinite(d.cxNorm) && std::isfinite(d.cyNorm) &&
         std::isfinite(d.wNorm) && std::isfinite(d.hNorm) &&
         d.wNorm > 0.0f && d.hNorm > 0.0f &&
         std::isfinite(d.score) && d.score > 0.0f && d.score <= 1.0f &&
         std::isfinite(d.camPatchWeight) && std::isfinite(d.boxSigma) &&
         d.boxSigma >= 0.0f;
}

inline bool isValidDetection3D(const Detection3D& d) noexcept {
  return d.camIndex >= 0 && d.camIndex < 8 &&
         isFiniteVec3(d.worldPos) && isFiniteVec3(d.egoPos) &&
         isValidHalfExtents(d.halfExtents) &&
         std::isfinite(d.yaw) &&
         std::isfinite(d.yawSigmaRad) && d.yawSigmaRad >= kMinYawSigmaRad &&
         std::isfinite(d.shapeAxisConf) &&
         d.shapeAxisConf >= kMinUnitScore && d.shapeAxisConf <= kMaxUnitScore &&
         std::isfinite(d.rangeM) && d.rangeM >= 0.0f &&
         std::isfinite(d.score) && d.score > 0.0f && d.score <= 1.0f &&
         std::isfinite(d.camWeight) &&
         std::isfinite(d.epistemicSigma) && d.epistemicSigma >= 0.0f;
}

inline bool isValidTrack3D(const Track3D& t) noexcept {
  return t.trackId >= 0 && t.state != TrackState::Removed &&
         isFiniteVec3(t.worldPos) && isFiniteVec3(t.worldVel) &&
         isFiniteVec3(t.egoPos) && isValidHalfExtents(t.halfExtents) &&
         std::isfinite(t.yaw) &&
         std::isfinite(t.yawSigmaRad) && t.yawSigmaRad >= kMinYawSigmaRad &&
         std::isfinite(t.score) && t.score > 0.0f && t.score <= 1.0f &&
         std::isfinite(t.posSigmaM) && t.posSigmaM >= 0.0f;
}

inline bool isValidWorldGhost(const WorldGhost& g) noexcept {
  return spatial::isFiniteVec4(g.worldPosScale) &&
         spatial::isFiniteVec4(g.colorAlpha) &&
         spatial::isFiniteVec4(g.yawMeta) &&
         g.worldPosScale.w > 0.0f &&
         g.colorAlpha.w >= 0.0f && g.colorAlpha.w <= 1.0f;
}

inline uint32_t sanitizeSoilOutputs(const SimConfig& cfg,
                                    std::array<SoilCameraSummary, 8>& cams,
                                    std::vector<SoilPatchStats>& patches,
                                    float& fwdSigma) noexcept {
  uint32_t fixed = 0u;
  auto sanitizeVal = [&](float& v, float lo, float hi, float fallback) noexcept {
    if (!std::isfinite(v)) {
      v = fallback;
      ++fixed;
      return;
    }
    const float clamped = clampf(v, lo, hi);
    if (clamped != v) {
      v = clamped;
      ++fixed;
    }
  };
  for (int i = 0; i < 8; ++i) {
    auto& c = cams[static_cast<size_t>(i)];
    if (c.camIndex < 0 || c.camIndex >= 8) {
      c.camIndex = i;
      ++fixed;
    }
    sanitizeVal(c.meanSoilProb, 0.0f, 1.0f, 1.0f);
    sanitizeVal(c.tokenWeight, cfg.soilMinTokenWeight, 1.0f, cfg.soilMinTokenWeight);
    sanitizeVal(c.meanEpistemicVar, 0.0f, 10.0f, cfg.soilBaseEpistemicVar);
    sanitizeVal(c.meanEdge, 0.0f, 10.0f, 0.0f);
  }
  for (auto& p : patches) {
    sanitizeVal(p.soilProb, 0.0f, 1.0f, 1.0f);
    sanitizeVal(p.patchConfidence, cfg.soilMinTokenWeight, 1.0f, cfg.soilMinTokenWeight);
    sanitizeVal(p.epistemicVar, 0.0f, 10.0f, cfg.soilBaseEpistemicVar);
    sanitizeVal(p.meanEdge, 0.0f, 10.0f, 0.0f);
  }
  sanitizeVal(fwdSigma, 0.0f, 10.0f, 1.0f);
  return fixed;
}

inline bool sanitizeBevSummary(BevSummary& s) noexcept {
  bool fault = false;
  if (!std::isfinite(s.meanObservability)) { s.meanObservability = 0.0f; fault = true; }
  if (!std::isfinite(s.meanEpistemicVar)) { s.meanEpistemicVar = 1.0f; fault = true; }
  if (s.observedCells < 0) { s.observedCells = 0; fault = true; }
  return fault;
}

inline bool sanitizeV15Summary(V15PerceptionSummary& v) noexcept {
  if (!v.active) return false;
  bool fault = false;
  auto fix = [&](float& val, float fb) noexcept {
    if (!std::isfinite(val)) { val = fb; fault = true; }
  };
  fix(v.sirenConfidence, 0.0f);
  fix(v.sirenBearingRad, 0.0f);
  fix(v.sirenDopplerHz, 0.0f);
  fix(v.latentNovelty, 0.0f);
  fix(v.surpriseSigmaDelta, 0.0f);
  fix(v.staticSkipRatio, 0.0f);
  fix(v.tokenSparsityRatio, 0.0f);
  fix(v.kvCacheReuseRatio, 0.0f);
  fix(v.effectiveSpeedupX, 1.0f);
  fix(v.preferredLaneOffsetM, -1.95f);
  fix(v.rearClearanceM, 0.0f);
  fix(v.calibPitchDeg, 0.0f);
  fix(v.calibRollDeg, 0.0f);
  return fault;
}

inline bool sanitizeWorldModelSotaSummary(WorldModelSotaSummary& w) noexcept {
  if (!w.active) return false;
  const bool bad = !std::isfinite(w.recommendedLatM) ||
                   !std::isfinite(w.recommendedSpeedScale) ||
                   !std::isfinite(w.predSurprise) ||
                   !std::isfinite(w.surpriseSigmaDelta);
  if (bad) {
    w.fmeaFallbackTriggered = true;
    w.recommendedLatM = -1.95f;
    w.recommendedSpeedScale = 1.0f;
    w.predSurprise = 0.0f;
    w.surpriseSigmaDelta = 0.0f;
  }
  if (!std::isfinite(w.sigregLoss)) w.sigregLoss = 0.0f;
  if (!std::isfinite(w.latentNorm)) w.latentNorm = 0.0f;
  if (!std::isfinite(w.bestRolloutEnergy)) w.bestRolloutEnergy = 0.0f;
  if (!std::isfinite(w.macroSubgoalLatM)) w.macroSubgoalLatM = -1.95f;
  if (!std::isfinite(w.macroSubgoalSpeedMs)) w.macroSubgoalSpeedMs = 10.5f;
  return w.fmeaFallbackTriggered;
}

inline bool sanitizePlannerCommand(const SimConfig& cfg, const EgoState&,
                                   PlannerCommand& cmd) {
  bool trajBad = false;
  for (const auto& pt : cmd.optimalTrajectory) {
    if (!isFiniteVec3(pt)) { trajBad = true; break; }
  }
  const bool speedBad = !std::isfinite(cmd.targetSpeed) ||
                        (cmd.gear >= 0 ? (cmd.targetSpeed < 0.0f) : (cmd.targetSpeed > 0.0f));
  const bool scalarBad = speedBad ||
                         !std::isfinite(cmd.rssSafeDist) || cmd.rssSafeDist < 0.0f ||
                         !std::isfinite(cmd.minObstacleDist);
  const bool fault = trajBad || scalarBad;
  if (fault) {
    cmd.targetSpeed = 0.0f;
    cmd.aebActive = cfg.aebEnabled;
    cmd.gear = 1;
    cmd.behaviorState = cmd.aebActive ? "AEB_EMERGENCY_BRAKE" : "CRUISING";
    if (!std::isfinite(cmd.rssSafeDist) || cmd.rssSafeDist < 0.0f) cmd.rssSafeDist = cfg.rssDBufferM;
    if (!std::isfinite(cmd.minObstacleDist) || cmd.minObstacleDist < 0.0f) cmd.minObstacleDist = 0.0f;
    if (trajBad) cmd.optimalTrajectory.clear();
  }
  if (!std::isfinite(cmd.rssCarpetHalfWidth) || cmd.rssCarpetHalfWidth <= 0.0f) {
    cmd.rssCarpetHalfWidth = cfg.egoHx + 0.12f;
  }
  if (cmd.behaviorState.empty()) cmd.behaviorState = "CRUISING";
  return fault;
}

}  // namespace cybercab::pipeline
