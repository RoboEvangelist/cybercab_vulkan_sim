#include "perception/metrics/ModuleQualityEvaluator.hpp"
#include "perception/HeadingMath.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include "perception/spatial/SpatialContract.hpp"
#include <json/json.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace cybercab::metrics {
namespace {

constexpr float kEntropyZeroEps = 1e-6f;
constexpr float kMinDtSec = 1e-4f;
constexpr float kMaxReasonableDtSec = 1.0f;
constexpr int kNumCams = 8;
constexpr float kMinSoilMonotonicProb = 0.45f;
constexpr float kMonotonicVarTol = 1e-3f;
constexpr float kMonotonicWeightTol = 0.05f;
constexpr float kMaxSpatialVoxHeightM = 4.5f;
constexpr float kMinSpatialPrimConf = 0.45f;
constexpr float kMinSignPoleSpatialConf = 0.40f;
constexpr float kVoxelGhostConfThresh = 0.45f;
constexpr float kMinDynamicGhostConf = 0.50f;
constexpr float kMinSignGhostConf = 0.45f;
constexpr float kGaussianIsDynThresh = 0.5f;
constexpr float kSignObbCheckPadM = 0.35f;
constexpr float kGhostMatchMaxDistM = 6.0f;
constexpr float kDefaultGhostHorizonSec = 0.5f;
constexpr float kHorizonArrivalPadFrac = 0.5f;
constexpr size_t kMaxPendingGhostPreds = 1024u;
constexpr float kMinMovingSpeedMs = 0.6f;
constexpr float kRssUnsafeFraction = 0.75f;
constexpr float kDefaultLaneCenterM = 1.90f;
constexpr float kStopLineApproachHalfZ = 6.0f;
constexpr float kStopLineFwdXMin = 0.5f;
constexpr float kStopLineTriggerPadM = 1.5f;
constexpr double kInitMinClearanceM = 999.0;
constexpr double kGateMarginMinDenom = 1e-3;
constexpr double kDefaultPerfectMargin = 1.0;
constexpr double kTwoSigmaMultiplier = 2.0;
constexpr double kF1Multiplier = 2.0;
constexpr int kJsonPrec = 4;
constexpr int kTableMarginPrec = 2;
constexpr int kTableAgePrec = 1;
constexpr int kTableGhostRatePrec = 3;

std::string fmtDbl(double v, int prec = kJsonPrec) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(prec) << v;
  return oss.str();
}

void recordGateMin(ModuleGateVerdict& v,
                   const std::string& name,
                   double actual,
                   double minReq) {
  ++v.checksRun;
  const double denom = std::max(kGateMarginMinDenom, std::abs(minReq));
  const double margin = (actual - minReq) / denom;
  v.worstNormalizedMargin = std::min(v.worstNormalizedMargin, margin);
  if (std::isfinite(actual) && actual >= minReq) {
    ++v.checksPassed;
  } else {
    v.passed = false;
    v.failedChecks.push_back(name + "=" + fmtDbl(actual) + "<" + fmtDbl(minReq));
  }
}

void recordGateMax(ModuleGateVerdict& v,
                   const std::string& name,
                   double actual,
                   double maxAllowed) {
  ++v.checksRun;
  const double denom = std::max(1.0, std::abs(maxAllowed));
  const double margin = (maxAllowed - actual) / denom;
  v.worstNormalizedMargin = std::min(v.worstNormalizedMargin, margin);
  if (std::isfinite(actual) && actual <= maxAllowed) {
    ++v.checksPassed;
  } else {
    v.passed = false;
    v.failedChecks.push_back(name + "=" + fmtDbl(actual) + ">" + fmtDbl(maxAllowed));
  }
}

void recordGateZeroUInt(ModuleGateVerdict& v,
                        const std::string& name,
                        uint32_t actual,
                        uint32_t maxAllowed) {
  ++v.checksRun;
  const double margin = static_cast<double>(static_cast<int64_t>(maxAllowed) -
                                            static_cast<int64_t>(actual));
  v.worstNormalizedMargin = std::min(v.worstNormalizedMargin, margin);
  if (actual <= maxAllowed) {
    ++v.checksPassed;
  } else {
    v.passed = false;
    v.failedChecks.push_back(name + "=" + std::to_string(actual) + ">" +
                             std::to_string(maxAllowed));
  }
}

void recordGateBool(ModuleGateVerdict& v, const std::string& name, bool ok) {
  ++v.checksRun;
  v.worstNormalizedMargin = std::min(v.worstNormalizedMargin, ok ? kDefaultPerfectMargin : -kDefaultPerfectMargin);
  if (ok) {
    ++v.checksPassed;
  } else {
    v.passed = false;
    v.failedChecks.push_back(name + "=false");
  }
}

float absYawDiff(float a, float b) noexcept {
  return (std::isfinite(a) && std::isfinite(b))
    ? std::abs(wrapAngle(a - b))
    : kPi;
}

float detMatchGateForClass(SemanticClass sem) noexcept {
  if (sem == SemanticClass::Pedestrian) return ModuleQualityEvaluator::kPedMatchGateM;
  if (sem == SemanticClass::SignalSign) return ModuleQualityEvaluator::kSignMatchGateM;
  return ModuleQualityEvaluator::kVehicleMatchGateM;
}

}  // namespace

float ModuleQualityEvaluator::binaryEntropyBits(float prob) noexcept {
  if (!std::isfinite(prob)) {
    return 0.0f;
  }
  const float p = clampf(prob, 0.0f, 1.0f);
  if (p <= kEntropyZeroEps || p >= (1.0f - kEntropyZeroEps)) {
    return 0.0f;
  }
  return -(p * std::log2(p) + (1.0f - p) * std::log2(1.0f - p));
}

float ModuleQualityEvaluator::multiclassNormalizedEntropy(const float* probs, size_t count) noexcept {
  if (!probs || count < 2u) {
    return 0.0f;
  }
  double sum = 0.0;
  for (size_t i = 0u; i < count; ++i) {
    if (std::isfinite(probs[i]) && probs[i] > 0.0f) {
      sum += static_cast<double>(probs[i]);
    }
  }
  if (sum <= static_cast<double>(kEntropyZeroEps)) {
    return 0.0f;
  }
  double h = 0.0;
  for (size_t i = 0u; i < count; ++i) {
    if (std::isfinite(probs[i]) && probs[i] > 0.0f) {
      const double pn = static_cast<double>(probs[i]) / sum;
      if (pn > static_cast<double>(kEntropyZeroEps)) {
        h -= pn * std::log2(pn);
      }
    }
  }
  const double maxH = std::log2(static_cast<double>(count));
  return (maxH > static_cast<double>(kEntropyZeroEps))
    ? clampf(static_cast<float>(h / maxH), 0.0f, 1.0f)
    : 0.0f;
}

bool ModuleQualityEvaluator::pointMatchesObb3D(const OBB& obb,
                                              float wx, float wy, float wz,
                                              float padXZ, float padY) noexcept {
  if (!std::isfinite(obb.cx) || !std::isfinite(obb.cy) || !std::isfinite(obb.cz) ||
      !std::isfinite(obb.hx) || !std::isfinite(obb.hy) || !std::isfinite(obb.hz) ||
      !std::isfinite(obb.yaw) || !std::isfinite(wx) || !std::isfinite(wy) ||
      !std::isfinite(wz)) {
    return false;
  }
  const float c = std::cos(obb.yaw);
  const float s = std::sin(obb.yaw);
  const float dx = wx - obb.cx;
  const float dz = wz - obb.cz;
  const float lx = dx * c - dz * s;
  const float lz = dx * s + dz * c;
  return std::abs(lx) <= (obb.hx + padXZ) &&
         std::abs(lz) <= (obb.hz + padXZ) &&
         std::abs(wy - obb.cy) <= (obb.hy + padY);
}

void ModuleQualityEvaluator::reset() {
  frameIdx_ = 0u;
  simTimeSec_ = 0.0f;
  soilId_ = "none";
  detectorId_ = "none";
  trackerId_ = "none";
  spatialId_ = "none";
  worldModelId_ = "none";
  plannerId_ = "none";

  soilPrecondViol_ = 0u;
  cleanSoilProbSum_ = 0.0;
  cleanSoilCnt_ = 0u;
  soiledSoilProbSum_ = 0.0;
  soiledSoilCnt_ = 0u;
  patchEntropySum_ = 0.0;
  highEntropyPatches_ = 0u;
  totalPatches_ = 0u;
  epistemicMonoViol_ = 0u;
  sanitizedFields_ = 0u;

  detPrecondViol_ = 0u;
  detVeh_ = {};
  detPed_ = {};
  detSig_ = {};

  trkPrecondViol_ = 0u;
  actorLifecycle_.clear();
  ghostTrackStreak_.clear();
  ghostTrackFrames_ = 0u;
  maxGhostTrackAgeFrames_ = 0u;
  trkGtObs_ = 0u;
  trkTp_ = 0u;
  trkFp_ = 0u;
  trkFn_ = 0u;
  trkIdsw_ = 0u;
  trkFrag_ = 0u;
  trkClsSwaps_ = 0u;
  trkDupGt_ = 0u;
  trkDistSumM_ = 0.0;
  trkVelSqErrSum_ = 0.0;
  trkYawErrSum_ = 0.0;
  trkHitsSum_ = 0.0;
  trkMatchedSamples_ = 0u;
  trkTwoSigmaOk_ = 0u;
  trkMaxLostSec_ = 0.0f;

  spaPrecondViol_ = 0u;
  spaDynGtObs_ = 0u;
  spaDynGtMatched_ = 0u;
  spaPoleGtObs_ = 0u;
  spaPoleGtMatched_ = 0u;
  spaOverhangGtObs_ = 0u;
  spaOverhangGtMatched_ = 0u;
  spaPoleErrSumM_ = 0.0;
  spaPoleErrCount_ = 0u;
  spaDynPrimTotal_ = 0u;
  spaDynPrimMatched_ = 0u;
  spaPrimTotal_ = 0u;
  spaGhostVeh_ = 0u;
  spaGhostPed_ = 0u;
  spaGhostSign_ = 0u;
  spaHighEntVox_ = 0u;
  spaVoxCount_ = 0u;
  spaBevObsSum_ = 0.0;

  pendingGhosts_.clear();
  wmFramesWithGhosts_ = 0u;
  wmEvalPairs_ = 0u;
  wmUnmatchedGhosts_ = 0u;
  wmSqErrSumM_ = 0.0;
  wmFmeaFallbacks_ = 0u;
  wmNonFiniteOutputs_ = 0u;

  plnSteps_ = 0u;
  plnPrecondViol_ = 0u;
  plnCollisions_ = 0u;
  plnMinClearanceM_ = kInitMinClearanceM;
  plnRssViolFrames_ = 0u;
  plnFalseAebFrames_ = 0u;
  plnRedLightViolFrames_ = 0u;
  plnLatJerkSum_ = 0.0;
  plnLaneSqErrSum_ = 0.0;
  plnDistTraveledM_ = 0.0;
  prevEgoPosX_ = 0.0f;
  hasPrevEgoPos_ = false;
  prevLatOffsetM_ = 0.0f;
  prevLatVelMs_ = 0.0f;
  prevLatAccelMs2_ = 0.0f;
  hasPrevLat_ = false;
}

void ModuleQualityEvaluator::recordFrame(const SimConfig& cfg,
                                         const WorldEngine& world,
                                         const PerceptionFrameOutput& perc,
                                         const PlannerCommand& cmd,
                                         float dtSec,
                                         bool hasTrueHazard) {
  const float safeDt = (std::isfinite(dtSec) && dtSec >= kMinDtSec && dtSec <= kMaxReasonableDtSec)
    ? dtSec
    : (1.0f / std::max(1.0f, cfg.controlHz));
  if (!std::isfinite(dtSec) || dtSec <= 0.0f) {
    ++detPrecondViol_;
    ++trkPrecondViol_;
    ++plnPrecondViol_;
  }
  simTimeSec_ += safeDt;

  if (perc.pipelineModules.active) {
    if (perc.pipelineModules.soil.active && perc.pipelineModules.soil.backendId) {
      soilId_ = perc.pipelineModules.soil.backendId;
      sanitizedFields_ += perc.pipelineModules.soil.rejectedInvalidCount;
    }
    if (perc.pipelineModules.detector.active && perc.pipelineModules.detector.backendId) {
      detectorId_ = perc.pipelineModules.detector.backendId;
    }
    if (perc.pipelineModules.tracker.active && perc.pipelineModules.tracker.backendId) {
      trackerId_ = perc.pipelineModules.tracker.backendId;
    }
    if (perc.pipelineModules.spatial.active && perc.pipelineModules.spatial.backendId) {
      spatialId_ = perc.pipelineModules.spatial.backendId;
    } else if (perc.spatialBackend.active && perc.spatialBackend.backendId) {
      spatialId_ = perc.spatialBackend.backendId;
    }
    if (perc.pipelineModules.worldModel.active && perc.pipelineModules.worldModel.backendId) {
      worldModelId_ = perc.pipelineModules.worldModel.backendId;
    }
  } else if (perc.spatialBackend.active && perc.spatialBackend.backendId) {
    spatialId_ = perc.spatialBackend.backendId;
  }
  if (cmd.plannerBackend.active && cmd.plannerBackend.backendId) {
    plannerId_ = cmd.plannerBackend.backendId;
  }

  // ---------------------------------------------------------------------------
  // 1. Soil & Front-End I/O verification
  // ---------------------------------------------------------------------------
  double maxCleanVar = -1.0;
  double minCleanWeight = 2.0;
  bool anyClean = false;
  for (int c = 0; c < kNumCams; ++c) {
    const auto& sc = perc.soilCameras[static_cast<size_t>(c)];
    if (!std::isfinite(sc.meanSoilProb) || !std::isfinite(sc.tokenWeight) ||
        !std::isfinite(sc.meanEpistemicVar) || sc.camIndex < 0 || sc.camIndex >= kNumCams) {
      ++soilPrecondViol_;
      continue;
    }
    const bool cfgSoiled = (static_cast<size_t>(c) < cfg.cameras.size()) && cfg.cameras[c].soiled;
    if (cfgSoiled) {
      soiledSoilProbSum_ += sc.meanSoilProb;
      ++soiledSoilCnt_;
    } else {
      cleanSoilProbSum_ += sc.meanSoilProb;
      ++cleanSoilCnt_;
      maxCleanVar = std::max(maxCleanVar, static_cast<double>(sc.meanEpistemicVar));
      minCleanWeight = std::min(minCleanWeight, static_cast<double>(sc.tokenWeight));
      anyClean = true;
    }
  }
  if (anyClean) {
    for (int c = 0; c < kNumCams && static_cast<size_t>(c) < cfg.cameras.size(); ++c) {
      if (!cfg.cameras[c].soiled) continue;
      const auto& sc = perc.soilCameras[static_cast<size_t>(c)];
      if (sc.meanSoilProb > kMinSoilMonotonicProb &&
          (sc.meanEpistemicVar + kMonotonicVarTol < maxCleanVar ||
           sc.tokenWeight > minCleanWeight + kMonotonicWeightTol)) {
        ++epistemicMonoViol_;
      }
    }
  }
  for (const auto& p : perc.soilPatches) {
    if (!std::isfinite(p.soilProb) || !std::isfinite(p.patchConfidence)) {
      ++soilPrecondViol_;
      continue;
    }
    const float hBits = binaryEntropyBits(p.soilProb);
    patchEntropySum_ += hBits;
    if (hBits >= kHighEntropyPatchBits) {
      ++highEntropyPatches_;
    }
    ++totalPatches_;
  }

  // ---------------------------------------------------------------------------
  // Collect ground truth OBBs within observable evaluation range
  // ---------------------------------------------------------------------------
  const EgoState& ego = world.ego();
  const auto allDynGt = world.dynamicGroundTruthOBBs();
  std::vector<OBB> visVehGt, visPedGt, visSigGt, allKnownGt;
  std::vector<OBB> visPoleStaticGt, visOverhangGt;
  allKnownGt.reserve(allDynGt.size() + world.staticOBBs().size());
  for (const auto& g : allDynGt) {
    allKnownGt.push_back(g);
    const float dist = std::hypot(g.cx - ego.pos.x, g.cz - ego.pos.z);
    if (dist <= kDefaultEvalRangeM) {
      if (g.semantic == SemanticClass::Vehicle) visVehGt.push_back(g);
      else if (g.semantic == SemanticClass::Pedestrian) visPedGt.push_back(g);
    }
  }
  for (const auto& s : world.staticOBBs()) {
    allKnownGt.push_back(s);
    const float dist = std::hypot(s.cx - ego.pos.x, s.cz - ego.pos.z);
    if (dist <= kDefaultEvalRangeM) {
      if (s.semantic == SemanticClass::SignalSign) {
        visSigGt.push_back(s);
        visPoleStaticGt.push_back(s);
      } else if (s.semantic == SemanticClass::Overhang) {
        visOverhangGt.push_back(s);
      } else if (s.id.rfind("GANTRY_LEG", 0) == 0) {
        visPoleStaticGt.push_back(s);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Detector per-class I/O precision, recall, F1, RMSE, yaw MAE, ECE & ghosts
  // ---------------------------------------------------------------------------
  for (const auto& d : perc.detections3D) {
    if (!pipeline::isValidDetection3D(d)) {
      ++detPrecondViol_;
    }
  }
  auto evalDetectorClass = [&](SemanticClass cls,
                               const std::vector<OBB>& clsGt,
                               ClassDetAccum& acc) {
    const float gateM = detMatchGateForClass(cls);
    acc.gtObs += static_cast<uint32_t>(clsGt.size());
    std::vector<uint8_t> gtUsed(clsGt.size(), 0u);
    uint32_t matchedThisFrame = 0u;

    for (const auto& d : perc.detections3D) {
      if (d.semantic != cls || !std::isfinite(d.rangeM) || d.rangeM > kDefaultEvalRangeM) {
        continue;
      }
      if (!pipeline::isValidDetection3D(d)) {
        continue;
      }
      ++acc.totalDets;
      if (d.epistemicSigma >= kHighUncertaintyDetSigmaM) {
        ++acc.highUncDets;
      }

      int bestIdx = -1;
      float bestDist = gateM;
      for (size_t gi = 0u; gi < clsGt.size(); ++gi) {
        if (gtUsed[gi] != 0u) continue;
        const float dist = std::hypot(d.worldPos.x - clsGt[gi].cx, d.worldPos.z - clsGt[gi].cz);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = static_cast<int>(gi);
        }
      }
      const bool correctMatch = (bestIdx >= 0);
      if (correctMatch) {
        gtUsed[static_cast<size_t>(bestIdx)] = 1u;
        ++acc.tp;
        ++matchedThisFrame;
        acc.sqErrSum += static_cast<double>(bestDist) * static_cast<double>(bestDist);
        acc.yawErrSum += static_cast<double>(absYawDiff(d.yaw, clsGt[bestIdx].yaw));
        ++acc.poseSamples;
      } else {
        // Check if it was a wrong-class detection on another real GT object vs empty-space ghost
        bool hitOtherClassGt = false;
        for (const auto& g : allDynGt) {
          if (g.semantic == cls) continue;
          const float dOther = std::hypot(d.worldPos.x - g.cx, d.worldPos.z - g.cz);
          if (dOther < gateM) {
            hitOtherClassGt = true;
            break;
          }
        }
        if (hitOtherClassGt) {
          ++acc.confusions;
        }
        ++acc.fpGhost;
      }

      const float conf = clampf(d.score, 0.0f, 1.0f);
      const int bin = std::min(kEceBins - 1, static_cast<int>(conf * static_cast<float>(kEceBins)));
      ++acc.eceCnt[static_cast<size_t>(bin)];
      acc.eceConfSum[static_cast<size_t>(bin)] += conf;
      if (correctMatch) {
        ++acc.eceCorrectSum[static_cast<size_t>(bin)];
      }
      ++acc.eceTotal;
    }
    acc.fn += static_cast<uint32_t>(clsGt.size()) - matchedThisFrame;
  };

  evalDetectorClass(SemanticClass::Vehicle, visVehGt, detVeh_);
  evalDetectorClass(SemanticClass::Pedestrian, visPedGt, detPed_);
  evalDetectorClass(SemanticClass::SignalSign, visSigGt, detSig_);

  // ---------------------------------------------------------------------------
  // 3. Tracker existence, detection-age, lifecycle & ghost-persistence metrics
  // ---------------------------------------------------------------------------
  for (const auto& tr : perc.tracks) {
    if (!pipeline::isValidTrack3D(tr)) {
      ++trkPrecondViol_;
    }
    if (tr.state == TrackState::Lost && std::isfinite(tr.timeSinceUpdateSec)) {
      trkMaxLostSec_ = std::max(trkMaxLostSec_, tr.timeSinceUpdateSec);
    }
  }

  std::vector<OBB> visDynGt;
  visDynGt.reserve(visVehGt.size() + visPedGt.size());
  visDynGt.insert(visDynGt.end(), visVehGt.begin(), visVehGt.end());
  visDynGt.insert(visDynGt.end(), visPedGt.begin(), visPedGt.end());
  trkGtObs_ += static_cast<uint32_t>(visDynGt.size());

  std::vector<uint8_t> trackUsed(perc.tracks.size(), 0u);
  for (size_t ti = 0u; ti < perc.tracks.size(); ++ti) {
    if (perc.tracks[ti].semantic == SemanticClass::SignalSign ||
        perc.tracks[ti].semantic == SemanticClass::Static) {
      trackUsed[ti] = 1u;
    }
  }

  std::unordered_map<std::string, uint32_t> gtMatchCounts;
  for (const auto& g : visDynGt) {
    auto& life = actorLifecycle_[g.id];
    if (life.visibleFrames == 0u) {
      life.firstVisibleFrame = frameIdx_;
    }
    ++life.visibleFrames;

    const float baseGate = detMatchGateForClass(g.semantic) + kTrackMatchPadM;
    int bestTi = -1;
    float bestDist = baseGate;
    for (size_t ti = 0u; ti < perc.tracks.size(); ++ti) {
      if (trackUsed[ti] != 0u || !pipeline::isValidTrack3D(perc.tracks[ti])) {
        continue;
      }
      const float dist =
        std::hypot(perc.tracks[ti].worldPos.x - g.cx, perc.tracks[ti].worldPos.z - g.cz);
      if (dist < bestDist) {
        bestDist = dist;
        bestTi = static_cast<int>(ti);
      }
    }

    if (bestTi < 0) {
      ++trkFn_;
      if (life.wasTrackedLastFrame) {
        ++trkFrag_;
        life.wasTrackedLastFrame = false;
      }
      continue;
    }

    trackUsed[static_cast<size_t>(bestTi)] = 1u;
    const Track3D& tr = perc.tracks[static_cast<size_t>(bestTi)];
    ++gtMatchCounts[g.id];
    ++trkTp_;
    trkDistSumM_ += bestDist;
    const float dvx = tr.worldVel.x - g.vx;
    const float dvz = tr.worldVel.z - g.vz;
    trkVelSqErrSum_ += static_cast<double>(dvx * dvx + dvz * dvz);
    trkYawErrSum_ += static_cast<double>(absYawDiff(tr.yaw, g.yaw));
    trkHitsSum_ += static_cast<double>(std::max(0, tr.hits));
    ++trkMatchedSamples_;
    if (bestDist <= kTwoSigmaMultiplier * std::max(kGateMarginMinDenom, static_cast<double>(tr.posSigmaM))) {
      ++trkTwoSigmaOk_;
    }

    if (!life.everDetected) {
      life.everDetected = true;
      life.firstDetectedFrame = frameIdx_;
    }
    ++life.detectedFrames;
    if (tr.state == TrackState::Tracked) {
      if (!life.everConfirmed) {
        life.everConfirmed = true;
        life.firstConfirmedFrame = frameIdx_;
      }
      ++life.confirmedFrames;
    }
    if (life.lastTrackId >= 0 && life.lastTrackId != tr.trackId) {
      ++trkIdsw_;
    }
    if (life.lastSem != SemanticClass::Empty && life.lastSem != tr.semantic) {
      ++trkClsSwaps_;
    }
    if (life.wasTrackedLastFrame && tr.state == TrackState::Lost) {
      ++trkFrag_;
    }
    life.lastTrackId = tr.trackId;
    life.lastSem = tr.semantic;
    life.wasTrackedLastFrame = (tr.state == TrackState::Tracked);
  }

  for (const auto& kv : gtMatchCounts) {
    if (kv.second > 1u) {
      trkDupGt_ += (kv.second - 1u);
    }
  }

  // Evaluate unmatched non-static tracks for false-positive ghosts and ghost persistence age
  std::unordered_map<int, bool> activeGhostIds;
  for (size_t ti = 0u; ti < perc.tracks.size(); ++ti) {
    if (trackUsed[ti] != 0u) continue;
    const Track3D& tr = perc.tracks[ti];
    if (!pipeline::isValidTrack3D(tr)) continue;
    if (std::hypot(tr.egoPos.x, tr.egoPos.y) > kDefaultEvalRangeM) continue;
    float minDist = kInitMinClearanceM;
    for (const auto& g : allDynGt) {
      minDist = std::min(minDist, std::hypot(tr.worldPos.x - g.cx, tr.worldPos.z - g.cz));
    }
    if (minDist > kGhostTrackClearanceM) {
      ++trkFp_;
      ++ghostTrackFrames_;
      activeGhostIds[tr.trackId] = true;
      const uint32_t streak = ++ghostTrackStreak_[tr.trackId];
      maxGhostTrackAgeFrames_ = std::max(maxGhostTrackAgeFrames_, streak);
    }
  }
  for (auto it = ghostTrackStreak_.begin(); it != ghostTrackStreak_.end();) {
    if (activeGhostIds.count(it->first) == 0u) {
      it = ghostTrackStreak_.erase(it);
    } else {
      ++it;
    }
  }

  // ---------------------------------------------------------------------------
  // 4. Spatial 3D Voxels / Gaussians I/O (Road Users, Poles/Signs, Overhangs & Ghosts)
  // ---------------------------------------------------------------------------
  spaBevObsSum_ += static_cast<double>(clampf(perc.bevSummary.meanObservability, 0.0f, 1.0f));
  if (!std::isfinite(perc.bevSummary.meanObservability) ||
      !std::isfinite(perc.bevSummary.meanEpistemicVar)) {
    ++spaPrecondViol_;
  }
  const bool useVoxels = !perc.activeVoxels.empty();

  auto visitsDynamicGt = [&](const OBB& g) -> bool {
    if (useVoxels) {
      for (const auto& v : perc.activeVoxels) {
        if (v.confidence < kMinSpatialPrimConf || v.wy > kMaxSpatialVoxHeightM) continue;
        if ((v.sem == SemanticClass::Vehicle || v.sem == SemanticClass::Pedestrian) &&
            pointMatchesObb3D(g, v.wx, v.wy, v.wz, kSpatialMatchPadXZM, kSpatialMatchPadYM)) {
          return true;
        }
      }
      return false;
    }
    for (const auto& gs : perc.spatialGaussians()) {
      if (!spatial::isValidGaussianPrimitive(gs) || gs.colorConf.w < kMinSpatialPrimConf) continue;
      if (gs.velYaw.w > kGaussianIsDynThresh &&
          pointMatchesObb3D(g, gs.meanOpacity.x, gs.meanOpacity.y, gs.meanOpacity.z,
                            kSpatialMatchPadXZM, kSpatialMatchPadYM)) {
        return true;
      }
    }
    return false;
  };

  for (const auto& g : visDynGt) {
    ++spaDynGtObs_;
    if (visitsDynamicGt(g)) ++spaDynGtMatched_;
  }

  auto visitStaticStructGt = [&](const OBB& g, bool& matched, float& minErrM) {
    matched = false;
    minErrM = kInitMinClearanceM;
    if (useVoxels) {
      for (const auto& v : perc.activeVoxels) {
        if (v.confidence < kMinSignPoleSpatialConf) continue;
        if ((v.sem == SemanticClass::SignalSign || v.sem == SemanticClass::Static ||
             v.sem == SemanticClass::Overhang) &&
            pointMatchesObb3D(g, v.wx, v.wy, v.wz, kStaticPoleMatchPadXZM, kStaticPoleMatchPadYM)) {
          matched = true;
          minErrM = std::min(minErrM, std::hypot(v.wx - g.cx, v.wz - g.cz));
        }
      }
      return;
    }
    for (const auto& gs : perc.spatialGaussians()) {
      if (!spatial::isValidGaussianPrimitive(gs) || gs.colorConf.w < kMinSignPoleSpatialConf) continue;
      const auto sem =
        static_cast<SemanticClass>(static_cast<int>(std::lround(gs.scaleSem.w)));
      if ((sem == SemanticClass::SignalSign || sem == SemanticClass::Static ||
           sem == SemanticClass::Overhang) &&
          pointMatchesObb3D(g, gs.meanOpacity.x, gs.meanOpacity.y, gs.meanOpacity.z,
                            kStaticPoleMatchPadXZM, kStaticPoleMatchPadYM)) {
        matched = true;
        minErrM = std::min(minErrM, std::hypot(gs.meanOpacity.x - g.cx, gs.meanOpacity.z - g.cz));
      }
    }
  };

  for (const auto& g : visPoleStaticGt) {
    ++spaPoleGtObs_;
    bool matched = false;
    float errM = 0.0f;
    visitStaticStructGt(g, matched, errM);
    if (matched) {
      ++spaPoleGtMatched_;
      spaPoleErrSumM_ += static_cast<double>(errM);
      ++spaPoleErrCount_;
    }
  }
  for (const auto& g : visOverhangGt) {
    ++spaOverhangGtObs_;
    bool matched = false;
    float errM = 0.0f;
    visitStaticStructGt(g, matched, errM);
    if (matched) ++spaOverhangGtMatched_;
  }

  auto matchesAnyGt = [&](float wx, float wy, float wz, SemanticClass sem, bool dynOnly) -> bool {
    const auto& srcList = dynOnly ? visDynGt : allKnownGt;
    for (const auto& g : srcList) {
      if (sem == SemanticClass::SignalSign && g.semantic != SemanticClass::SignalSign) {
        if (pointMatchesObb3D(g, wx, wy, wz, kSignObbCheckPadM, kSpatialMatchPadYM)) {
          return true;
        }
        continue;
      }
      if (pointMatchesObb3D(g, wx, wy, wz, kSpatialMatchPadXZM, kSpatialMatchPadYM)) {
        return true;
      }
    }
    return false;
  };

  if (useVoxels) {
    for (const auto& v : perc.activeVoxels) {
      if (!std::isfinite(v.wx) || !std::isfinite(v.wy) || !std::isfinite(v.wz) ||
          !std::isfinite(v.confidence)) {
        ++spaPrecondViol_;
        continue;
      }
      ++spaPrimTotal_;
      ++spaVoxCount_;
      if (binaryEntropyBits(v.confidence) >= kHighEntropyPatchBits) {
        ++spaHighEntVox_;
      }
      if (v.sem == SemanticClass::Vehicle || v.sem == SemanticClass::Pedestrian) {
        if (v.confidence >= kMinDynamicGhostConf) {
          ++spaDynPrimTotal_;
          if (matchesAnyGt(v.wx, v.wy, v.wz, v.sem, true)) {
            ++spaDynPrimMatched_;
          } else if (v.confidence >= kVoxelGhostConfThresh) {
            if (v.sem == SemanticClass::Vehicle) ++spaGhostVeh_;
            else ++spaGhostPed_;
          }
        }
      } else if (v.sem == SemanticClass::SignalSign && v.confidence >= kMinSignGhostConf) {
        if (!matchesAnyGt(v.wx, v.wy, v.wz, SemanticClass::SignalSign, false)) {
          ++spaGhostSign_;
        }
      }
    }
  } else {
    for (const auto& gs : perc.spatialGaussians()) {
      if (!spatial::isValidGaussianPrimitive(gs)) {
        ++spaPrecondViol_;
        continue;
      }
      ++spaPrimTotal_;
      const auto sem =
        static_cast<SemanticClass>(static_cast<int>(std::lround(gs.scaleSem.w)));
      const bool isDyn = (gs.velYaw.w > kGaussianIsDynThresh);
      if (sem == SemanticClass::Vehicle || sem == SemanticClass::Pedestrian || isDyn) {
        if (gs.colorConf.w >= kMinDynamicGhostConf) {
          ++spaDynPrimTotal_;
          if (matchesAnyGt(gs.meanOpacity.x, gs.meanOpacity.y, gs.meanOpacity.z, sem, true)) {
            ++spaDynPrimMatched_;
          } else {
            if (sem == SemanticClass::Pedestrian) ++spaGhostPed_;
            else ++spaGhostVeh_;
          }
        }
      } else if (sem == SemanticClass::SignalSign && gs.colorConf.w >= kMinSignGhostConf) {
        if (!matchesAnyGt(gs.meanOpacity.x, gs.meanOpacity.y, gs.meanOpacity.z,
                          SemanticClass::SignalSign, false)) {
          ++spaGhostSign_;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 5. World Model Rollout Ghosts verification against realized future GT
  // ---------------------------------------------------------------------------
  if (perc.worldModelSota.active) {
    if (perc.worldModelSota.fmeaFallbackTriggered) ++wmFmeaFallbacks_;
    if (!std::isfinite(perc.worldModelSota.predSurprise) ||
        !std::isfinite(perc.worldModelSota.recommendedLatM) ||
        !std::isfinite(perc.worldModelSota.recommendedSpeedScale)) {
      ++wmNonFiniteOutputs_;
    }
  }
  while (!pendingGhosts_.empty() &&
         simTimeSec_ + kHorizonArrivalPadFrac * safeDt >= pendingGhosts_.front().targetSimTimeSec) {
    const PendingGhostPred pred = pendingGhosts_.front();
    pendingGhosts_.pop_front();
    float minD = kInitMinClearanceM;
    for (const auto& g : allDynGt) {
      minD = std::min(minD, std::hypot(pred.wx - g.cx, pred.wz - g.cz));
    }
    ++wmEvalPairs_;
    if (minD <= kGhostMatchMaxDistM) {
      wmSqErrSumM_ += static_cast<double>(minD) * static_cast<double>(minD);
    } else {
      ++wmUnmatchedGhosts_;
      wmSqErrSumM_ += static_cast<double>(kGhostMatchMaxDistM) *
                      static_cast<double>(kGhostMatchMaxDistM);
    }
  }
  if (!perc.worldGhosts.empty()) {
    ++wmFramesWithGhosts_;
    for (const auto& wg : perc.worldGhosts) {
      if (!pipeline::isValidWorldGhost(wg)) {
        ++wmNonFiniteOutputs_;
        continue;
      }
      if (pendingGhosts_.size() >= kMaxPendingGhostPreds) {
        pendingGhosts_.pop_front();
      }
      const float horizonSec =
        (wg.yawMeta.y > kMinDtSec) ? wg.yawMeta.y : kDefaultGhostHorizonSec;
      pendingGhosts_.push_back({simTimeSec_ + horizonSec, wg.worldPosScale.x, wg.worldPosScale.z});
    }
  }

  // ---------------------------------------------------------------------------
  // 6. Planner decision & mission metrics
  // ---------------------------------------------------------------------------
  ++plnSteps_;
  if (!std::isfinite(cmd.targetSpeed) || !std::isfinite(cmd.rssSafeDist) ||
      !std::isfinite(cmd.minObstacleDist)) {
    ++plnPrecondViol_;
  }
  if (world.lastContact().occurred) {
    ++plnCollisions_;
  }
  double trueMinClearM = kInitMinClearanceM;
  const OBB egoObb = world.getEgoWorldOBB();
  for (const auto& g : allDynGt) {
    const float centerDist = std::hypot(g.cx - egoObb.cx, g.cz - egoObb.cz);
    const double edgeGap = std::max(
      0.0, static_cast<double>(centerDist - (egoObb.hz + g.hz)));
    trueMinClearM = std::min(trueMinClearM, edgeGap);
  }
  plnMinClearanceM_ = std::min(plnMinClearanceM_, trueMinClearM);

  if (ego.speed > kMinMovingSpeedMs && cmd.targetSpeed > ego.speed &&
      trueMinClearM < static_cast<double>(kRssUnsafeFraction * cmd.rssSafeDist) &&
      !cmd.aebActive) {
    ++plnRssViolFrames_;
  }
  if (cmd.aebActive && !hasTrueHazard) {
    ++plnFalseAebFrames_;
  }
  if (hasPrevEgoPos_ &&
      prevEgoPosX_ <= WorldEngine::kStopLineX &&
      ego.pos.x > WorldEngine::kStopLineX &&
      ego.pos.x <= WorldEngine::kStopLineX + kStopLineTriggerPadM &&
      std::abs(ego.pos.z - WorldEngine::kLoopHalfZ) <= kStopLineApproachHalfZ &&
      std::sin(ego.yaw) > kStopLineFwdXMin &&
      ego.speed > kMinMovingSpeedMs) {
    const int egoLane = (ego.currentLateralOffset >= 0.0f) ? 1 : 0;
    if (world.signalPhaseForLane(egoLane) == SignalPhase::Red) {
      ++plnRedLightViolFrames_;
    }
  }
  prevEgoPosX_ = ego.pos.x;
  hasPrevEgoPos_ = true;

  if (hasPrevLat_) {
    const float vLat = (ego.currentLateralOffset - prevLatOffsetM_) / safeDt;
    const float aLat = (vLat - prevLatVelMs_) / safeDt;
    plnLatJerkSum_ += static_cast<double>(std::abs(aLat - prevLatAccelMs2_) / safeDt);
    prevLatVelMs_ = vLat;
    prevLatAccelMs2_ = aLat;
  }
  prevLatOffsetM_ = ego.currentLateralOffset;
  hasPrevLat_ = true;

  const double latErr =
    std::abs(std::abs(static_cast<double>(ego.currentLateralOffset)) - kDefaultLaneCenterM);
  plnLaneSqErrSum_ += latErr * latErr;
  plnDistTraveledM_ += std::max(0.0, static_cast<double>(ego.speed)) * static_cast<double>(safeDt);

  ++frameIdx_;
}

ClassDetectionMetrics ModuleQualityEvaluator::finalizeClassMetrics(const ClassDetAccum& acc) {
  ClassDetectionMetrics m{};
  m.gtCount = acc.gtObs;
  m.tp = acc.tp;
  m.fpGhostCount = acc.fpGhost;
  m.fn = acc.fn;
  m.classConfusions = acc.confusions;
  const uint32_t precDenom = acc.tp + acc.fpGhost;
  const uint32_t recDenom = acc.tp + acc.fn;
  m.precision = (precDenom > 0u) ? (static_cast<double>(acc.tp) / precDenom) : 1.0;
  m.recall = (recDenom > 0u) ? (static_cast<double>(acc.tp) / recDenom) : 1.0;
  m.f1 = (m.precision + m.recall > 0.0)
    ? (kF1Multiplier * m.precision * m.recall / (m.precision + m.recall))
    : 0.0;
  m.posRmseM = (acc.poseSamples > 0u)
    ? std::sqrt(acc.sqErrSum / static_cast<double>(acc.poseSamples))
    : 0.0;
  m.yawMaeRad = (acc.poseSamples > 0u)
    ? (acc.yawErrSum / static_cast<double>(acc.poseSamples))
    : 0.0;
  if (acc.eceTotal > 0u) {
    double eceSum = 0.0;
    for (int b = 0; b < kEceBins; ++b) {
      if (acc.eceCnt[static_cast<size_t>(b)] > 0u) {
        eceSum += std::abs(static_cast<double>(acc.eceCorrectSum[static_cast<size_t>(b)]) -
                           acc.eceConfSum[static_cast<size_t>(b)]);
      }
    }
    m.ece = eceSum / static_cast<double>(acc.eceTotal);
  }
  m.highUncertaintyRatio = (acc.totalDets > 0u)
    ? (static_cast<double>(acc.highUncDets) / static_cast<double>(acc.totalDets))
    : 0.0;
  return m;
}

PipelineQualityScorecard ModuleQualityEvaluator::finalize(const SimConfig&,
                                                          bool missionCompleted,
                                                          const ModuleQualitySla& sla) const {
  PipelineQualityScorecard sc{};

  sc.soil.framesEvaluated = frameIdx_;
  sc.soil.preconditionViolations = soilPrecondViol_;
  sc.soil.cleanCamObsCount = cleanSoilCnt_;
  sc.soil.soiledCamObsCount = soiledSoilCnt_;
  sc.soil.cleanCamMeanSoilProb =
    (cleanSoilCnt_ > 0u) ? (cleanSoilProbSum_ / static_cast<double>(cleanSoilCnt_)) : 0.0;
  sc.soil.soiledCamMeanSoilProb =
    (soiledSoilCnt_ > 0u) ? (soiledSoilProbSum_ / static_cast<double>(soiledSoilCnt_)) : 0.0;
  sc.soil.meanPatchEntropyBits =
    (totalPatches_ > 0u) ? (patchEntropySum_ / static_cast<double>(totalPatches_)) : 0.0;
  sc.soil.highEntropyPatchRatio =
    (totalPatches_ > 0u)
      ? (static_cast<double>(highEntropyPatches_) / static_cast<double>(totalPatches_))
      : 0.0;
  sc.soil.epistemicMonotonicityViolations = epistemicMonoViol_;
  sc.soil.sanitizedFieldCount = sanitizedFields_;

  sc.detector.preconditionViolations = detPrecondViol_;
  sc.detector.vehicle = finalizeClassMetrics(detVeh_);
  sc.detector.pedestrian = finalizeClassMetrics(detPed_);
  sc.detector.signalSign = finalizeClassMetrics(detSig_);
  sc.detector.totalEmptySpaceGhosts =
    detVeh_.fpGhost + detPed_.fpGhost + detSig_.fpGhost;

  sc.tracker.preconditionViolations = trkPrecondViol_;
  sc.tracker.uniqueGtActorsSeen = static_cast<uint32_t>(actorLifecycle_.size());
  double ttfdSum = 0.0;
  double maxTtfd = 0.0;
  double confirmAgeSum = 0.0;
  uint32_t totalVisFrames = 0u;
  uint32_t totalTrackedFrames = 0u;
  for (const auto& kv : actorLifecycle_) {
    const auto& life = kv.second;
    totalVisFrames += life.visibleFrames;
    totalTrackedFrames += life.confirmedFrames;
    if (life.everDetected) {
      ++sc.tracker.uniqueGtActorsDetected;
      const double age = static_cast<double>(life.firstDetectedFrame - life.firstVisibleFrame);
      ttfdSum += age;
      maxTtfd = std::max(maxTtfd, age);
    }
    if (life.everConfirmed) {
      ++sc.tracker.uniqueGtActorsConfirmed;
      confirmAgeSum += static_cast<double>(life.firstConfirmedFrame - life.firstVisibleFrame);
    }
  }
  sc.tracker.meanFirstDetectAgeFrames = (sc.tracker.uniqueGtActorsDetected > 0u)
    ? (ttfdSum / static_cast<double>(sc.tracker.uniqueGtActorsDetected))
    : 0.0;
  sc.tracker.maxFirstDetectAgeFrames = maxTtfd;
  sc.tracker.meanConfirmAgeFrames = (sc.tracker.uniqueGtActorsConfirmed > 0u)
    ? (confirmAgeSum / static_cast<double>(sc.tracker.uniqueGtActorsConfirmed))
    : 0.0;
  sc.tracker.existenceRecall = (totalVisFrames > 0u)
    ? (static_cast<double>(totalTrackedFrames) / static_cast<double>(totalVisFrames))
    : 1.0;
  sc.tracker.meanActiveTrackHits = (trkMatchedSamples_ > 0u)
    ? (trkHitsSum_ / static_cast<double>(trkMatchedSamples_))
    : 0.0;
  sc.tracker.maxLostCoastSec = static_cast<double>(trkMaxLostSec_);
  sc.tracker.ghostTrackFrames = ghostTrackFrames_;
  sc.tracker.maxGhostTrackAgeFrames = maxGhostTrackAgeFrames_;
  sc.tracker.mota = (trkGtObs_ > 0u)
    ? (1.0 - static_cast<double>(trkFn_ + trkFp_ + trkIdsw_) / static_cast<double>(trkGtObs_))
    : 1.0;
  sc.tracker.motpM = (trkMatchedSamples_ > 0u)
    ? (trkDistSumM_ / static_cast<double>(trkMatchedSamples_))
    : 0.0;
  sc.tracker.velRmseMs = (trkMatchedSamples_ > 0u)
    ? std::sqrt(trkVelSqErrSum_ / static_cast<double>(trkMatchedSamples_))
    : 0.0;
  sc.tracker.yawMaeRad = (trkMatchedSamples_ > 0u)
    ? (trkYawErrSum_ / static_cast<double>(trkMatchedSamples_))
    : 0.0;
  sc.tracker.twoSigmaPosCoverage = (trkMatchedSamples_ > 0u)
    ? (static_cast<double>(trkTwoSigmaOk_) / static_cast<double>(trkMatchedSamples_))
    : 1.0;
  sc.tracker.idSwitches = trkIdsw_;
  sc.tracker.fragmentations = trkFrag_;
  sc.tracker.classSwaps = trkClsSwaps_;
  sc.tracker.duplicateGtMatches = trkDupGt_;

  sc.spatial.preconditionViolations = spaPrecondViol_;
  sc.spatial.dynamicGtObs = spaDynGtObs_;
  sc.spatial.poleAndSignGtObs = spaPoleGtObs_;
  sc.spatial.overhangGtObs = spaOverhangGtObs_;
  sc.spatial.totalSpatialPrimitives = spaPrimTotal_;
  sc.spatial.dynamicRoadUserRecall = (spaDynGtObs_ > 0u)
    ? (static_cast<double>(spaDynGtMatched_) / static_cast<double>(spaDynGtObs_))
    : 1.0;
  sc.spatial.dynamicRoadUserPrecision = (spaDynPrimTotal_ > 0u)
    ? (static_cast<double>(spaDynPrimMatched_) / static_cast<double>(spaDynPrimTotal_))
    : 1.0;
  sc.spatial.poleAndSignRecall = (spaPoleGtObs_ > 0u)
    ? (static_cast<double>(spaPoleGtMatched_) / static_cast<double>(spaPoleGtObs_))
    : 1.0;
  sc.spatial.overhangRecall = (spaOverhangGtObs_ > 0u)
    ? (static_cast<double>(spaOverhangGtMatched_) / static_cast<double>(spaOverhangGtObs_))
    : 1.0;
  sc.spatial.poleMeanPosErrM = (spaPoleErrCount_ > 0u)
    ? (spaPoleErrSumM_ / static_cast<double>(spaPoleErrCount_))
    : 0.0;
  const uint32_t totalSpaGhosts = spaGhostVeh_ + spaGhostPed_ + spaGhostSign_;
  sc.spatial.emptySpaceGhostRate = (spaPrimTotal_ > 0u)
    ? (static_cast<double>(totalSpaGhosts) / static_cast<double>(spaPrimTotal_))
    : 0.0;
  sc.spatial.emptySpaceVehicleGhosts = spaGhostVeh_;
  sc.spatial.emptySpacePedGhosts = spaGhostPed_;
  sc.spatial.emptySpaceSignGhosts = spaGhostSign_;
  sc.spatial.meanBevObservability = (frameIdx_ > 0u)
    ? (spaBevObsSum_ / static_cast<double>(frameIdx_))
    : 0.0;
  sc.spatial.highEntropyVoxelRatio = (spaVoxCount_ > 0u)
    ? (static_cast<double>(spaHighEntVox_) / static_cast<double>(spaVoxCount_))
    : 0.0;

  sc.worldModel.framesWithGhosts = wmFramesWithGhosts_;
  sc.worldModel.evaluatedHorizonPairs = wmEvalPairs_;
  sc.worldModel.ghostRolloutRmseM = (wmEvalPairs_ > 0u)
    ? std::sqrt(wmSqErrSumM_ / static_cast<double>(wmEvalPairs_))
    : 0.0;
  sc.worldModel.unmatchedGhostRate = (wmEvalPairs_ > 0u)
    ? (static_cast<double>(wmUnmatchedGhosts_) / static_cast<double>(wmEvalPairs_))
    : 0.0;
  sc.worldModel.fmeaFallbackFrames = wmFmeaFallbacks_;
  sc.worldModel.nonFiniteOutputCount = wmNonFiniteOutputs_;

  sc.planner.stepsEvaluated = plnSteps_;
  sc.planner.preconditionViolations = plnPrecondViol_;
  sc.planner.collisions = plnCollisions_;
  sc.planner.minObstacleClearanceM =
    (plnMinClearanceM_ < kInitMinClearanceM) ? plnMinClearanceM_ : 0.0;
  sc.planner.rssViolationFrames = plnRssViolFrames_;
  sc.planner.falseAebFrames = plnFalseAebFrames_;
  sc.planner.redLightViolationFrames = plnRedLightViolFrames_;
  sc.planner.meanLateralJerkMs3 = (plnSteps_ > 0u)
    ? (plnLatJerkSum_ / static_cast<double>(plnSteps_))
    : 0.0;
  sc.planner.laneCenterRmseM = (plnSteps_ > 0u)
    ? std::sqrt(plnLaneSqErrSum_ / static_cast<double>(plnSteps_))
    : 0.0;
  sc.planner.distanceTraveledM = plnDistTraveledM_;
  sc.planner.missionCompleted = missionCompleted;

  sc.verdicts[0].backendId = soilId_;
  sc.verdicts[1].backendId = detectorId_;
  sc.verdicts[2].backendId = trackerId_;
  sc.verdicts[3].backendId = spatialId_;
  sc.verdicts[4].backendId = worldModelId_;
  sc.verdicts[5].backendId = plannerId_;

  return evaluateScorecardGates(std::move(sc), sla);
}

PipelineQualityScorecard ModuleQualityEvaluator::evaluateScorecardGates(
    PipelineQualityScorecard sc,
    const ModuleQualitySla& sla) {
  // 0: Soil & FrontEnd
  {
    auto& v = sc.verdicts[0];
    v.moduleName = "soil_frontend";
    v.passed = true;
    v.checksRun = 0u;
    v.checksPassed = 0u;
    v.worstNormalizedMargin = kDefaultPerfectMargin;
    v.failedChecks.clear();
    recordGateZeroUInt(v, "precond", sc.soil.preconditionViolations, 0u);
    if (sc.soil.cleanCamObsCount > 0u) {
      recordGateMax(v, "clean_soil_prob", sc.soil.cleanCamMeanSoilProb, sla.maxCleanSoilProb);
    }
    if (sc.soil.soiledCamObsCount > 0u) {
      recordGateMin(v, "soiled_cam_prob", sc.soil.soiledCamMeanSoilProb, sla.minSoiledCamProb);
      recordGateZeroUInt(v, "epistemic_mono_viol", sc.soil.epistemicMonotonicityViolations, 0u);
    }
  }

  // 1: Detector per-class I/O
  {
    auto& v = sc.verdicts[1];
    v.moduleName = "detector_3d";
    v.passed = true;
    v.checksRun = 0u;
    v.checksPassed = 0u;
    v.worstNormalizedMargin = kDefaultPerfectMargin;
    v.failedChecks.clear();
    recordGateZeroUInt(v, "precond", sc.detector.preconditionViolations, 0u);
    if (sc.detector.vehicle.gtCount > 0u) {
      recordGateMin(v, "veh_recall", sc.detector.vehicle.recall, sla.minVehicleRecall);
      recordGateMax(v, "veh_rmse_m", sc.detector.vehicle.posRmseM, sla.maxDetectorPosRmseM);
      recordGateMax(v, "veh_ece", sc.detector.vehicle.ece, sla.maxDetectorEce);
    }
    if ((sc.detector.vehicle.tp + sc.detector.vehicle.fpGhostCount) > 0u) {
      recordGateMin(v, "veh_precision", sc.detector.vehicle.precision, sla.minVehiclePrecision);
    }
    if (sc.detector.pedestrian.gtCount > 0u) {
      recordGateMin(v, "ped_recall", sc.detector.pedestrian.recall, sla.minPedestrianRecall);
      recordGateMax(v, "ped_rmse_m", sc.detector.pedestrian.posRmseM, sla.maxDetectorPosRmseM);
      recordGateMax(v, "ped_ece", sc.detector.pedestrian.ece, sla.maxDetectorEce);
    }
    if ((sc.detector.pedestrian.tp + sc.detector.pedestrian.fpGhostCount) > 0u) {
      recordGateMin(v, "ped_precision", sc.detector.pedestrian.precision, sla.minPedestrianPrecision);
    }
    if (sc.detector.signalSign.gtCount > 0u) {
      recordGateMin(v, "sign_recall", sc.detector.signalSign.recall, sla.minSignalSignRecall);
    }
  }

  // 2: Tracker & Existence/Detection Age Lifecycle
  {
    auto& v = sc.verdicts[2];
    v.moduleName = "tracker_lifecycle";
    v.passed = true;
    v.checksRun = 0u;
    v.checksPassed = 0u;
    v.worstNormalizedMargin = kDefaultPerfectMargin;
    v.failedChecks.clear();
    recordGateZeroUInt(v, "precond", sc.tracker.preconditionViolations, 0u);
    recordGateZeroUInt(v, "max_ghost_age", sc.tracker.maxGhostTrackAgeFrames, sla.maxGhostTrackAgeFrames);
    recordGateZeroUInt(v, "idsw", sc.tracker.idSwitches, sla.maxIdSwitches);
    if (sc.tracker.uniqueGtActorsSeen > 0u) {
      recordGateMin(v, "existence_recall", sc.tracker.existenceRecall, sla.minExistenceRecall);
      recordGateMin(v, "mota", sc.tracker.mota, sla.minTrackerMota);
    }
    if (sc.tracker.uniqueGtActorsDetected > 0u) {
      recordGateMax(v, "mean_ttfd_frames", sc.tracker.meanFirstDetectAgeFrames, sla.maxFirstDetectAgeFrames);
      recordGateMax(v, "motp_m", sc.tracker.motpM, sla.maxTrackerMotpM);
    }
    if (sc.tracker.uniqueGtActorsConfirmed > 0u) {
      recordGateMax(v, "mean_confirm_age_frames", sc.tracker.meanConfirmAgeFrames, sla.maxConfirmAgeFrames);
    }
  }

  // 3: Spatial Voxels / Gaussians, Poles & Empty-Space Ghosts
  {
    auto& v = sc.verdicts[3];
    v.moduleName = "spatial_3d";
    v.passed = true;
    v.checksRun = 0u;
    v.checksPassed = 0u;
    v.worstNormalizedMargin = kDefaultPerfectMargin;
    v.failedChecks.clear();
    recordGateZeroUInt(v, "precond", sc.spatial.preconditionViolations, 0u);
    if (sc.spatial.poleAndSignGtObs > 0u) {
      recordGateMin(v, "pole_sign_recall", sc.spatial.poleAndSignRecall, sla.minPoleAndSignRecall);
    }
    if (sc.spatial.totalSpatialPrimitives > 0u) {
      recordGateMax(v, "empty_ghost_rate", sc.spatial.emptySpaceGhostRate,
                    sla.maxEmptySpaceSpatialGhostRate);
    }
  }

  // 4: World Model & Rollout Ghosts
  {
    auto& v = sc.verdicts[4];
    v.moduleName = "world_model";
    v.passed = true;
    v.checksRun = 0u;
    v.checksPassed = 0u;
    v.worstNormalizedMargin = kDefaultPerfectMargin;
    v.failedChecks.clear();
    recordGateZeroUInt(v, "nonfinite_out", sc.worldModel.nonFiniteOutputCount, 0u);
    if (sc.worldModel.evaluatedHorizonPairs > 0u) {
      recordGateMax(v, "ghost_rollout_rmse_m", sc.worldModel.ghostRolloutRmseM,
                    sla.maxWorldGhostRolloutRmseM);
      recordGateMax(v, "unmatched_ghost_rate", sc.worldModel.unmatchedGhostRate,
                    sla.maxUnmatchedWorldGhostRate);
    }
  }

  // 5: Planner & Mission Completion
  {
    auto& v = sc.verdicts[5];
    v.moduleName = "planner_mission";
    v.passed = true;
    v.checksRun = 0u;
    v.checksPassed = 0u;
    v.worstNormalizedMargin = kDefaultPerfectMargin;
    v.failedChecks.clear();
    recordGateZeroUInt(v, "precond", sc.planner.preconditionViolations, 0u);
    recordGateZeroUInt(v, "collisions", sc.planner.collisions, sla.maxCollisions);
    recordGateZeroUInt(v, "red_light_viol", sc.planner.redLightViolationFrames,
                       sla.maxRedLightViolations);
    if (sc.planner.stepsEvaluated > 0u) {
      const double falseAebRate = static_cast<double>(sc.planner.falseAebFrames) /
                                  static_cast<double>(sc.planner.stepsEvaluated);
      recordGateMax(v, "false_aeb_rate", falseAebRate, sla.maxFalseAebRate);
    }
    if (sla.requireMissionCompleted) {
      recordGateBool(v, "mission_completed", sc.planner.missionCompleted);
    }
  }

  sc.allModulesPassed = true;
  for (const auto& v : sc.verdicts) {
    if (!v.passed) {
      sc.allModulesPassed = false;
      break;
    }
  }
  return sc;
}

std::string PipelineQualityScorecard::toJson() const {
  auto clsToJson = [](const ClassDetectionMetrics& c) {
    Json::Value o;
    o["gt_count"] = c.gtCount;
    o["tp"] = c.tp;
    o["fp_ghost_count"] = c.fpGhostCount;
    o["fn"] = c.fn;
    o["class_confusions"] = c.classConfusions;
    o["precision"] = c.precision;
    o["recall"] = c.recall;
    o["f1"] = c.f1;
    o["pos_rmse_m"] = c.posRmseM;
    o["yaw_mae_rad"] = c.yawMaeRad;
    o["ece"] = c.ece;
    o["high_uncertainty_ratio"] = c.highUncertaintyRatio;
    return o;
  };

  Json::Value root;
  root["all_modules_passed"] = allModulesPassed;

  root["soil"]["frames_evaluated"] = soil.framesEvaluated;
  root["soil"]["clean_mean_prob"] = soil.cleanCamMeanSoilProb;
  root["soil"]["soiled_mean_prob"] = soil.soiledCamMeanSoilProb;
  root["soil"]["mean_patch_entropy_bits"] = soil.meanPatchEntropyBits;
  root["soil"]["high_entropy_patch_ratio"] = soil.highEntropyPatchRatio;
  root["soil"]["monotonicity_violations"] = soil.epistemicMonotonicityViolations;

  root["detector"]["vehicle"] = clsToJson(detector.vehicle);
  root["detector"]["pedestrian"] = clsToJson(detector.pedestrian);
  root["detector"]["signal_sign"] = clsToJson(detector.signalSign);
  root["detector"]["total_empty_space_ghosts"] = detector.totalEmptySpaceGhosts;

  root["tracker"]["unique_gt_seen"] = tracker.uniqueGtActorsSeen;
  root["tracker"]["mean_first_detect_age_frames"] = tracker.meanFirstDetectAgeFrames;
  root["tracker"]["max_first_detect_age_frames"] = tracker.maxFirstDetectAgeFrames;
  root["tracker"]["mean_confirm_age_frames"] = tracker.meanConfirmAgeFrames;
  root["tracker"]["existence_recall"] = tracker.existenceRecall;
  root["tracker"]["mean_active_track_hits"] = tracker.meanActiveTrackHits;
  root["tracker"]["max_lost_coast_sec"] = tracker.maxLostCoastSec;
  root["tracker"]["ghost_track_frames"] = tracker.ghostTrackFrames;
  root["tracker"]["max_ghost_track_age_frames"] = tracker.maxGhostTrackAgeFrames;
  root["tracker"]["mota"] = tracker.mota;
  root["tracker"]["motp_m"] = tracker.motpM;
  root["tracker"]["vel_rmse_ms"] = tracker.velRmseMs;
  root["tracker"]["yaw_mae_rad"] = tracker.yawMaeRad;
  root["tracker"]["two_sigma_pos_cov"] = tracker.twoSigmaPosCoverage;
  root["tracker"]["id_switches"] = tracker.idSwitches;
  root["tracker"]["fragmentations"] = tracker.fragmentations;
  root["tracker"]["class_swaps"] = tracker.classSwaps;

  root["spatial"]["dynamic_road_user_recall"] = spatial.dynamicRoadUserRecall;
  root["spatial"]["dynamic_road_user_precision"] = spatial.dynamicRoadUserPrecision;
  root["spatial"]["pole_and_sign_recall"] = spatial.poleAndSignRecall;
  root["spatial"]["overhang_recall"] = spatial.overhangRecall;
  root["spatial"]["pole_mean_pos_err_m"] = spatial.poleMeanPosErrM;
  root["spatial"]["empty_space_ghost_rate"] = spatial.emptySpaceGhostRate;
  root["spatial"]["empty_space_vehicle_ghosts"] = spatial.emptySpaceVehicleGhosts;
  root["spatial"]["empty_space_ped_ghosts"] = spatial.emptySpacePedGhosts;
  root["spatial"]["empty_space_sign_ghosts"] = spatial.emptySpaceSignGhosts;
  root["spatial"]["high_entropy_voxel_ratio"] = spatial.highEntropyVoxelRatio;

  root["world_model"]["evaluated_horizon_pairs"] = worldModel.evaluatedHorizonPairs;
  root["world_model"]["ghost_rollout_rmse_m"] = worldModel.ghostRolloutRmseM;
  root["world_model"]["unmatched_ghost_rate"] = worldModel.unmatchedGhostRate;
  root["world_model"]["fmea_fallback_frames"] = worldModel.fmeaFallbackFrames;

  root["planner"]["steps_evaluated"] = planner.stepsEvaluated;
  root["planner"]["collisions"] = planner.collisions;
  root["planner"]["min_obstacle_clearance_m"] = planner.minObstacleClearanceM;
  root["planner"]["rss_violation_frames"] = planner.rssViolationFrames;
  root["planner"]["false_aeb_frames"] = planner.falseAebFrames;
  root["planner"]["red_light_violation_frames"] = planner.redLightViolationFrames;
  root["planner"]["mean_lateral_jerk_ms3"] = planner.meanLateralJerkMs3;
  root["planner"]["lane_center_rmse_m"] = planner.laneCenterRmseM;
  root["planner"]["distance_traveled_m"] = planner.distanceTraveledM;
  root["planner"]["mission_completed"] = planner.missionCompleted;

  Json::Value verdictsJson(Json::arrayValue);
  for (const auto& v : verdicts) {
    Json::Value jv;
    jv["module"] = v.moduleName;
    jv["backend"] = v.backendId;
    jv["passed"] = v.passed;
    jv["checks_run"] = v.checksRun;
    jv["checks_passed"] = v.checksPassed;
    jv["worst_normalized_margin"] = v.worstNormalizedMargin;
    Json::Value fails(Json::arrayValue);
    for (const auto& f : v.failedChecks) fails.append(f);
    jv["failed_checks"] = fails;
    verdictsJson.append(jv);
  }
  root["verdicts"] = verdictsJson;

  Json::StreamWriterBuilder wb;
  wb["indentation"] = "";
  return Json::writeString(wb, root);
}

std::string PipelineQualityScorecard::toMarkdownTable() const {
  std::ostringstream oss;
  oss << "| Module | Backend | Verdict | Checks | Worst Margin | Key Metrics |\n";
  oss << "| --- | --- | --- | --- | --- | --- |\n";
  for (size_t i = 0u; i < kNumGateModules; ++i) {
    const auto& v = verdicts[i];
    oss << "| `" << v.moduleName << "` | `" << v.backendId << "` | "
        << (v.passed ? "PASS" : "FAIL") << " | " << v.checksPassed << "/" << v.checksRun
        << " | " << fmtDbl(v.worstNormalizedMargin, kTableMarginPrec) << " | ";
    if (i == 0u) {
      oss << "clean=" << fmtDbl(soil.cleanCamMeanSoilProb, kTableMarginPrec)
          << " H_bits=" << fmtDbl(soil.meanPatchEntropyBits, kTableMarginPrec);
    } else if (i == 1u) {
      oss << "vehP/R=" << fmtDbl(detector.vehicle.precision, kTableMarginPrec)
          << "/" << fmtDbl(detector.vehicle.recall, kTableMarginPrec)
          << " pedR=" << fmtDbl(detector.pedestrian.recall, kTableMarginPrec)
          << " sigR=" << fmtDbl(detector.signalSign.recall, kTableMarginPrec);
    } else if (i == 2u) {
      oss << "TTFD=" << fmtDbl(tracker.meanFirstDetectAgeFrames, kTableAgePrec)
          << "f existR=" << fmtDbl(tracker.existenceRecall, kTableMarginPrec)
          << " MOTA=" << fmtDbl(tracker.mota, kTableMarginPrec)
          << " ghostMaxAge=" << tracker.maxGhostTrackAgeFrames;
    } else if (i == 3u) {
      oss << "dynR=" << fmtDbl(spatial.dynamicRoadUserRecall, kTableMarginPrec)
          << " poleR=" << fmtDbl(spatial.poleAndSignRecall, kTableMarginPrec)
          << " ghostRate=" << fmtDbl(spatial.emptySpaceGhostRate, kTableGhostRatePrec);
    } else if (i == 4u) {
      oss << "rolloutRMSE=" << fmtDbl(worldModel.ghostRolloutRmseM, kTableMarginPrec)
          << "m unmatched=" << fmtDbl(worldModel.unmatchedGhostRate, kTableMarginPrec);
    } else {
      oss << "col=" << planner.collisions
          << " redViol=" << planner.redLightViolationFrames
          << " dist=" << fmtDbl(planner.distanceTraveledM, kTableAgePrec)
          << "m done=" << (planner.missionCompleted ? "true" : "false");
    }
    oss << " |\n";
  }
  return oss.str();
}

}  // namespace cybercab::metrics
