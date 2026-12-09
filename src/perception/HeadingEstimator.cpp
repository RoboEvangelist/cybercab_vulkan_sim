#include "perception/HeadingEstimator.hpp"
#include <algorithm>
#include <cmath>

namespace cybercab {
namespace {

constexpr float kZeroVal = 0.0f;
constexpr float kUnitVal = 1.0f;
constexpr float kHalfFactor = 0.5f;
constexpr float kDoubleAngleFactor = 2.0f;
constexpr int kZeroMotionTicks = 0;
constexpr int kFirstMotionTick = 1;

// H1: Calibrated pinhole 2D aspect shape axis constants
constexpr float kMinShapeAnisotropyRatio = 1.50f;
constexpr float kShapeClipBorderMarginNorm = 0.04f;
constexpr float kMaxShapeCamHfovDeg = 95.0f;
constexpr float kMinShapeCamPatchWeight = 0.55f;
constexpr float kMinHalfExtentFloorM = 0.05f;
constexpr float kMinHeightExtentFloorM = 0.20f;
constexpr float kMinShapeAngularHeightRad = 0.04f;
constexpr float kMinShapeDetScore = 0.50f;
constexpr float kMaxShapeRayOffsetRad = 0.35f;
constexpr float kMinFocalPx = 1.0f;
constexpr float kMinAspectRatioSpan = 0.35f;
constexpr float kMinShapeAspectSeparation = 0.28f;
constexpr float kMinShapeAxisConf = 0.20f;
constexpr float kMaxShapeAxisConf = 0.90f;
constexpr float kBaseShapeYawSigmaRad = 0.55f;
constexpr float kMinShapeYawSigmaRad = 0.26f;
constexpr float kMaxShapeYawSigmaRad = 0.60f;
constexpr float kShapeAxisLatchWeight = 1.60f;
constexpr float kShapeSigmaBaseWeight = 1.0f;

// H2: Motion observability, anisotropic displacement gate, and geodesic SO(2) filter
constexpr float kMinRayRangeM = 1.0f;
constexpr float kMinSpeedEpsMs = 1e-3f;
constexpr float kRadialDispWeight = 0.28f;
constexpr float kRadialVelBaseWeight = 0.35f;
constexpr float kTangentialVelBonusWeight = 0.65f;
constexpr float kVruUnlockEffSpeedMs = 0.52f;
constexpr float kVehUnlockEffSpeedMs = 1.05f;
constexpr float kVruLockEffSpeedMs = 0.32f;
constexpr float kVehLockEffSpeedMs = 0.65f;
constexpr float kDecayConsistentSpeedFrac = 0.75f;
constexpr float kMinMotionDirCos = 0.72f;
constexpr int kMinConsistentMotionTicks = 4;
constexpr int kMaxConsistentMotionTicks = 10;
constexpr float kVruMinEffDispM = 0.42f;
constexpr float kVehMinEffDispM = 0.90f;
constexpr float kShapeLatchedVehMinDispM = 1.75f;
constexpr float kDispPosSigmaMul = 1.30f;
constexpr float kVruMaxSigmaDispCapM = 0.65f;
constexpr float kVehMaxSigmaDispCapM = 1.35f;
constexpr float kMinVelSigmaFloorMs = 0.25f;
constexpr float kMinMotionVelSnr = 0.75f;
constexpr float kCamSwitchTangentialMinFrac = 0.65f;
constexpr float kMoveBlendBaseRatePerSec = 2.6f;
constexpr float kMoveBlendSpeedGain = 2.0f;
constexpr float kMinMoveBlendAlpha = 0.08f;
constexpr float kMaxMoveBlendAlpha = 0.50f;
constexpr float kMaxMovingTurnRateRadPerSec = 5.0f;
constexpr float kAnchorFollowRatePerSec = 2.0f;
constexpr float kMaxAnchorFollowAlpha = 0.25f;

// H3: Kinematic zero-velocity yaw uncertainty propagation & legacy baseline floor
constexpr float kMovingYawSigmaVelScale = 0.38f;
constexpr float kMinSpeedForSigmaMs = 0.35f;
constexpr float kMinMovingYawSigmaRad = kMinMovingHeadingSigmaRad;
constexpr float kMaxMovingYawSigmaRad = 0.42f;
constexpr float kUncertOnlyStaticSpeedMs = 0.45f;
constexpr float kUncertOnlyVruVarRate = 1.20f;
constexpr float kUncertOnlyVehVarRate = 0.25f;
constexpr float kUncertOnlyVelScale = 0.35f;
constexpr float kUncertOnlyMaxMoveSigma = 1.20f;
constexpr float kStoppedVruYawVarRateRad2PerSec = 0.55f;
constexpr float kStoppedVehYawVarRateRad2PerSec = 0.03f;
constexpr float kMaxLatchedVruYawSigmaRad = 1.15f;
constexpr float kMaxLatchedVehYawSigmaRad = 0.38f;
constexpr float kQuarterTurnRad = kPi * kHalfFactor;

bool isFiniteVec2(const Vec2& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y);
}

bool isFiniteVec3(const Vec3& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool isFiniteMat4(const Mat4& m) noexcept {
  for (float v : m.m) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

void syncUnitDirFromYaw(HeadingEstimatorState& st) noexcept {
  st.cosYaw = std::cos(st.yaw);
  st.sinYaw = std::sin(st.yaw);
}

void setYawExact(HeadingEstimatorState& st, float yaw) noexcept {
  const float safeYaw = std::isfinite(yaw) ? yaw : kZeroVal;
  st.yaw = wrapAngle(safeYaw);
  syncUnitDirFromYaw(st);
}

float clampPositiveSigma(float sigmaRad, float fallbackSigmaRad) noexcept {
  if (!std::isfinite(sigmaRad) || sigmaRad < kZeroVal) {
    return fallbackSigmaRad;
  }
  return std::min(sigmaRad, kUnobservableYawSigmaRad);
}

void updateVelocityHeadingSo2(float dt,
                              float spd,
                              float effSpd,
                              float velSigmaMs,
                              const Vec2& velDir,
                              const Vec3& worldPos,
                              HeadingEstimatorState& st) noexcept {
  const float velYaw = std::atan2(velDir.x, velDir.y);
  const float err = wrapAngle(velYaw - st.yaw);
  if (!st.hasMotionHeading) {
    setYawExact(st, velYaw);
    st.hasMotionHeading = true;
  } else {
    const float alpha = clampf(
      dt * (kMoveBlendBaseRatePerSec + kMoveBlendSpeedGain * effSpd),
      kMinMoveBlendAlpha, kMaxMoveBlendAlpha);
    const float filteredStep = alpha * err;
    const float maxDelta =
      (dt > kZeroVal) ? (kMaxMovingTurnRateRadPerSec * dt) : std::abs(filteredStep);
    setYawExact(st, st.yaw + clampf(filteredStep, -maxDelta, maxDelta));
  }
  const float anchorAlpha =
    clampf(kAnchorFollowRatePerSec * dt, kZeroVal, kMaxAnchorFollowAlpha);
  st.anchorPos.x = lerpf(st.anchorPos.x, worldPos.x, anchorAlpha);
  st.anchorPos.y = worldPos.y;
  st.anchorPos.z = lerpf(st.anchorPos.z, worldPos.z, anchorAlpha);
  const float safeSpd = std::max(kMinSpeedForSigmaMs, spd);
  const float safeVelSig =
    (std::isfinite(velSigmaMs) && velSigmaMs > kZeroVal)
      ? velSigmaMs
      : kMinVelSigmaFloorMs;
  const float rawSigma = std::atan2(safeVelSig * kMovingYawSigmaVelScale, safeSpd);
  st.yawSigmaRad = clampf(
    rawSigma, kMinMovingYawSigmaRad, kMaxMovingYawSigmaRad);
}

void propagateStoppedUncertainty(float dt,
                                 bool isPed,
                                 HeadingEstimatorState& st) noexcept {
  if (!std::isfinite(dt) || dt <= kZeroVal) return;
  if (!st.hasMotionHeading && st.axisWeight <= kZeroVal) {
    st.yawSigmaRad = kUnobservableYawSigmaRad;
    return;
  }
  const float curSig =
    clampPositiveSigma(st.yawSigmaRad, kUnobservableYawSigmaRad);
  const float varRate =
    isPed ? kStoppedVruYawVarRateRad2PerSec : kStoppedVehYawVarRateRad2PerSec;
  const float maxStaticSig =
    isPed ? kMaxLatchedVruYawSigmaRad : kMaxLatchedVehYawSigmaRad;
  st.yawSigmaRad = std::min(
    maxStaticSig, std::sqrt(curSig * curSig + varRate * dt));
}

}  // namespace

MotionObservabilityStats HeadingEstimator::computeMotionObservability(
    const Vec3& worldPos,
    const Vec3& worldVel,
    const Vec3& egoPos,
    const Vec3& anchorPos) {
  MotionObservabilityStats st{};
  if (!isFiniteVec3(worldPos) || !isFiniteVec3(worldVel) ||
      !isFiniteVec3(egoPos) || !isFiniteVec3(anchorPos)) {
    return st;
  }
  st.speedMs = std::hypot(worldVel.x, worldVel.z);
  const float rx = worldPos.x - egoPos.x;
  const float rz = worldPos.z - egoPos.z;
  const float rLen = std::hypot(rx, rz);
  const float ux = (rLen > kMinRayRangeM) ? (rx / rLen) : kZeroVal;
  const float uz = (rLen > kMinRayRangeM) ? (rz / rLen) : kZeroVal;

  const float dxA = worldPos.x - anchorPos.x;
  const float dzA = worldPos.z - anchorPos.z;
  st.radialDispM = std::abs(dxA * ux + dzA * uz);
  st.tangentialDispM = std::abs(-dxA * uz + dzA * ux);
  st.effectiveDispM =
    std::hypot(st.tangentialDispM, kRadialDispWeight * st.radialDispM);

  st.tangentialFrac = kUnitVal;
  st.velDir = {kZeroVal, kUnitVal};
  if (st.speedMs > kMinSpeedEpsMs) {
    st.velDir = {worldVel.x / st.speedMs, worldVel.z / st.speedMs};
    if (rLen > kMinRayRangeM) {
      st.tangentialFrac =
        std::abs(-worldVel.x * uz + worldVel.z * ux) / st.speedMs;
    }
  }
  st.effectiveSpeedMs =
    st.speedMs *
    (kRadialVelBaseWeight + kTangentialVelBonusWeight * st.tangentialFrac);
  return st;
}

ShapeAxisObservation HeadingEstimator::estimateShapeAxisFromDet2D(
    const Detection2D& det2d,
    float camHfovDeg,
    const CameraIntrinsics& intr,
    const Mat4& camFromWorld,
    const Vec3& worldPos,
    const Vec3& halfExtents,
    float egoYaw) {
  ShapeAxisObservation out{};
  if (!isFiniteVec3(halfExtents) || !isFiniteVec3(worldPos) ||
      !isFiniteMat4(camFromWorld) || !std::isfinite(camHfovDeg) ||
      !std::isfinite(egoYaw) || !std::isfinite(det2d.cxNorm) ||
      !std::isfinite(det2d.wNorm) || !std::isfinite(det2d.hNorm) ||
      !std::isfinite(det2d.score) || !std::isfinite(det2d.camPatchWeight) ||
      !std::isfinite(intr.fx) || !std::isfinite(intr.fy)) {
    return out;
  }
  if (intr.width <= kZeroMotionTicks || intr.height <= kZeroMotionTicks ||
      intr.fx < kMinFocalPx || intr.fy < kMinFocalPx ||
      det2d.wNorm <= kZeroVal || det2d.hNorm <= kZeroVal ||
      det2d.score < kMinShapeDetScore ||
      halfExtents.x <= kZeroVal || halfExtents.y <= kZeroVal ||
      halfExtents.z <= kZeroVal) {
    return out;
  }

  const float minXZ = std::min(halfExtents.x, halfExtents.z);
  const float maxXZ = std::max(halfExtents.x, halfExtents.z);
  const float aniso = maxXZ / std::max(kMinHalfExtentFloorM, minXZ);
  if (aniso < kMinShapeAnisotropyRatio) {
    return out;
  }

  const float halfW = det2d.wNorm * kHalfFactor;
  const bool clippedX =
    (det2d.cxNorm - halfW) < kShapeClipBorderMarginNorm ||
    (det2d.cxNorm + halfW) > (kUnitVal - kShapeClipBorderMarginNorm);
  if (clippedX || camHfovDeg > kMaxShapeCamHfovDeg ||
      det2d.camPatchWeight < kMinShapeCamPatchWeight) {
    return out;
  }

  const float wAng = (det2d.wNorm * static_cast<float>(intr.width)) / intr.fx;
  const float hAng = (det2d.hNorm * static_cast<float>(intr.height)) / intr.fy;
  if (hAng < kMinShapeAngularHeightRad) {
    return out;
  }
  const float aspect = wAng / hAng;

  const float denomY = std::max(kMinHeightExtentFloorM, halfExtents.y);
  const float frontRatio = halfExtents.x / denomY;
  const float broadRatio = halfExtents.z / denomY;
  const float midRatio = kHalfFactor * (frontRatio + broadRatio);
  if (aspect <= midRatio) {
    return out;
  }
  const float span = std::max(kMinAspectRatioSpan, broadRatio - frontRatio);
  const float sep = (aspect - midRatio) / (kHalfFactor * span);
  if (sep < kMinShapeAspectSeparation) {
    return out;
  }

  const Vec3 camOriginW =
    camFromWorld.inverseRigid().transformPoint({kZeroVal, kZeroVal, kZeroVal});
  if (!isFiniteVec3(camOriginW)) {
    return out;
  }
  const float rayYaw =
    std::atan2(worldPos.x - camOriginW.x, worldPos.z - camOriginW.z);
  if (std::abs(wrapAngle(rayYaw - egoYaw)) > kMaxShapeRayOffsetRad) {
    return out;
  }
  float candAxis = wrapAngle(rayYaw + kQuarterTurnRad);
  if (std::cos(candAxis - egoYaw) < kZeroVal) {
    candAxis = wrapAngle(candAxis + kPi);
  }

  const float conf = clampf(
    sep * det2d.score * det2d.camPatchWeight,
    kMinShapeAxisConf, kMaxShapeAxisConf);
  out.valid = true;
  out.axisYaw = candAxis;
  out.confidence = conf;
  out.yawSigmaRad = clampf(
    kBaseShapeYawSigmaRad / std::sqrt(kShapeSigmaBaseWeight + conf),
    kMinShapeYawSigmaRad, kMaxShapeYawSigmaRad);
  return out;
}

void HeadingEstimator::initFromSpawn(const Detection3D& det,
                                     HeadingEstimatorState& st) {
  st = {};
  st.initialized = true;
  st.locked = true;
  st.anchorPos = isFiniteVec3(det.worldPos) ? det.worldPos : Vec3{};
  setYawExact(st, det.yaw);
  st.yawSigmaRad = clampPositiveSigma(det.yawSigmaRad, kUnobservableYawSigmaRad);
  if (std::isfinite(det.shapeAxisConf) && det.shapeAxisConf > kZeroVal &&
      std::isfinite(det.yaw)) {
    fuseShapeObservation(det.yaw, det.shapeAxisConf, st);
  }
}

void HeadingEstimator::fuseShapeObservation(float axisYaw,
                                            float shapeConf,
                                            HeadingEstimatorState& st) {
  if (!std::isfinite(axisYaw) || !std::isfinite(shapeConf) ||
      shapeConf <= kZeroVal || st.hasMotionHeading || st.shapeAxisLatched) {
    return;
  }
  if (!std::isfinite(st.yaw)) {
    setYawExact(st, axisYaw);
  }
  const float boundedConf = clampf(shapeConf, kMinShapeAxisConf, kUnitVal);
  const float twoYaw = kDoubleAngleFactor * axisYaw;
  st.cos2Axis += boundedConf * std::cos(twoYaw);
  st.sin2Axis += boundedConf * std::sin(twoYaw);
  st.axisWeight += boundedConf;
  float fusedAxis = kHalfFactor * std::atan2(st.sin2Axis, st.cos2Axis);
  if (std::cos(fusedAxis - st.yaw) < kZeroVal) {
    fusedAxis = wrapAngle(fusedAxis + kPi);
  }
  setYawExact(st, fusedAxis);
  st.yawSigmaRad = clampf(
    kBaseShapeYawSigmaRad / std::sqrt(kShapeSigmaBaseWeight + st.axisWeight),
    kMinShapeYawSigmaRad, kMaxShapeYawSigmaRad);
  if (st.axisWeight >= kShapeAxisLatchWeight) {
    st.shapeAxisLatched = true;
  }
}

void HeadingEstimator::onMatchedUpdate(const HeadingUpdateInput& in,
                                       HeadingEstimatorState& st,
                                       HeadingMode mode) {
  const Vec3 safePos = isFiniteVec3(in.worldPos) ? in.worldPos : st.anchorPos;
  const Vec3 safeVel = isFiniteVec3(in.worldVel) ? in.worldVel : Vec3{};
  const Vec3 safeEgoPos = isFiniteVec3(in.egoPos) ? in.egoPos : safePos;
  const float safeMeasYaw = std::isfinite(in.measYaw) ? in.measYaw : st.yaw;
  const float safeShapeConf =
    (std::isfinite(in.shapeAxisConf) && in.shapeAxisConf > kZeroVal)
      ? in.shapeAxisConf
      : kZeroShapeAxisConf;

  if (!st.initialized) {
    st = {};
    st.initialized = true;
    st.anchorPos = safePos;
    setYawExact(st, safeMeasYaw);
    st.yawSigmaRad = kUnobservableYawSigmaRad;
  }
  if (!isFiniteVec3(st.anchorPos)) {
    st.anchorPos = safePos;
  }
  if (!isFiniteVec2(st.prevVelDir)) {
    st.prevVelDir = {kZeroVal, kUnitVal};
  }
  if (!std::isfinite(st.yaw)) {
    setYawExact(st, safeMeasYaw);
  }

  const float safeDt =
    (std::isfinite(in.dt) && in.dt > kZeroVal) ? in.dt : kZeroVal;
  const bool isPed = (in.semantic == SemanticClass::Pedestrian);
  const MotionObservabilityStats obs =
    computeMotionObservability(safePos, safeVel, safeEgoPos, st.anchorPos);

  if (mode == HeadingMode::ShapeOnlyH1) {
    st.locked = true;
    if (safeShapeConf > kZeroVal) {
      float axisYaw = safeMeasYaw;
      if (std::cos(axisYaw - st.yaw) < kZeroVal) {
        axisYaw = wrapAngle(axisYaw + kPi);
      }
      setYawExact(st, axisYaw);
      st.yawSigmaRad = kBaseShapeYawSigmaRad;
    }
    return;
  }

  if (mode == HeadingMode::UncertOnlyH3) {
    st.locked = (obs.speedMs < kUncertOnlyStaticSpeedMs);
    if (obs.speedMs > kMinSpeedForSigmaMs) {
      setYawExact(st, std::atan2(safeVel.x, safeVel.z));
      st.hasMotionHeading = true;
    }
    if (obs.speedMs < kUncertOnlyStaticSpeedMs) {
      const float rate = isPed ? kUncertOnlyVruVarRate : kUncertOnlyVehVarRate;
      const float curSig =
        clampPositiveSigma(st.yawSigmaRad, kUnobservableYawSigmaRad);
      st.yawSigmaRad = std::min(
        kUnobservableYawSigmaRad,
        std::sqrt(curSig * curSig + rate * safeDt));
    } else {
      st.yawSigmaRad = clampf(
        kUncertOnlyVelScale / std::max(kMinSpeedForSigmaMs, obs.speedMs),
        kMinMovingYawSigmaRad, kUncertOnlyMaxMoveSigma);
    }
    return;
  }

  const float unlockEffSpd =
    isPed ? kVruUnlockEffSpeedMs : kVehUnlockEffSpeedMs;
  const float lockEffSpd = isPed ? kVruLockEffSpeedMs : kVehLockEffSpeedMs;
  const float velCos =
    obs.velDir.x * st.prevVelDir.x + obs.velDir.y * st.prevVelDir.y;

  if (obs.effectiveSpeedMs >= unlockEffSpd) {
    if (st.consistentMotionTicks == kZeroMotionTicks) {
      st.consistentMotionTicks = kFirstMotionTick;
      st.prevVelDir = obs.velDir;
    } else if (velCos > kMinMotionDirCos) {
      const bool allowTick =
        !in.camSwitched || (obs.tangentialFrac >= kCamSwitchTangentialMinFrac);
      if (allowTick) {
        st.consistentMotionTicks =
          std::min(st.consistentMotionTicks + kFirstMotionTick,
                   kMaxConsistentMotionTicks);
      }
      st.prevVelDir = obs.velDir;
    } else {
      st.consistentMotionTicks = kFirstMotionTick;
      st.prevVelDir = obs.velDir;
    }
  } else if (obs.effectiveSpeedMs < unlockEffSpd * kDecayConsistentSpeedFrac) {
    st.consistentMotionTicks = kZeroMotionTicks;
  }

  const float safePosSigma =
    (std::isfinite(in.posSigmaM) && in.posSigmaM >= kZeroVal)
      ? in.posSigmaM
      : kDefaultHeadingPosSigmaM;
  const float baseDisp = isPed
    ? kVruMinEffDispM
    : (st.shapeAxisLatched ? kShapeLatchedVehMinDispM : kVehMinEffDispM);
  const float sigmaCap =
    isPed ? kVruMaxSigmaDispCapM : kVehMaxSigmaDispCapM;
  const float minEffDisp = std::max(
    baseDisp, std::min(sigmaCap, kDispPosSigmaMul * safePosSigma));
  const float safeVelSigma =
    (std::isfinite(in.velSigmaMs) && in.velSigmaMs > kZeroVal)
      ? in.velSigmaMs
      : kDefaultHeadingVelSigmaMs;
  const float velSnr =
    obs.effectiveSpeedMs / std::max(kMinVelSigmaFloorMs, safeVelSigma);

  if (!st.motionUnlocked) {
    if (st.consistentMotionTicks >= kMinConsistentMotionTicks &&
        obs.effectiveDispM >= minEffDisp &&
        velSnr >= kMinMotionVelSnr) {
      st.motionUnlocked = true;
    }
  } else {
    if (obs.effectiveSpeedMs < lockEffSpd) {
      st.motionUnlocked = false;
      st.consistentMotionTicks = kZeroMotionTicks;
      st.anchorPos = safePos;
    }
  }

  if (st.motionUnlocked) {
    st.locked = false;
    updateVelocityHeadingSo2(
      safeDt, obs.speedMs, obs.effectiveSpeedMs, safeVelSigma,
      obs.velDir, safePos, st);
    return;
  }

  st.locked = true;
  if (mode == HeadingMode::FusedH123 &&
      !st.hasMotionHeading &&
      safeShapeConf > kZeroVal) {
    fuseShapeObservation(safeMeasYaw, safeShapeConf, st);
  } else if (mode == HeadingMode::FusedH123) {
    propagateStoppedUncertainty(safeDt, isPed, st);
  }
}

void HeadingEstimator::onUnmatchedStep(float dt,
                                       SemanticClass sem,
                                       const Vec3& worldPos,
                                       HeadingEstimatorState& st,
                                       HeadingMode mode) {
  if (!st.initialized) return;
  const float safeDt =
    (std::isfinite(dt) && dt > kZeroVal) ? dt : kZeroVal;
  const bool isPed = (sem == SemanticClass::Pedestrian);
  st.motionUnlocked = false;
  st.consistentMotionTicks = kZeroMotionTicks;
  st.locked = true;
  if (isFiniteVec3(worldPos)) {
    st.anchorPos = worldPos;
  }
  if (mode == HeadingMode::FusedH123) {
    propagateStoppedUncertainty(safeDt, isPed, st);
  } else if (mode == HeadingMode::UncertOnlyH3) {
    const float rate = isPed ? kUncertOnlyVruVarRate : kUncertOnlyVehVarRate;
    const float curSig =
      clampPositiveSigma(st.yawSigmaRad, kUnobservableYawSigmaRad);
    st.yawSigmaRad = std::min(
      kUnobservableYawSigmaRad,
      std::sqrt(curSig * curSig + rate * safeDt));
  }
}

}  // namespace cybercab
