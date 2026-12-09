#pragma once
// Pure header-only circular heading entropy & uncertainty utilities shared
// across core logging and perception modules without circular link dependencies.

#include "core/Math.hpp"
#include <algorithm>
#include <cmath>

namespace cybercab {

inline constexpr float kQuarterTurnDivisor = 2.0f;
inline constexpr float kMinMovingHeadingSigmaRad = 0.08f;
inline constexpr float kUnobservableYawSigmaRad = kPi / kQuarterTurnDivisor;
inline constexpr float kMinNormalizedEntropy = 0.0f;
inline constexpr float kMaxNormalizedEntropy = 1.0f;
inline constexpr float kHighHeadingEntropyThresh = 0.70f;
inline constexpr float kZeroShapeAxisConf = 0.0f;
inline constexpr float kZeroAngleRad = 0.0f;
inline constexpr float kZeroHalfExtentM = 0.0f;
inline constexpr float kHalfMixWeight = 0.5f;
inline constexpr float kUnitWeight = 1.0f;
inline constexpr float kNegTwoVarFactor = -2.0f;
inline constexpr int kZeroIndex = 0;
inline constexpr int kYawFanSingleSample = 1;
inline constexpr int kYawFanTripleSample = 3;
inline constexpr float kGaussianYawUncertScale = 0.25f;
inline constexpr float kGaussianYawUncertMaxSigRad = 0.75f;

struct MarginalizedHalfExtents {
  float hx = kZeroHalfExtentM;
  float hz = kZeroHalfExtentM;
};

struct ProjectedObbExtents {
  float longProj = kZeroHalfExtentM;
  float latProj = kZeroHalfExtentM;
};

// Exact normalized differential circular Gaussian entropy:
// clamp(ln(sigma / sigma_min) / ln(sigma_max / sigma_min), 0, 1).
// Non-finite or negative sigma fails safe to maximum entropy (1.0).
inline float normalizedHeadingEntropy(float yawSigmaRad) noexcept {
  if (!std::isfinite(yawSigmaRad) || yawSigmaRad < kMinNormalizedEntropy) {
    return kMaxNormalizedEntropy;
  }
  if (yawSigmaRad <= kMinMovingHeadingSigmaRad) {
    return kMinNormalizedEntropy;
  }
  if (yawSigmaRad >= kUnobservableYawSigmaRad) {
    return kMaxNormalizedEntropy;
  }
  const float num = std::log(yawSigmaRad / kMinMovingHeadingSigmaRad);
  const float den =
    std::log(kUnobservableYawSigmaRad / kMinMovingHeadingSigmaRad);
  return clampf(num / den, kMinNormalizedEntropy, kMaxNormalizedEntropy);
}

inline bool isHighEntropyHeading(float yawSigmaRad) noexcept {
  return normalizedHeadingEntropy(yawSigmaRad) >= kHighHeadingEntropyThresh;
}

inline float safeHighEntropySigmaRad(float yawSigmaRad) noexcept {
  if (!isHighEntropyHeading(yawSigmaRad)) {
    return kZeroAngleRad;
  }
  return (std::isfinite(yawSigmaRad) && yawSigmaRad >= kZeroAngleRad)
    ? yawSigmaRad
    : kUnobservableYawSigmaRad;
}

inline float headingUncertaintyAngleRad(float yawSigmaRad,
                                        float sigmaScale,
                                        float maxAngleRad) noexcept {
  if (!std::isfinite(yawSigmaRad) || !std::isfinite(sigmaScale) ||
      !std::isfinite(maxAngleRad) || yawSigmaRad <= kZeroAngleRad ||
      sigmaScale <= kZeroAngleRad || maxAngleRad <= kZeroAngleRad) {
    return kZeroAngleRad;
  }
  return clampf(yawSigmaRad * sigmaScale, kZeroAngleRad, maxAngleRad);
}

// Exact trace-preserving circular Gaussian second-moment marginalization:
// E[R(dpsi) diag(hx^2, hz^2) R(dpsi)^T] mixes via c2 = exp(-2 * sig^2).
inline MarginalizedHalfExtents marginalizeHalfExtentsByYawSigma(
    float hx,
    float hz,
    float yawSigmaRad,
    float sigmaScale,
    float maxSigRad) noexcept {
  const float safeHx =
    (std::isfinite(hx) && hx > kZeroHalfExtentM) ? hx : kZeroHalfExtentM;
  const float safeHz =
    (std::isfinite(hz) && hz > kZeroHalfExtentM) ? hz : kZeroHalfExtentM;
  const float sigEff =
    headingUncertaintyAngleRad(yawSigmaRad, sigmaScale, maxSigRad);
  if (sigEff <= kZeroAngleRad) {
    return {safeHx, safeHz};
  }
  const float c2 = std::exp(kNegTwoVarFactor * sigEff * sigEff);
  const float wSelf = kHalfMixWeight * (kUnitWeight + c2);
  const float wCross = kHalfMixWeight * (kUnitWeight - c2);
  const float hxSq = safeHx * safeHx;
  const float hzSq = safeHz * safeHz;
  return {
    std::sqrt(hxSq * wSelf + hzSq * wCross),
    std::sqrt(hzSq * wSelf + hxSq * wCross),
  };
}

// Conservative OBB extent projection over {-dYaw, 0, +dYaw} around nominal yaw.
inline ProjectedObbExtents projectUncertainObbExtents(
    float hx,
    float hz,
    float yaw,
    float yawSigmaRad,
    float dirX,
    float dirZ,
    float sigmaScale,
    float maxAngleRad) noexcept {
  if (!std::isfinite(hx) || !std::isfinite(hz) || !std::isfinite(yaw) ||
      !std::isfinite(dirX) || !std::isfinite(dirZ) ||
      hx < kZeroHalfExtentM || hz < kZeroHalfExtentM) {
    return {};
  }
  const float dYaw =
    headingUncertaintyAngleRad(yawSigmaRad, sigmaScale, maxAngleRad);
  const float offsets[kYawFanTripleSample] = {kZeroAngleRad, -dYaw, dYaw};
  const int count =
    (dYaw > kZeroAngleRad) ? kYawFanTripleSample : kYawFanSingleSample;
  ProjectedObbExtents out{};
  for (int i = kZeroIndex; i < count; ++i) {
    const float psi = yaw + offsets[i];
    const float sx = std::sin(psi);
    const float cz = std::cos(psi);
    const float lon =
      std::abs(sx * dirX + cz * dirZ) * hz + std::abs(cz * dirX - sx * dirZ) * hx;
    const float lat =
      std::abs(-sx * dirZ + cz * dirX) * hz + std::abs(cz * dirZ + sx * dirX) * hx;
    out.longProj = std::max(out.longProj, lon);
    out.latProj = std::max(out.latProj, lat);
  }
  return out;
}

}  // namespace cybercab
