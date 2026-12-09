#pragma once
// Modular, allocation-free road-user heading & directional uncertainty estimator
// fusing (H1) calibrated 2D shape aspect for oblong vehicles, (H2) anisotropic
// displacement-gated velocity latching on stationary targets, and (H3) kinematic
// zero-velocity heading uncertainty propagation.

#include "perception/HeadingMath.hpp"
#include "perception/PerceptionTypes.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include <cstdint>

namespace cybercab {

inline constexpr float kDefaultHeadingPosSigmaM = 0.5f;
inline constexpr float kDefaultHeadingVelSigmaMs = 0.5f;

enum class HeadingMode : uint8_t {
  FusedH123 = 0,
  ShapeOnlyH1 = 1,
  VelocityLatchOnlyH2 = 2,
  UncertOnlyH3 = 3
};

struct ShapeAxisObservation {
  bool valid = false;
  float axisYaw = 0.0f;
  float confidence = 0.0f;
  float yawSigmaRad = kUnobservableYawSigmaRad;
};

struct MotionObservabilityStats {
  float speedMs = 0.0f;
  float tangentialFrac = 1.0f;
  float effectiveSpeedMs = 0.0f;
  float radialDispM = 0.0f;
  float tangentialDispM = 0.0f;
  float effectiveDispM = 0.0f;
  Vec2 velDir{0.0f, 1.0f};
};

struct HeadingEstimatorState {
  bool initialized = false;
  bool locked = true;
  bool hasMotionHeading = false;
  bool motionUnlocked = false;
  bool shapeAxisLatched = false;
  int consistentMotionTicks = 0;
  Vec3 anchorPos{};
  Vec2 prevVelDir{0.0f, 1.0f};
  float yaw = 0.0f;
  float cosYaw = 1.0f;
  float sinYaw = 0.0f;
  float cos2Axis = 0.0f;
  float sin2Axis = 0.0f;
  float axisWeight = 0.0f;
  float yawSigmaRad = kUnobservableYawSigmaRad;
};

struct HeadingUpdateInput {
  float dt = 0.0f;
  SemanticClass semantic = SemanticClass::Vehicle;
  Vec3 worldPos{};
  Vec3 worldVel{};
  Vec3 egoPos{};
  float posSigmaM = kDefaultHeadingPosSigmaM;
  float velSigmaMs = kDefaultHeadingVelSigmaMs;
  float measYaw = 0.0f;
  float shapeAxisConf = kZeroShapeAxisConf;
  bool camSwitched = false;
};

class HeadingEstimator {
public:
  // Estimates modulo-pi body axis from unclipped 2D pinhole angular aspect ratio
  // for anisotropic vehicles while ignoring isotropic VRU footprints.
  static ShapeAxisObservation estimateShapeAxisFromDet2D(
    const Detection2D& det2d,
    float camHfovDeg,
    const CameraIntrinsics& intr,
    const Mat4& camFromWorld,
    const Vec3& worldPos,
    const Vec3& halfExtents,
    float egoYaw);

  static MotionObservabilityStats computeMotionObservability(
    const Vec3& worldPos,
    const Vec3& worldVel,
    const Vec3& egoPos,
    const Vec3& anchorPos);

  static float normalizedHeadingEntropy(float yawSigmaRad) noexcept {
    return cybercab::normalizedHeadingEntropy(yawSigmaRad);
  }

  static bool isHighEntropyHeading(float yawSigmaRad) noexcept {
    return cybercab::isHighEntropyHeading(yawSigmaRad);
  }

  static void initFromSpawn(const Detection3D& det, HeadingEstimatorState& st);

  static void fuseShapeObservation(float axisYaw,
                                   float shapeConf,
                                   HeadingEstimatorState& st);

  static void onMatchedUpdate(const HeadingUpdateInput& in,
                              HeadingEstimatorState& st,
                              HeadingMode mode = HeadingMode::FusedH123);

  static void onUnmatchedStep(float dt,
                              SemanticClass sem,
                              const Vec3& worldPos,
                              HeadingEstimatorState& st,
                              HeadingMode mode = HeadingMode::FusedH123);
};

}  // namespace cybercab
