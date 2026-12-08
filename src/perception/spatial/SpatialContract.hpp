#pragma once
// Decoupled canonical 3D/4D spatial representation contract shared across
// perception backends, trajectory planners, world models, viewer, and traces.

#include "core/Math.hpp"
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cybercab::spatial {

inline constexpr size_t kMaxPublishedPrimitives = 1024u;
inline constexpr float kMinValidPrimitiveScaleM = 1e-4f;

struct alignas(16) GaussianPrimitive3D {
  Vec4 meanOpacity;  // wx, wy, wz, alpha (Y up, world space)
  Vec4 scaleSem;     // sx, sy, sz, semF
  Vec4 velYaw;       // vx, vz, yaw, isDynamic
  Vec4 colorConf;    // r, g, b, confidence
};

struct BevPillarHostView {
  const Vec4* feat = nullptr;
  const Vec4* meta = nullptr;
  const Vec4* pillarZ = nullptr;
  int nx = 0;
  int ny = 0;

  bool isValid() const noexcept {
    return feat != nullptr && meta != nullptr && pillarZ != nullptr &&
           nx > 0 && ny > 0;
  }
};

struct SpatialBackendTelemetry {
  bool active = false;
  const char* backendId = "none";
  bool usesVoxelGrid = true;
  bool producesGaussians = false;
  bool splatsToVoxels = false;
  uint32_t seedCount = 0u;
  uint32_t primitiveCount = 0u;
  uint32_t dynamicPrimitiveCount = 0u;
  uint32_t staticPrimitiveCount = 0u;
  uint32_t rejectedInvalidCount = 0u;
  float meanOpacity = 0.0f;
  float meanConfidence = 0.0f;
  float stageCpuMs = 0.0f;
};

inline bool isFiniteVec4(const Vec4& v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) &&
         std::isfinite(v.z) && std::isfinite(v.w);
}

/// FMEA post-condition gate rejecting non-finite, zero/out-of-range opacity,
/// or degenerate-scale Gaussian primitives before downstream publication.
inline bool isValidGaussianPrimitive(const GaussianPrimitive3D& g) noexcept {
  return isFiniteVec4(g.meanOpacity) && isFiniteVec4(g.scaleSem) &&
         isFiniteVec4(g.velYaw) && isFiniteVec4(g.colorConf) &&
         g.meanOpacity.w > 0.0f && g.meanOpacity.w <= 1.0f &&
         g.scaleSem.x > kMinValidPrimitiveScaleM &&
         g.scaleSem.y > kMinValidPrimitiveScaleM &&
         g.scaleSem.z > kMinValidPrimitiveScaleM;
}

}  // namespace cybercab::spatial
