#pragma once
// Compact aligned Structure-of-Arrays (SoA) cache for road-blocking 4D Gaussians.
// Filters ~95% non-road primitives and precomputes sin/cos(yaw) once per planning step
// so multi-rollout and RSS corridor occupancy queries execute with zero heap allocations.

#include "perception/PerceptionTypes.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cybercab {
class WorldEngine;
}  // namespace cybercab

namespace cybercab::v15 {

class RoadGaussianSoA {
public:
  static constexpr size_t kMaxGaussians = 1024u;

  void clear();
  void packRoadBlocking(const std::vector<V15Gaussian3D>& gaussians);
  void packRoadBlockingWithOnRoadStatic(
    const WorldEngine& world,
    const std::vector<V15Gaussian3D>& gaussians);

  float queryOccupancyProb(const Vec3& worldPt, float horizonSec = 0.0f) const;

  size_t size() const { return count_; }
  bool empty() const { return count_ == 0u && !overflow_; }
  bool overflowed() const { return overflow_; }

private:
  template <typename FilterFn>
  void packFiltered(const std::vector<V15Gaussian3D>& gaussians,
                    FilterFn&& filter);

  alignas(32) std::array<float, kMaxGaussians> mx_{};
  alignas(32) std::array<float, kMaxGaussians> my_{};
  alignas(32) std::array<float, kMaxGaussians> mz_{};
  alignas(32) std::array<float, kMaxGaussians> alpha_{};
  alignas(32) std::array<float, kMaxGaussians> sx_{};
  alignas(32) std::array<float, kMaxGaussians> invSySq_{};
  alignas(32) std::array<float, kMaxGaussians> sz_{};
  alignas(32) std::array<float, kMaxGaussians> vx_{};
  alignas(32) std::array<float, kMaxGaussians> vz_{};
  alignas(32) std::array<float, kMaxGaussians> dynFlag_{};
  alignas(32) std::array<float, kMaxGaussians> sinYaw_{};
  alignas(32) std::array<float, kMaxGaussians> cosYaw_{};
  size_t count_ = 0u;
  bool overflow_ = false;
  const std::vector<V15Gaussian3D>* fallbackSrc_ = nullptr;
};

} // namespace cybercab::v15
