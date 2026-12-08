#pragma once
// Open/Closed pluggable factory selecting and registering ISpatialBackend
// instances from SimConfig (built-in or custom future backends like v16 GF-3).

#include "config/SimConfig.hpp"
#include "perception/sota/GaussianFormer3DPipeline.hpp"
#include "perception/spatial/ISpatialBackend.hpp"
#include "perception/v15/GaussianWorldModel.hpp"
#include <functional>
#include <memory>
#include <string>

namespace cybercab::spatial {

class SpatialBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<ISpatialBackend>(
    const SimConfig&, v15::GaussianWorldModel*)>;

  static void registerBackend(const std::string& modeName, CreatorFn creator);
  static void unregisterBackend(const std::string& modeName);

  static std::unique_ptr<ISpatialBackend> create(
    const SimConfig& cfg,
    v15::GaussianWorldModel* v15World = nullptr);

  static const sota::GaussianFormer3DPipeline* tryGetGaussianFormer3D(
    const ISpatialBackend* backend) noexcept;
};

}  // namespace cybercab::spatial
