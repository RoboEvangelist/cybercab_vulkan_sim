#pragma once
// Open/Closed pluggable factory selecting and registering IPlannerBackend instances.

#include "config/SimConfig.hpp"
#include "planning/pipeline/IPlannerBackend.hpp"
#include <functional>
#include <memory>
#include <string>

namespace cybercab::planning {

class PlannerBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<IPlannerBackend>(const SimConfig&)>;

  static void registerBackend(const std::string& modeName, CreatorFn creator);
  static void unregisterBackend(const std::string& modeName);
  static std::unique_ptr<IPlannerBackend> create(const SimConfig& cfg);
};

}  // namespace cybercab::planning
