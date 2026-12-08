#pragma once
// Open/Closed pluggable factories for all non-spatial perception pipeline stages
// (Soil, FrontEnd, Detector, Tracker, BEV, and WorldModel) plus typed accessors.

#include "config/SimConfig.hpp"
#include "perception/BEVFormer.hpp"
#include "perception/BackboneRTDETR.hpp"
#include "perception/ByteTrack.hpp"
#include "perception/SoilDetector.hpp"
#include "perception/WorldModel.hpp"
#include "perception/pipeline/IBevBackend.hpp"
#include "perception/pipeline/IDetectorBackend.hpp"
#include "perception/pipeline/IFrontEndBackend.hpp"
#include "perception/pipeline/ISoilBackend.hpp"
#include "perception/pipeline/ITrackerBackend.hpp"
#include "perception/pipeline/IWorldModelBackend.hpp"
#include "perception/sota/HJepaHierarchy.hpp"
#include "perception/sota/LeWmLatentModel.hpp"
#include "perception/v15/V15Pipeline.hpp"
#include <functional>
#include <memory>
#include <string>

namespace cybercab::pipeline {

class SoilBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<ISoilBackend>(const SimConfig&)>;
  static void registerBackend(const std::string& mode, CreatorFn creator);
  static void unregisterBackend(const std::string& mode);
  static std::unique_ptr<ISoilBackend> create(const SimConfig& cfg);
  static const SoilDetector* tryGetGpuSoilDetector(const ISoilBackend* b) noexcept;
};

class FrontEndBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<IFrontEndBackend>(const SimConfig&)>;
  static void registerBackend(const std::string& mode, CreatorFn creator);
  static void unregisterBackend(const std::string& mode);
  static std::unique_ptr<IFrontEndBackend> create(const SimConfig& cfg);
  static const v15::V15Pipeline* tryGetV15(const IFrontEndBackend* b) noexcept;
};

class DetectorBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<IDetectorBackend>(const SimConfig&)>;
  static void registerBackend(const std::string& mode, CreatorFn creator);
  static void unregisterBackend(const std::string& mode);
  static std::unique_ptr<IDetectorBackend> create(const SimConfig& cfg);
  static const BackboneRTDETR* tryGetRtDetr(const IDetectorBackend* b) noexcept;
};

class TrackerBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<ITrackerBackend>(const SimConfig&)>;
  static void registerBackend(const std::string& mode, CreatorFn creator);
  static void unregisterBackend(const std::string& mode);
  static std::unique_ptr<ITrackerBackend> create(const SimConfig& cfg);
  static const ByteTracker* tryGetByteTracker(const ITrackerBackend* b) noexcept;
};

class BevBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<IBevBackend>(const SimConfig&)>;
  static void registerBackend(const std::string& mode, CreatorFn creator);
  static void unregisterBackend(const std::string& mode);
  static std::unique_ptr<IBevBackend> create(const SimConfig& cfg);
  static const BEVFormer* tryGetBevFormer(const IBevBackend* b) noexcept;
};

class WorldModelBackendFactory {
public:
  using CreatorFn = std::function<std::unique_ptr<IWorldModelBackend>(const SimConfig&)>;
  static void registerBackend(const std::string& mode, CreatorFn creator);
  static void unregisterBackend(const std::string& mode);
  static std::unique_ptr<IWorldModelBackend> create(const SimConfig& cfg);
  static const WorldModel* tryGetGpuWorldModel(const IWorldModelBackend* b) noexcept;
  static const sota::LeWmLatentModel* tryGetLeWm(const IWorldModelBackend* b) noexcept;
  static const sota::HJepaHierarchy* tryGetHJepa(const IWorldModelBackend* b) noexcept;
};

}  // namespace cybercab::pipeline
