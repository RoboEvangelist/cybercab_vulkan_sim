#pragma once

#include "config/SimConfig.hpp"
#include "core/GpuProfiler.hpp"
#include "core/VulkanContext.hpp"
#include "perception/BEVFormer.hpp"
#include "perception/BackboneRTDETR.hpp"
#include "perception/ByteTrack.hpp"
#include "perception/OccupancyFlowNet.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/SoilDetector.hpp"
#include "perception/WorldModel.hpp"
#include "perception/pipeline/IBevBackend.hpp"
#include "perception/pipeline/IDetectorBackend.hpp"
#include "perception/pipeline/IFrontEndBackend.hpp"
#include "perception/pipeline/ISoilBackend.hpp"
#include "perception/pipeline/ITrackerBackend.hpp"
#include "perception/pipeline/IWorldModelBackend.hpp"
#include "perception/spatial/ISpatialBackend.hpp"
#include "perception/sota/GaussianFormer3DPipeline.hpp"
#include "perception/sota/HJepaHierarchy.hpp"
#include "perception/sota/LeWmLatentModel.hpp"
#include "perception/v15/V15Pipeline.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"
#include <memory>
#include <vector>

namespace cybercab {

struct PerceptionPipelineModules {
  std::unique_ptr<pipeline::ISoilBackend> soil;
  std::unique_ptr<pipeline::IFrontEndBackend> frontEnd;
  std::unique_ptr<pipeline::IDetectorBackend> detector;
  std::unique_ptr<pipeline::ITrackerBackend> tracker;
  std::unique_ptr<pipeline::IBevBackend> bev;
  std::unique_ptr<spatial::ISpatialBackend> spatial;
  std::unique_ptr<pipeline::IWorldModelBackend> worldModel;
};

class PerceptionPipeline {
public:
    explicit PerceptionPipeline(const SimConfig& cfg,
                                PerceptionPipelineModules modules = {});

    void init(const VulkanContext& ctx, const CameraRigRenderer& rig);
    void onCameraResized(const CameraRigRenderer& rig);
    void reset();
    void destroy();

    // Fuses camera rendering+ISP with Batch 1 perception in one command submit.
    void runCamerasAndFrame(const VulkanContext& ctx,
                            CameraRigRenderer& rig,
                            const WorldEngine& world,
                            float simTime,
                            float dt,
                            bool enableShadows,
                            PerceptionFrameOutput& out,
                            GpuProfiler* profiler = nullptr);

    // Hot-path zero-allocation overload writing into caller-owned PerceptionFrameOutput
    void runFrame(const VulkanContext& ctx,
                  const CameraRigRenderer& rig,
                  const WorldEngine& world,
                  float dt,
                  bool enableShadows,
                  PerceptionFrameOutput& out,
                  GpuProfiler* profiler = nullptr);

    PerceptionFrameOutput runFrame(const VulkanContext& ctx,
                                   const CameraRigRenderer& rig,
                                   const WorldEngine& world,
                                   float dt,
                                   bool enableShadows,
                                   GpuProfiler* profiler = nullptr);

    const SoilDetector& soilDetector() const;
    const BackboneRTDETR& backboneRtdetr() const;
    const ByteTracker& byteTracker() const;
    const BEVFormer& bevFormer() const;
    const OccupancyFlowNet& occupancyFlow() const { return occ_; }
    const WorldModel& worldModel() const;
    const v15::V15Pipeline* v15() const;
    const sota::GaussianFormer3DPipeline* gaussianFormer3D() const;
    const sota::LeWmLatentModel* worldModelSota() const;
    const sota::HJepaHierarchy* hjepaHierarchy() const;

    const pipeline::ISoilBackend* soilBackend() const noexcept { return soilBackend_.get(); }
    const pipeline::IFrontEndBackend* frontEndBackend() const noexcept { return frontEndBackend_.get(); }
    const pipeline::IDetectorBackend* detectorBackend() const noexcept { return detectorBackend_.get(); }
    const pipeline::ITrackerBackend* trackerBackend() const noexcept { return trackerBackend_.get(); }
    const pipeline::IBevBackend* bevBackend() const noexcept { return bevBackend_.get(); }
    const spatial::ISpatialBackend* spatialBackend() const { return spatialBackend_.get(); }
    const pipeline::IWorldModelBackend* worldModelBackend() const noexcept { return worldModelBackend_.get(); }

private:
    const SimConfig& cfg_;
    OccupancyFlowNet occ_;
    std::unique_ptr<pipeline::ISoilBackend> soilBackend_;
    std::unique_ptr<pipeline::IFrontEndBackend> frontEndBackend_;
    std::unique_ptr<pipeline::IDetectorBackend> detectorBackend_;
    std::unique_ptr<pipeline::ITrackerBackend> trackerBackend_;
    std::unique_ptr<pipeline::IBevBackend> bevBackend_;
    std::unique_ptr<spatial::ISpatialBackend> spatialBackend_;
    std::unique_ptr<pipeline::IWorldModelBackend> worldModelBackend_;

    // Pre-allocated hot-path scratch buffers
    std::vector<TrackPriorGpu> trackPriorsScratch_;
    std::vector<ActiveVoxel> pillarSeedScratch_;
    mutable std::vector<OBB> gtDynScratch_;
    mutable std::vector<OBB> gtInRangeScratch_;

    void prepareFrameCpu(const WorldEngine& world, float dt,
                         PerceptionFrameOutput& out);
    void recordBatch1Gpu(VkCommandBuffer cmd, const CameraRigRenderer& rig,
                         float dt, GpuProfiler* profiler);
    void finishBatch1AndRunBatch2(const VulkanContext& ctx,
                                  const CameraRigRenderer& rig,
                                  const WorldEngine& world, float dt,
                                  bool enableShadows, PerceptionFrameOutput& out,
                                  GpuProfiler* profiler);

    EvalMetrics evaluateAgainstGroundTruth(const WorldEngine& world, const PerceptionFrameOutput& out) const;
};

} // namespace cybercab
