# Modular 8-Stage Drop-In Pipeline Architecture

Every perception and planning stage in `cybercab_vulkan_sim` runs behind a lightweight polymorphic interface (`I*Backend`), a zero-allocation CRTP template base (`*BackendBase<Derived>`), FMEA boundary sanitizers ([`PipelineContract.hpp`](../src/perception/pipeline/PipelineContract.hpp)), and a thread-safe Open/Closed factory ([`BackendRegistry.hpp`](../src/core/BackendRegistry.hpp)). Any model can be swapped at runtime via YAML/CLI or dependency injection without changing downstream consumers.

## Pipeline Flow & Separation of Concerns

```mermaid
flowchart LR
  Cams["8-Camera Rig SSBO"] --> Soil["1. ISoilBackend (gpu_soil_v14)"]
  Soil --> FE["2. IFrontEndBackend (none_v14 / v15_photon_plucker)"]
  Cams --> Det["3. IDetectorBackend (rtdetr_v14)"]
  Soil --> Det
  Det --> Trk["4. ITrackerBackend (bytetrack_v14)"]
  Det --> Bev["5. IBevBackend (bevformer_v14)"]
  Soil --> Bev
  Bev --> Spa["6. ISpatialBackend (voxel / gf2 / gf3d)"]
  Trk --> Spa
  Trk --> WM["7. IWorldModelBackend (ghost / lewm / hjepa)"]
  Spa --> WM
  WM --> Pln["8. IPlannerBackend (quintic_rss / autoreg)"]
  Spa --> Obs["VulkanViewer (Voxels / Gaussians / RealityView) + TraceLogger + SpatialMetricsTracker"]
  Pln --> Obs
```

## Stage Contract & Extension Matrix

| Stage | Interface & CRTP Base | Built-In Adapters | Factory Class | YAML / CLI Override |
| :--- | :--- | :--- | :--- | :--- |
| 1. Soil / Integrity | [`ISoilBackend`](../src/perception/pipeline/ISoilBackend.hpp) / `SoilBackendBase` | `GpuSoilDetectorAdapter` (`gpu_soil_v14`) | [`SoilBackendFactory`](../src/perception/pipeline/PerceptionPipelineFactories.hpp) | `soil_mode` / `--soil` |
| 2. Multimodal Front-End | [`IFrontEndBackend`](../src/perception/pipeline/IFrontEndBackend.hpp) / `FrontEndBackendBase` | `NullFrontEndAdapter` (`none_v14`), `V15FrontEndAdapter` (`v15_photon_plucker`) | `FrontEndBackendFactory` | `frontend_mode` / `--frontend` |
| 3. 2D/3D Object Detector | [`IDetectorBackend`](../src/perception/pipeline/IDetectorBackend.hpp) / `DetectorBackendBase` | `RtDetrDetectorAdapter` (`rtdetr_v14`) | `DetectorBackendFactory` | `detector_mode` / `--detector` |
| 4. Multi-Object Tracker | [`ITrackerBackend`](../src/perception/pipeline/ITrackerBackend.hpp) / `TrackerBackendBase` | `ByteTrackBackendAdapter` (`bytetrack_v14`) | `TrackerBackendFactory` | `tracker_mode` / `--tracker` |
| 5. Spatial-Temporal BEV | [`IBevBackend`](../src/perception/pipeline/IBevBackend.hpp) / `BevBackendBase` | `BevFormerBackendAdapter` (`bevformer_v14`) | `BevBackendFactory` | `bev_mode` / `--bev` |
| 6. 3D Spatial Representation | [`ISpatialBackend`](../src/perception/spatial/ISpatialBackend.hpp) / `SpatialBackendBase` | `VoxelGrid`, `GaussianFormer2`, `GaussianFormer3D` | [`SpatialBackendFactory`](../src/perception/spatial/SpatialBackendFactory.hpp) | `spatial_rep_mode` / `--spatial-rep` |
| 7. Predictive World Model | [`IWorldModelBackend`](../src/perception/pipeline/IWorldModelBackend.hpp) / `WorldModelBackendBase` | `KinematicGhost`, `SotaWorldModel` (`lewm` / `hjepa`) | `WorldModelBackendFactory` | `world_model_mode` / `--world-model` |
| 8. Motion Planner | [`IPlannerBackend`](../src/planning/pipeline/IPlannerBackend.hpp) / `PlannerBackendBase` | `QuinticRssPlannerAdapter`, `AutoregressivePlannerAdapter` | [`PlannerBackendFactory`](../src/planning/pipeline/PlannerBackendFactory.hpp) | `planner_mode` / `--planner` |

## Cross-Cutting Guarantees Built Into Every CRTP Base

- **Zero Steady-State Heap Allocations:** Scratch vectors (`candScratch_`, `fallbackScratch_`, `trackPriorsScratch_`, `pillarSeedScratch_`) are reserved once in `init()`.
- **Host SSBO Bridging for CPU Drop-Ins:** When a custom CPU Soil, Detector, or BEV model returns `nullptr` from `custom*SSBO()`, the CRTP base maintains host-visible fallback SSBOs automatically so downstream GPU compute stages (`RT-DETR`, `BEVFormer`, `05_occupancy_flow`, `BevPillarSeedExtractor`) continue working unchanged.
- **Boundary FMEA Sanitization:** `PipelineContract.hpp` validates finite 3D boxes, tracks, ghosts, summaries, voxel/Gaussian coordinates, and planner commands (permitting negative `targetSpeed` only in `gear == -1` reverse) while recording `rejectedInvalidCount` and `fmeaFallback` per stage.
- **Spatial & Visual Placement Consistency:** `OccupancyFlowNet`, `BevPillarSeedExtractor`, `GaussianWorldModel`, and `VulkanViewer` share SE(3) ego-to-world transforms (`ego.pos.y +` elevation, configured cell step sizes for voxels, and `GaussianOverlayMesh` ellipsoid/reprojection checks).

## Adding a Drop-In Replacement in 3 Steps

1. **Subclass the stage CRTP base** (e.g., `TrackerBackendBase<MyOcSort>`, `SpatialBackendBase<Gf3Backend>`, or `PlannerBackendBase<MyDiffusionPlanner>`) and override only `backendId()` plus your inference hook (`inferTracks`, `inferPrimitives`, or `computePlan`).
2. **Wire via Factory or DI:** Register globally with `*BackendFactory::registerBackend("my_mode", ...)` (which automatically registers the YAML/CLI validator in `SimConfig`), or inject directly through [`PerceptionPipelineModules`](../src/perception/PerceptionPipeline.hpp) / `TrajectoryPlanner::setBackend(...)`.
3. **Trace & Benchmark:** Enable [`TraceLogger`](../src/core/TraceLogger.cpp) (`"pipeline_modules"` emits per-stage IDs, counts, rejections, and fallback flags), [`SpatialMetricsTracker`](../src/perception/spatial/SpatialMetricsTracker.hpp) (`"stages"` JSON manifest across Performance, Precision, Decision Making, and Mission Completion), and [`ModuleQualityEvaluator`](../src/perception/metrics/ModuleQualityEvaluator.hpp) (`PipelineQualityScorecard::toJson()` / `toMarkdownTable()`) for per-module I/O SLA gate verification.

## Test Coverage

Verified across **`435/435` CTest tests** (`0` warnings under `-Wall -Wextra -Wpedantic`), including:
- [`test_module_quality_contracts_and_gates.cpp`](../tests/test_module_quality_contracts_and_gates.cpp) & single-unit suites ([`test_unit_math_photon_curve_registry.cpp`](../tests/test_unit_math_photon_curve_registry.cpp), [`test_unit_calibration_corrob_spatial_filters.cpp`](../tests/test_unit_calibration_corrob_spatial_filters.cpp), [`test_unit_heading_signal_kinematic_hash.cpp`](../tests/test_unit_heading_signal_kinematic_hash.cpp), [`test_unit_safety_rss_guidance_sync.cpp`](../tests/test_unit_safety_rss_guidance_sync.cpp)) — 6-module I/O SLA gates (per-class precision/recall/F1/ECE, TTFD, confirmation/ghost persistence age, pole/sign/overhang recall, rollout RMSE, and mission completion) and zero-magic-number single-method verification.
- [`test_pipeline_contracts_and_crtp.cpp`](../tests/test_pipeline_contracts_and_crtp.cpp) — `BackendRegistry`, all 8 custom mode validators, corrupt/reverse FMEA sanitizers, and `0 B` steady-state heap checks across all 7 new CRTP bases.
- [`test_pipeline_dropin_swaps.cpp`](../tests/test_pipeline_dropin_swaps.cpp) — end-to-end Vulkan GPU & DI swaps of all 8 stages, cross-version planners (`v14 --planner autoreg`, `v15 --planner quintic_rss`), and `SpatialMetricsTracker` manifest verification.
- [`test_pipeline_cli_and_yaml_modes.cpp`](../tests/test_pipeline_cli_and_yaml_modes.cpp) — YAML `*_mode` overrides, invalid-mode exceptions, and deterministic `"pipeline_modules"` JSONL emission.
- [`test_gaussian_overlay_mesh.cpp`](../tests/test_gaussian_overlay_mesh.cpp) & [`test_gaussian_empty_space_placement.cpp`](../tests/test_gaussian_empty_space_placement.cpp) — exact SE(3) voxel/ellipsoid coordinates, EWA 2D projection, camera reprojection, and empty-space placement across `v14`/`v15`/`gaussianformer3d`.
