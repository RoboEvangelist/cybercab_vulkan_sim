# cybercab_vulkan_sim

A modular, zero-hot-path-allocation **C++ + Vulkan** simulation of the **Tesla Cybercab** 8-camera surround vision, GPU deep perception (v14 & opt-in FSD v15), 4D occupancy/Gaussian world modeling, uncertainty-aware planning, and SAT multi-body physics.

## Key Capabilities
- **100% C++ + GLSL Compute/Graphics (Vulkan):** No Python runtime or external heavy model downloads required; shaders compile directly to SPIR-V via `glslangValidator`.
- **Configurable Architecture Switch (`simulation.pipeline_version` in `config/cybercab_sim.yaml` or `--pipeline v14|v15`):**
  - **`v14` (default):** RT-DETR + ByteTrack + BEVFormer + 4D Occupancy/Flow + Occlusion Shadows + World Model + quintic RSS planner (`01_soil_detect`..`06_world_model`).
  - **`v15` (opt-in):** All 7 FSD v15 modules gated behind `cfg.isV15()`:
    1. **ISP-Bypass Photon Front-End & Calibration:** 14-bit linear photon tensor (`photon.glsl`), Poisson-Gaussian noise, log illumination/detail frequency split (`v15_freq_split.comp`), [`LinearBoxDownsampler`](src/perception/v15/LinearBoxDownsampler.hpp), plus condition-aware logit-temperature calibration ([`ConfidenceCalibrator.hpp`](src/perception/ConfidenceCalibrator.hpp)).
    2. **Online Self-Calibration & Dual-Branch Virtual Rectifier:** 36-frame sliding-window Manhattan IRLS pitch/roll solver (`v15_self_calib.comp`) + 10 virtual pinhole views incl. VRU `-12 deg` and Elevated `+5 deg` (`v15_virtual_rectify.comp`).
    3. **Multimodal Tokenization & Pure-Vision Signal FSM:** 48 kHz quad-mic `AudioTokenizer` (Doppler + 360-deg siren bearing), 100 Hz `KinematicNavEncoder`, 5x5 Plucker `PatchTokenizer` ring (`7,680` tokens/frame, `v15_patch_tokenize.comp`), and pure-vision traffic light classifier/lane associator/HMM-FSM ([`SignalPerception.hpp`](src/perception/SignalPerception.hpp)).
    4. **Self-Supervised Latent Predictor (`LatentPredictor`):** Forward-corridor novelty inflation on `forwardEpistemicSigma` plus sparse/KV-cache/FP16 compute telemetry.
    5. **Persistent SE(3) Static Spatial Memory:** Ego-warped `60x40` static map with dynamic occlusion masking, selective refresh skipping, physical camera-housing stereo grouping, and range-weighted RGB/vertical-edge consensus (`v15_static_memory.comp`).
    6. **3D/4D Gaussian World Model & Open-Set Protection:** GaussianFormer-2 occupancy, 4D rollout, Zwicker/Kerbl EWA `320x180` splatting (`v15_gaussian_splat.comp`), SIMD-friendly [`RoadGaussianSoA`](src/perception/v15/RoadGaussianSoA.hpp) occupancy cache, zero-alloc empty-space spatial filters ([`GaussianSpatialFilter.hpp`](src/perception/GaussianSpatialFilter.hpp)), and `v15` raised-cargo + grounded on-road static voxel protection ([`StaticVoxelGuard.hpp`](src/planning/v15/StaticVoxelGuard.hpp)).
    7. **Autoregressive Middle-of-Lane Planner (`AutoregressivePolicy` + `AutoregSafety`):** Sequential `(x, y, v, kappa)` lane-center rollout (`+/-1.95 m`), bounded truck shy-away, `YIELDING_SIREN`, and `Autoshift D/R`.
- **Stage 1 Spatial Representation Switch (`simulation.spatial_rep_mode` or `--spatial-rep auto|gaussians|legacy|gaussianformer3d`):**
  - **`auto` (default):** Version-aware default — keeps **Voxels (`voxel_occ_flow_v14`)** as the default for `v14`, and switches `v15` to **Pure Gaussians (`gaussianformer2_v15`)** seeded directly from `HOST_CACHED` BEV pillars ([`BevPillarSeedExtractor`](src/perception/spatial/BevPillarSeedExtractor.hpp)), skipping `6_occ_flow` GPU dispatch and `1,200 KiB` dense voxel SSBOs (`-18.1%` GPU stage time, `-20.1%` wall time, `+0.239` dynamic spatial precision; see [metrics scorecard](docs/SPATIAL_METRICS_SCORECARD.md)).
  - **`gaussians`:** Forces Pure Gaussian mode (no dense voxel SSBOs) on either `v14` or `v15`.
  - **`legacy`:** Forces legacy GPU voxel (`v14`) or hybrid GPU voxel + `GaussianWorldModel` (`v15`) execution.
  - **`gaussianformer3d` (opt-in, ICRA 2026 / arXiv:2505.10685):** Runs [`GaussianFormer3DPipeline`](src/perception/sota/GaussianFormer3DPipeline.hpp) (`VoxelToGaussianInit` with [`GaussianSpatialFilter.hpp`](src/perception/GaussianSpatialFilter.hpp) sign-bleed, vehicle-ray & grounded-column filtering -> `DeformableAttention3D` -> `GaussianToVoxelSplatter`), with YAML voxel/volume tuning (`occupancy_flow.step_x/y/z` + `gaussianformer3d.*`).
  - **Fully Modular 8-Stage Drop-In Architecture & Per-Module I/O SLA Gates ([architecture guide](docs/MODULAR_PIPELINE_ARCHITECTURE.md)):** Every perception and planning stage (`ISoilBackend`, `IFrontEndBackend`, `IDetectorBackend`, `ITrackerBackend`, `IBevBackend`, [`ISpatialBackend`](src/perception/spatial/ISpatialBackend.hpp), `IWorldModelBackend`, `IPlannerBackend`) uses a polymorphic interface + zero-alloc CRTP base + [`BackendRegistry`](src/core/BackendRegistry.hpp) factory + FMEA [`PipelineContract`](src/perception/pipeline/PipelineContract.hpp) + 4-pillar [`SpatialMetricsTracker`](src/perception/spatial/SpatialMetricsTracker.hpp) + 6-module [`ModuleQualityEvaluator`](src/perception/metrics/ModuleQualityEvaluator.hpp) ([`ModuleQualityContract.hpp`](src/perception/metrics/ModuleQualityContract.hpp)). Every stage boundary and closed-loop run checks quantitative SLAs for `soil_frontend` (Shannon patch entropy & epistemic monotonicity), `detector_3d` (per-class `Vehicle`/`Pedestrian`/`SignalSign` Precision, Recall, F1, 3D RMSE, ECE, confusions & empty-space ghosts), `tracker_lifecycle` (TTFD, confirmation age, existence recall, ghost-track persistence age, MOTA/MOTP/IDSW & 2-sigma coverage), `spatial_3d` (pole/sign/overhang recall & position error, dynamic road-user precision/recall & empty-space ghost rate), `world_model` (future ghost rollout RMSE), and `planner_mission` (collisions, red-light/RSS compliance, false AEBs & mission completion) with JSON/Markdown scorecard export, while enabling independent model swaps via YAML/CLI (`--soil`, `--frontend`, `--detector`, `--tracker`, `--bev`, `--spatial-rep`, `--world-model`, `--planner`) or constructor DI.
- **Static Road-User & VRU Heading Stability + Hallucination Guards:** Validated 3-mechanism heading estimation combining calibrated pinhole 2D aspect shape-axis fusion (`H1`), anisotropic motion-observability & geodesic `SO(2)` velocity latching (`H2`), and stopped yaw-uncertainty propagation with circular-Gaussian OBB extent marginalization (`H3`) ([`HeadingEstimator.hpp`](src/perception/HeadingEstimator.hpp), [`HeadingMath.hpp`](src/perception/HeadingMath.hpp)), paired with multi-camera corroboration ([`MultiCamCorroboration.hpp`](src/perception/MultiCamCorroboration.hpp)) and foreground sign-cone bleed / off-road vehicle reflection filters ([`GaussianSpatialFilter.hpp`](src/perception/GaussianSpatialFilter.hpp)).
- **Stage 2/3 World Model & Hierarchical JEPA Switch (`simulation.world_model_mode` or `--world-model legacy|lewm|hjepa`):**
  - **`legacy` (default):** Existing Stage-2 world model and planners.
  - **`lewm` (opt-in, [arXiv:2603.19312](https://arxiv.org/abs/2603.19312)):** SIGReg-regularized `16D` latent encoder ([`LeWmSceneEncoder`](src/perception/sota/LeWmSceneEncoder.hpp)) and action-conditioned rollout engine ([`LeWmLatentModel`](src/perception/sota/LeWmLatentModel.hpp)) with binary weight loading (`--world-model-weights`) and full FMEA fallback.
  - **`hjepa` (opt-in, Zhang et al. Oct 2026 / Zhu et al. Sep 2026):** 2-level hierarchical world model ([`HJepaHierarchy`](src/perception/sota/HJepaHierarchy.hpp)) pairing a `3.0 s` Level-2 macro subgoal planner with a `1.5 s` deterministic CEM action optimizer downstream-guarded by RSS/AEB ([report](docs/v15/stage2_lewm_hjepa_ab_report.md)): improves NAVSIM PDMS (`0.9793 -> 0.9833`), `v15:hardbrake` jerk (`17.42 -> 5.75`, `0` vs `13` AEBs), `night_glare_jaywalk` clearance (`0.18 -> 1.08 m`), and composes with `gaussianformer3d` (`VehAP 0.444 -> 0.496`, `<= 0.20 ms` CPU, `0 B` heap allocs).
- **8-Camera Calibrated Surround Matrix & HDR Night Lighting:** Concurrent offscreen rendering across 4 camera presets (`half` `320x240`, `full` `640x480`, `cybercab_binned` `1448x938`, `cybercab` `2896x1876`) with `day` / `night_glare` HDR + RCCB mosaic support via [`cam_isp_soil.comp`](shaders/cam_isp_soil.comp).
- **Interactive HUD & Hardened FSD v15 Reality Window:** `MAILBOX_KHR` low-latency swapchain pacing (`choosePreferredPresentMode` with `FIFO_KHR` fallback) paired with zero-alloc `36 Hz` physics-to-display pose interpolation ([`VisualWorldInterpolator.hpp`](src/app/VisualWorldInterpolator.hpp)), `VoxelOverlayCacheKey` dirty-checking, stack-formatted `FRAME:` EMA readout, clickable mode/layer/scenario controls, 8-camera live matrix overlays (`Neural`, `RGB`, `Calib`, `SoilHeatmap`, `VoxelReproj`), `U`-toggled 3D Gaussian ellipsoid viewport overlay ([`GaussianOverlayMesh`](src/app/GaussianOverlayMesh.hpp)), 2-layer foreground-over-translucent-static EWA Reality View with `R/N/D` gear, `AEB`/`MRM` alerts & live world-model HUD lines, `NaN`/degenerate-splat & stale-buffer guards, zero steady-state UI heap allocations, per-stage GPU profiling, and JSONL tracing.
- **Zero-Allocation Hot Path & 5-Phase FMEA Hardening:** Fused camera-render + Batch-1 command submission (`runCamerasAndFrame`), ReBAR `DEVICE_LOCAL | HOST_VISIBLE` dynamic buffers ([`VulkanBuffer::createDeviceUpload`](src/core/VulkanBuffer.hpp) with graceful fallback), prebaked rigid local-space vehicle/pedestrian/`CybercabMesh` templates, packed BEV prior track masks & tight AABB support-cone bounds, pre-windowed `AudioTokenizer` Goertzel cache, `CalibSolver` fallback guard, zero-copy mapped `LatentPredictor` ring readback, `HOST_CACHED` SSBO readbacks, compact 2-slot backbone motion history, SIMD-friendly [`RoadGaussianSoA`](src/perception/v15/RoadGaussianSoA.hpp) planner queries, direct `JsonWriter` zero-alloc [`TraceLogger`](src/core/TraceLogger.hpp) serialization, reusable [`GpuProfiler`](src/core/GpuProfiler.hpp) spans, and 5-phase FMEA guards across safety corridors, `night_glare` ISP, CLI/YAML validation, and non-finite telemetry sanitization (`0 B` steady-state hot-path heap delta, IEEE-754 bit-exact trace parity).

## Project Structure
```text
cybercab_vulkan_sim/
├── CMakeLists.txt                  # Modular libs: cybercab_core/world/perception/planning
├── config/cybercab_sim.yaml        # 8-camera calibration, pipeline_version (v14/v15), RSS & vehicle params
├── config/v15_policy.yaml          # Tunable v15 autoregressive rollout, OBB safety & latent predictor params
├── docs/v15/                       # Architecture docs, A/B evaluation reports & paper references
├── shaders/                        # GLSL graphics & compute shaders (v14 + v15_*.comp + include/*.glsl)
├── src/
│   ├── core/                       # VulkanContext, Buffer, Image, Pipeline, Profiler, TraceLogger, Math
│   ├── config/                     # YAML config loaders (SimConfig, V15PolicyConfig)
│   ├── world/                      # Road splines, SAT/IDM/Helbing physics, unknown obstacles, CybercabMesh
│   ├── sensors/                    # 8-camera Vulkan renderer, HDR/RCCB & Brown-Conrady ISP (CameraRigRenderer)
│   ├── perception/                 # v14 stages, ByteTrack, ConfidenceCalibrator, GaussianSpatialFilter, HeadingEstimator, metrics/, spatial/, v15/, sota/
│   ├── planning/                   # v14 quintic RSS planner, SafetyCommon, RssCorridor, v15/, sota/
│   ├── app/                        # Interactive SDL2 + Vulkan HUD viewer, VisualWorldInterpolator, GaussianOverlayMesh & bitmap font
│   └── main.cpp                    # Interactive / headless CLI entry point
└── tests/                          # 435 GoogleTest/CTest tests (module SLA gates/unit math & safety/heading/contracts/drop-in swaps/v14/v15/spatial/FMEA)
```

## Dependencies (Ubuntu / Debian)
```bash
sudo apt update && sudo apt install -y \
  build-essential cmake glslang-tools \
  libvulkan-dev libsdl2-dev libyaml-cpp-dev \
  libjsoncpp-dev libeigen3-dev libgtest-dev
```

## Build & Test
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

## Running the Simulation

### Interactive Vulkan GUI (requires display)
```bash
# Run default v14
./build/cybercab_sim --config config/cybercab_sim.yaml

# Or run FSD v15 via CLI flag without altering config/cybercab_sim.yaml
./build/cybercab_sim --config config/cybercab_sim.yaml --pipeline v15
```
- **Mouse:** Drag to orbit 3D view, scroll to zoom; click HUD buttons/checkboxes or camera cards directly.
- **Keys:** `1`–`5` (camera overlays), `V` (3D Twin / FSD Voxel / BEV Tactical), `R` (cycle `320x240` / `640x480` / `1448x938` / `2896x1876`), `Space` (Auto / `WASD` manual drive), `B` (RSS/AEB shield), `Tab` / `C` (select/soil camera), `O/U/H/F/M/E/K/G/P` (toggle overlays incl. `U` for 3D Gaussians), `F1`–`F6` (Jaywalk, Occluded, HardBrake, SoilFront, Reset, ForceRed).

### Headless GPU Mode & Tracing
```bash
./build/cybercab_sim --config config/cybercab_sim.yaml --pipeline v15 --headless --scenario nominal --steps 120 --trace /tmp/trace_v15.jsonl
```
Options:
- `--config <path.yaml>` (defaults to `config/cybercab_sim.yaml`; loads `config/v15_policy.yaml`)
- `--pipeline v14|v15` (overrides `simulation.pipeline_version`)
- `--spatial-rep auto|gaussians|legacy|gaussianformer3d` (`auto` default: `v14` -> Voxels, `v15` -> Pure Gaussians)
- `--world-model legacy|lewm|hjepa` (overrides `simulation.world_model_mode`)
- `--soil` / `--frontend` / `--detector` / `--tracker` / `--bev` / `--planner` (swap individual pipeline stages via `simulation.*_mode`)
- `--world-model-weights <path.bin>` (optional binary weights for `lewm`/`hjepa`; defaults to analytical)
- `--lighting day|night_glare` (selects daytime or HDR night-glare rendering)
- `--scenario nominal|jaywalk|occluded|hardbrake|soil_front|soil_mrm|siren|red_light`
- `--steps N` (control ticks at 36 Hz)
- `--res half|full|cybercab_binned|cybercab` (`320x240`, `640x480`, `1448x938`, or `2896x1876` per camera; default `half`)
- `--trace <out.jsonl>` (per-frame telemetry, tracks, perception metrics & GPU stage timings)
- `--dump-dir <dir>` (save 8-camera PPM mosaic frames)
- `--car-dump <out.bmp>` (save offscreen side + 3/4 Cybercab render snapshot)

## References
- **GaussianFormer3D** (ICRA 2026, [arXiv:2505.10685](https://arxiv.org/abs/2505.10685)) — Multi-modal 3D Gaussian semantic occupancy with 3D deformable attention.
- **LeWorldModel (LeWM)** (Maes et al., [arXiv:2603.19312](https://arxiv.org/abs/2603.19312)) — Action-conditioned JEPA latent dynamics & SIGReg regularization.
- **H-JEPA & AD-E2E-JEPA** (Zhang et al., Oct 2026; Zhu et al., Sep 2026) — Multi-timescale hierarchical subgoal JEPA & compressed latent driving rollouts.
- **NAVSIM** (Dauner et al., NeurIPS 2024 [arXiv:2406.15349](https://arxiv.org/abs/2406.15349)) — Predictive Driver Model Score (`PDMS`) closed-loop safety/comfort evaluation.
- **GaussianFormer / GaussianFormer-2** (Huang et al., ECCV 2024 [arXiv:2405.17429](https://arxiv.org/abs/2405.17429); CVPR 2025 [arXiv:2412.04384](https://arxiv.org/abs/2412.04384)) — 3D semantic Gaussians & probabilistic occupancy superposition.
- **3D Gaussian Splatting & EWA Splatting** (Kerbl et al., SIGGRAPH 2023 [arXiv:2308.04079](https://arxiv.org/abs/2308.04079); Zwicker et al., IEEE TVCG 2002) — Reality View EWA projection & alpha compositing.
- **BEVFormer** (Li et al., ECCV 2022 [arXiv:2203.17270](https://arxiv.org/abs/2203.17270)) — Spatial-temporal BEV lifting.
- **RT-DETR** (Zhao et al., CVPR 2024 [arXiv:2304.08069](https://arxiv.org/abs/2304.08069)) — Real-time multi-scale object detection.
- **ByteTrack** (Zhang et al., ECCV 2022 [arXiv:2110.06864](https://arxiv.org/abs/2110.06864)) — Multi-object association & tracking.
- **Occ3D / SurroundOcc** (Tian et al., NeurIPS 2023 [arXiv:2304.14365](https://arxiv.org/abs/2304.14365); Wei et al., ICCV 2023 [arXiv:2303.09551](https://arxiv.org/abs/2303.09551)) — `0.4 m` / `0.5 m` 3D occupancy voxel benchmarks.
- **Responsibility-Sensitive Safety (RSS)** (Shalev-Shwartz et al., [arXiv:1708.06374](https://arxiv.org/abs/1708.06374)) — Stopping-distance & corridor safety envelope.
- **The Art of Writing Efficient Programs** (Fedor Pikus, Packt, 2021) — Cache-friendly SoA layout, memory-hierarchy & allocation-free hot-path optimization.
- **Agentic Code Reasoning** (Ugare & Chandra, Meta, [arXiv:2603.01896](https://arxiv.org/abs/2603.01896)) — Structured verification methodology.
