# Spatial Representation Metrics Scorecard (`v14` Voxels vs `v15` Pure Gaussians)

Longitudinal evaluation across **Performance**, **Precision**, **Decision Making**, and **Mission Completion** recorded by [`SpatialMetricsTracker`](../src/perception/spatial/SpatialMetricsTracker.hpp) and verified in [`test_spatial_metrics_benchmark.cpp`](../tests/test_spatial_metrics_benchmark.cpp).

## 1. Are Gaussians Less Resource Intensive Than Voxels?

Yes — when run in **`v15` Pure Gaussian mode (`spatial_rep_mode: auto` -> `gaussians`)** instead of running dense voxels and Gaussians simultaneously (`v15 --spatial-rep legacy`):

| Metric (`v15_pure_gauss_default` vs `v15_legacy_hybrid`) | `v15` Hybrid (`legacy`) | `v15` Pure Gaussians (`auto`) | Delta |
| :--- | ---: | ---: | :--- |
| Dense `60x40x8` Voxel SSBOs (`4 x sizeof(Vec4)`) | `1,200.00 KiB` (`1,228,800 B`) | **`0.00 KiB`** (`VK_NULL_HANDLE`) | **`-100%` VRAM/host SSBOs saved** |
| `6_occ_flow` GPU Dispatch (`ms/frame`) | `0.53 ms` | **`0.00 ms`** (skipped) | **GPU occupancy pass eliminated** |
| Mean CPU+GPU GPU-Timestamp Sum (`ms/frame`) | `2.54 ms` | **`2.08 ms`** | **`-0.46 ms` (`-18.1%`)** |
| Mean Frame Wall Time (`ms/frame`, 48 warm steps) | `5.46 ms` | **`4.36 ms`** | **`-1.10 ms` (`-20.1%`)** |
| Active Primitives Published (`voxels / gaussians`) | `326.5 vox` + `9.8 gauss` | **`0.0 vox` + `9.5 gauss`** | **No duplicate spatial buffers** |
| Dynamic Spatial Precision (within GT OBB + `1.8 m`) | `0.697` | **`0.936`** | **`+0.239` precision** |
| Steady-State Hot-Path Heap Allocations | `0 B` | **`0 B`** | **`0` steady-state allocs** |

> **Pipeline Defaults (`auto` mode):**
> - **`v14` (`--pipeline v14`):** Defaults to **`VoxelGridBackendAdapter`** (`60x40x8` 4D occupancy/flow voxels; headless step 24 shows `vox=271 shad=0`), because Gaussians were introduced in `v15`.
> - **`v15` (`--pipeline v15`):** Defaults to **Pure Gaussians** via `GaussianFormer2BackendAdapter` fed by zero-alloc [`BevPillarSeedExtractor`](../src/perception/spatial/BevPillarSeedExtractor.hpp) (headless step 24 shows `vox=0 shad=0 gauss=7`). Passing `--spatial-rep legacy` or `--spatial-rep gaussianformer3d` re-enables the voxel hybrid modes on demand.

## 2. Four-Pillar Benchmark Comparison (`N = 48` Warm Frames, `320x240`, `nominal`)

Captured directly from `SpatialMetricsBenchmarkTest.FourPillarComparisonAcrossSpatialBackends`:

| Config Label | Backend ID | Wall Mean (ms) | GPU Sum (ms) | `6_occ_flow` (ms) | Voxel SSBOs | Active Voxels | Gaussians | Veh AP | Dyn Spatial P | False AEB | Mean Speed (m/s) | Collisions | Mission |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v14_voxels_default` | `voxel_occ_flow_v14` | 2.66 | 1.50 | 0.46 | 1200.00 KiB | 300.2 | 0.0 | 0.565 | 0.826 | 0 | 9.86 | 0 | PASS |
| `v15_legacy_hybrid` | `gaussianformer2_v15` | 5.46 | 2.54 | 0.53 | 1200.00 KiB | 326.5 | 9.8 | 0.446 | 0.697 | 0 | 9.72 | 0 | PASS |
| `v15_gf3d_hybrid` | `gaussianformer3d_sota` | 5.57 | 2.53 | 0.52 | 1200.00 KiB | 219.9 | 28.5 | 0.446 | 0.726 | 0 | 9.72 | 0 | PASS |
| `v15_pure_gauss_default` | `gaussianformer2_v15` | 4.36 | 2.08 | 0.00 | 0.00 KiB | 0.0 | 9.5 | 0.446 | 0.936 | 0 | 9.72 | 0 | PASS |

## 3. Swapping Future Algorithms (e.g., `v16` GaussianFormer-3) With Separation of Concerns

All planners, world models (`LeWmSceneEncoder`, `GaussianWorldModel`), trace logging (`TraceLogger`), and overlays consume only the shared contract in [`src/perception/spatial/`](../src/perception/spatial/):

1. Implement a subclass of [`SpatialBackendBase<Derived>`](../src/perception/spatial/ISpatialBackend.hpp) (CRTP Template Method enforcing finite-primitive FMEA sanitization, `candidateScratch_` pre-reservation, and zero steady-state allocations) overriding `backendId()`, `usesVoxelGrid()`, `producesGaussians()`, `splatsToVoxels()`, and `inferPrimitives(...)`.
2. Register the mode name via `SimConfig::registerCustomSpatialRepMode(...)` and `SpatialBackendFactory::registerBackend(...)`.
3. Re-run `./build/cybercab_tests --gtest_filter="*FourPillarComparison*:*Pipeline*"` (plus [`SpatialMetricsReport::toJson()` / `toMarkdownRow()`](../src/perception/spatial/SpatialMetricsReport.cpp), which now records all 8 active stage backend IDs in `"stages":{...}`) to compare **Performance**, **Precision**, **Decision Making**, and **Mission Completion** across any dropped-in module without touching unrelated code. See also [MODULAR_PIPELINE_ARCHITECTURE.md](MODULAR_PIPELINE_ARCHITECTURE.md).
