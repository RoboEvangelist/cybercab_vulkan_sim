#include "MetricsEvalHelpers.hpp"
#include "perception/GaussianSpatialFilter.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "planning/TrajectoryPlanner.hpp"

#include <gtest/gtest.h>
#include <malloc.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace cybercab {
namespace {

long currentHeapUsedBytes() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
  return static_cast<long>(::mallinfo2().uordblks);
#else
  return static_cast<long>(::mallinfo().uordblks);
#endif
}

TEST(GaussianSpatialFilterUnitTest,
     SuppressesRadialSignBleedAndUncorroboratedEmptyCellsZeroAlloc) {
  std::vector<ActiveVoxel> vox;
  ActiveVoxel fgSign{};
  fgSign.egoX = 8.0f;
  fgSign.egoY = 0.2f;
  fgSign.wy = 1.5f;
  fgSign.sem = SemanticClass::SignalSign;
  fgSign.confidence = 0.85f;
  vox.push_back(fgSign);

  ActiveVoxel lateralMast = fgSign;
  lateralMast.egoX = 8.5f;
  lateralMast.egoY = -6.0f;
  vox.push_back(lateralMast);

  ActiveVoxel bleedMid = fgSign;
  bleedMid.egoX = 12.5f;
  bleedMid.egoY = 0.4f;
  vox.push_back(bleedMid);

  ActiveVoxel bleedFar = fgSign;
  bleedFar.egoX = 16.0f;
  bleedFar.egoY = 0.5f;
  vox.push_back(bleedFar);

  ForegroundSignConeFilter signFilter;
  signFilter.build(vox);
  EXPECT_FALSE(signFilter.isRadialSignBleed(fgSign));
  EXPECT_FALSE(signFilter.isRadialSignBleed(lateralMast));
  EXPECT_TRUE(signFilter.isRadialSignBleed(bleedMid));
  EXPECT_TRUE(signFilter.isRadialSignBleed(bleedFar));

  ActiveVoxel onRoadWeak{};
  onRoadWeak.egoX = 10.0f;
  onRoadWeak.egoY = 1.8f;
  onRoadWeak.wy = 0.6f;
  onRoadWeak.sem = SemanticClass::Static;
  onRoadWeak.confidence = 0.30f;
  EXPECT_TRUE(shouldSeedVoxelForGaussian(onRoadWeak, 0.25f));

  ActiveVoxel offRoadWeak = onRoadWeak;
  offRoadWeak.egoY = 12.5f;
  EXPECT_FALSE(shouldSeedVoxelForGaussian(offRoadWeak, 0.25f));

  ActiveVoxel offRoadStrong = offRoadWeak;
  offRoadStrong.confidence = 0.65f;
  EXPECT_TRUE(shouldSeedVoxelForGaussian(offRoadStrong, 0.25f));

  const SimConfig cfg =
    SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  EgoState ego{};
  ego.pos = {0.0f, 0.0f, 0.0f};
  ego.yaw = kPi * 0.5f;
  Track3D truck{};
  truck.state = TrackState::Tracked;
  truck.semantic = SemanticClass::Vehicle;
  truck.worldPos = {10.0f, 1.5f, 0.0f};
  truck.halfExtents = {1.2f, 1.5f, 2.9f};
  std::vector<Track3D> tracks{truck};

  const int nx = cfg.bevNx;
  const int ny = cfg.bevNy;
  const float cellDx = (cfg.bevMaxX - cfg.bevMinX) / static_cast<float>(nx);
  const float cellDy = (cfg.bevMaxY - cfg.bevMinY) / static_cast<float>(ny);
  const int occIx = static_cast<int>(std::floor((18.0f - cfg.bevMinX) / cellDx));
  const int occIy = static_cast<int>(std::floor((0.0f - cfg.bevMinY) / cellDy));
  const int empIx = static_cast<int>(std::floor((18.0f - cfg.bevMinX) / cellDx));
  const int empIy = static_cast<int>(std::floor((-16.0f - cfg.bevMinY) / cellDy));

  BevSupportMask mask;
  mask.buildFromVoxelsShadowsAndTracks(
    cfg, nx, ny, ego, vox, nullptr, tracks, signFilter);
  EXPECT_TRUE(mask.hasSupport(occIx, occIy, nx, ny));
  EXPECT_FALSE(mask.hasSupport(empIx, empIy, nx, ny));

  ActiveVoxel bldgLow{};
  bldgLow.egoX = 20.0f;
  bldgLow.egoY = 14.0f;
  bldgLow.wy = 0.8f;
  bldgLow.sem = SemanticClass::Static;
  bldgLow.confidence = 0.80f;
  vox.push_back(bldgLow);

  ActiveVoxel bldgTop = bldgLow;
  bldgTop.wy = 3.75f;
  ActiveVoxel detachedSkyTop = bldgTop;
  detachedSkyTop.egoX = 28.0f;
  detachedSkyTop.egoY = -6.0f;
  ActiveVoxel overhangTop = detachedSkyTop;
  overhangTop.sem = SemanticClass::Overhang;

  GroundedStaticColumnFilter groundCols;
  groundCols.build(cfg, nx, ny, vox);
  EXPECT_FALSE(groundCols.isDetachedHighStatic(cfg, nx, ny, bldgTop));
  EXPECT_TRUE(groundCols.isDetachedHighStatic(cfg, nx, ny, detachedSkyTop));
  EXPECT_FALSE(groundCols.isDetachedHighStatic(cfg, nx, ny, overhangTop));

  TrackedVehicleRayFilter vehRays;
  vehRays.build(ego, tracks);
  ActiveVoxel vehRayFg{};
  vehRayFg.egoX = 6.0f;
  vehRayFg.egoY = 0.2f;
  vehRayFg.wy = 0.8f;
  vehRayFg.sem = SemanticClass::Vehicle;
  vehRayFg.confidence = 0.85f;
  ActiveVoxel vehRayBg = vehRayFg;
  vehRayBg.egoX = 16.0f;
  vehRayBg.egoY = -0.3f;
  ActiveVoxel vehSideLane = vehRayFg;
  vehSideLane.egoX = 10.0f;
  vehSideLane.egoY = -3.6f;
  ActiveVoxel vehOffRoad = vehRayFg;
  vehOffRoad.egoX = 12.0f;
  vehOffRoad.egoY = 8.0f;
  ActiveVoxel vehCloserObs = vehRayFg;
  vehCloserObs.egoX = 3.8f;
  vehCloserObs.egoY = 0.1f;

  EXPECT_TRUE(vehRays.isVehicleRaySmear(vehRayFg));
  EXPECT_TRUE(vehRays.isVehicleRaySmear(vehRayBg));
  EXPECT_FALSE(vehRays.isVehicleRaySmear(vehCloserObs));
  EXPECT_FALSE(vehRays.isVehicleRaySmear(vehSideLane));
  EXPECT_FALSE(vehRays.isVehicleRaySmear(fgSign));
  EXPECT_FALSE(shouldSeedVoxelForGaussian(vehOffRoad, 0.25f));

  const long heapBefore = currentHeapUsedBytes();
  int sink = 0;
  for (int i = 0; i < 100; ++i) {
    signFilter.build(vox);
    groundCols.build(cfg, nx, ny, vox);
    vehRays.build(ego, tracks);
    mask.buildFromVoxelsShadowsAndTracks(
      cfg, nx, ny, ego, vox, nullptr, tracks, signFilter);
    sink += mask.hasSupport(occIx, occIy, nx, ny) ? 1 : 0;
    sink += signFilter.isRadialSignBleed(bleedFar) ? 1 : 0;
    sink += shouldSeedVoxelForGaussian(onRoadWeak, 0.25f) ? 1 : 0;
    sink += groundCols.isDetachedHighStatic(cfg, nx, ny, detachedSkyTop) ? 1 : 0;
    sink += vehRays.isVehicleRaySmear(vehRayBg) ? 1 : 0;
  }
  const long heapAfter = currentHeapUsedBytes();
  EXPECT_EQ(sink, 500);
  EXPECT_EQ(heapAfter - heapBefore, 0L);
}

} // namespace
} // namespace cybercab
