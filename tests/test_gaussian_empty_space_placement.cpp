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

using GaussianEmptySpaceGpuTest = testutil::SharedGpuMetricsTest;

constexpr float kMaxInitDistM = 999.0f;
constexpr int kMaxSemanticClassIdx = 7;
constexpr float kNominalRoadEdgeRadiusM = 4.6f;

constexpr float kUnitBaseMinConf = 0.25f;
constexpr float kWeakSignTestConf = 0.45f;
constexpr float kStrongSignTestConf = 0.60f;
constexpr int kSingleCamCount = 1;
constexpr int kMultiCamCount = 2;
constexpr int kLostGhostHits = 3;
constexpr float kLostGhostAgeSec = 0.15f;
constexpr float kNominalTrackPosSigmaM = 0.70f;
constexpr int kCorridorLostHits = 8;
constexpr float kCorridorLostAgeSec = 0.45f;
constexpr float kCorridorLostPosSigmaM = 0.80f;
constexpr float kOutsideCorridorPosXM = 42.0f;
constexpr float kOutsideCorridorPosYM = 1.5f;
constexpr int kOutsideCorridorHits = 12;
constexpr float kOutsideCorridorRetainedAgeSec = 0.20f;
constexpr float kOutsideCorridorExpiredAgeSec = 0.35f;
constexpr int kLostPedHits = 4;
constexpr float kLostPedAgeSec = 0.25f;
constexpr float kFarHorizonPosXM = 60.0f;
constexpr float kGhostTrackCenterYM = 0.7f;
constexpr float kNearZeroVelMps = 0.1f;
constexpr float kOffRoadBldgPosXM = 10.0f;
constexpr float kOffRoadBldgPosZM = -11.0f;
constexpr float kOffRoadDriftVelXMps = 0.2f;
constexpr int kZeroAllocLoopIters = 100;
constexpr int kExpectedZeroAllocSink = 600;

constexpr int kClosedLoopSteps = 150;
constexpr int kEarlyEvalStep = 30;
constexpr int kLateEvalStep = 150;
constexpr float kInGtMaxDistM = 2.5f;
constexpr float kEmptyGrayGoldMinDistM = 4.0f;
constexpr float kEmptyVehicleMinDistM = 6.5f;
constexpr int kMaxFrameGaussians = 260;
constexpr double kMinInGtFraction = 0.80;
constexpr int kMaxFrameEmptyGrayGold = 10;
constexpr int kMaxTotalEmptySigns150 = 30;
constexpr int kMaxTotalEmptyVehicles150 = 40;

long currentHeapUsedBytes() {
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
  return static_cast<long>(::mallinfo2().uordblks);
#else
  return static_cast<long>(::mallinfo().uordblks);
#endif
}

float distToObbXZ(const OBB& b, float x, float z) {
  const float dx = x - b.cx;
  const float dz = z - b.cz;
  const float c = std::cos(b.yaw);
  const float s = std::sin(b.yaw);
  const float ox = std::max(0.0f, std::abs(dx * c - dz * s) - b.hx);
  const float oz = std::max(0.0f, std::abs(dx * s + dz * c) - b.hz);
  return std::hypot(ox, oz);
}

float minDistToGtGeometryXZ(const WorldEngine& world,
                            const std::vector<OBB>& allGt,
                            const V15Gaussian3D& g) {
  float minD = kMaxInitDistM;
  const float gx = g.meanOpacity.x;
  const float gz = g.meanOpacity.z;
  for (const auto& b : allGt) {
    minD = std::min(minD, distToObbXZ(b, gx, gz));
  }
  const int sem = std::clamp(
    static_cast<int>(std::lround(g.scaleSem.w)), 0, kMaxSemanticClassIdx);
  if (sem == static_cast<int>(SemanticClass::Curb)) {
    const float u = world.findClosestLoopU({gx, 0.0f, gz});
    const Vec3 cPt = world.centerline().getPointAt(u);
    const float edgeDist =
      std::abs(std::hypot(gx - cPt.x, gz - cPt.z) - kNominalRoadEdgeRadiusM);
    minD = std::min(minD, edgeDist);
  }
  return minD;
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

  ActiveVoxel weakSign = fgSign;
  weakSign.confidence = kWeakSignTestConf;
  ActiveVoxel strongSign = fgSign;
  strongSign.confidence = kStrongSignTestConf;
  EXPECT_FALSE(shouldSeedVoxelForGaussian(weakSign, kUnitBaseMinConf));
  EXPECT_TRUE(shouldSeedVoxelForGaussian(strongSign, kUnitBaseMinConf));

  const Mat4 isoFromW = BEVFormer::worldFromIsoEgo(ego).inverseRigid();
  Track3D lostGhost = truck;
  lostGhost.state = TrackState::Lost;
  lostGhost.corroboratingCamCount = kSingleCamCount;
  lostGhost.hits = kLostGhostHits;
  lostGhost.timeSinceUpdateSec = kLostGhostAgeSec;
  lostGhost.posSigmaM = kNominalTrackPosSigmaM;
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromW, lostGhost));

  Track3D lostCorrob = lostGhost;
  lostCorrob.corroboratingCamCount = kMultiCamCount;
  lostCorrob.hits = kCorridorLostHits;
  lostCorrob.timeSinceUpdateSec = kCorridorLostAgeSec;
  lostCorrob.posSigmaM = kCorridorLostPosSigmaM;
  EXPECT_FALSE(shouldSkipTrackForGaussian(isoFromW, lostCorrob));

  Track3D lostOutsideCorrob = lostCorrob;
  lostOutsideCorrob.worldPos = {kOutsideCorridorPosXM, kOutsideCorridorPosYM, 0.0f};
  lostOutsideCorrob.hits = kOutsideCorridorHits;
  lostOutsideCorrob.timeSinceUpdateSec = kOutsideCorridorRetainedAgeSec;
  EXPECT_FALSE(shouldSkipTrackForGaussian(isoFromW, lostOutsideCorrob));
  lostOutsideCorrob.timeSinceUpdateSec = kOutsideCorridorExpiredAgeSec;
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromW, lostOutsideCorrob));

  Track3D lostPed = lostGhost;
  lostPed.semantic = SemanticClass::Pedestrian;
  lostPed.corroboratingCamCount = kSingleCamCount;
  lostPed.hits = kLostPedHits;
  lostPed.timeSinceUpdateSec = kLostPedAgeSec;
  lostPed.posSigmaM = kNominalTrackPosSigmaM;
  EXPECT_FALSE(shouldSkipTrackForGaussian(isoFromW, lostPed));

  Track3D farHorizonGhost = truck;
  farHorizonGhost.state = TrackState::Tracked;
  farHorizonGhost.corroboratingCamCount = kMultiCamCount;
  farHorizonGhost.hits = kLostPedHits;
  farHorizonGhost.worldPos = {kFarHorizonPosXM, kGhostTrackCenterYM, 0.0f};
  farHorizonGhost.worldVel = {kNearZeroVelMps, 0.0f, kNearZeroVelMps};
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromW, farHorizonGhost));

  Track3D offRoadBldgGhost = truck;
  offRoadBldgGhost.state = TrackState::Tracked;
  offRoadBldgGhost.corroboratingCamCount = kSingleCamCount;
  offRoadBldgGhost.hits = kLostGhostHits;
  offRoadBldgGhost.worldPos = {kOffRoadBldgPosXM, kGhostTrackCenterYM, kOffRoadBldgPosZM};
  offRoadBldgGhost.worldVel = {kOffRoadDriftVelXMps, 0.0f, kNearZeroVelMps};
  EXPECT_TRUE(shouldSkipTrackForGaussian(isoFromW, offRoadBldgGhost));

  const long heapBefore = currentHeapUsedBytes();
  int sink = 0;
  for (int i = 0; i < kZeroAllocLoopIters; ++i) {
    signFilter.build(vox);
    groundCols.build(cfg, nx, ny, vox);
    vehRays.build(ego, tracks);
    mask.buildFromVoxelsShadowsAndTracks(
      cfg, nx, ny, ego, vox, nullptr, tracks, signFilter);
    sink += mask.hasSupport(occIx, occIy, nx, ny) ? 1 : 0;
    sink += signFilter.isRadialSignBleed(bleedFar) ? 1 : 0;
    sink += shouldSeedVoxelForGaussian(onRoadWeak, kUnitBaseMinConf) ? 1 : 0;
    sink += groundCols.isDetachedHighStatic(cfg, nx, ny, detachedSkyTop) ? 1 : 0;
    sink += vehRays.isVehicleRaySmear(vehRayBg) ? 1 : 0;
    sink += shouldSkipTrackForGaussian(isoFromW, lostGhost) ? 1 : 0;
  }
  const long heapAfter = currentHeapUsedBytes();
  EXPECT_EQ(sink, kExpectedZeroAllocSink);
  EXPECT_EQ(heapAfter - heapBefore, 0L);
}

TEST_F(GaussianEmptySpaceGpuTest,
       NoSpuriousGrayOrGoldGaussiansInEmptyInterBuildingGaps) {
  struct ModeSpec {
    const char* pipeVer;
    const char* spatialRep;
  };
  const ModeSpec modes[] = {
    {"v15", "auto"},
    {"v15", "legacy"},
    {"v15", "gaussianformer3d"},
    {"v14", "gaussianformer3d"},
  };

  for (const auto& m : modes) {
    SimConfig cfg =
      SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
    cfg.pipelineVersion = m.pipeVer;
    cfg.spatialRepMode = m.spatialRep;
    cfg.initialResMode = "half";

    WorldEngine world(cfg);
    CameraRigRenderer rig;
    rig.init(s_ctx, cfg, world);
    PerceptionPipeline pipe(cfg);
    pipe.init(s_ctx, rig);
    TrajectoryPlanner planner(cfg);

    PerceptionFrameOutput out{};
    PlannerCommand cmd{};
    const float dt = 1.0f / cfg.controlHz;
    int emptySign150 = 0;
    int emptyVeh150 = 0;

    for (int s = 1; s <= kClosedLoopSteps; ++s) {
      pipe.runCamerasAndFrame(
        s_ctx, rig, world, static_cast<float>(s) * dt, dt, true, out, nullptr);
      planner.plan(world, out, cmd);
      ASSERT_FALSE(world.lastContact().occurred)
        << m.pipeVer << "+" << m.spatialRep << " step=" << s;

      const std::vector<OBB> allGt = world.allGroundTruthOBBs();
      for (const auto& g : out.v15Gaussians) {
        const int sem = std::clamp(
          static_cast<int>(std::lround(g.scaleSem.w)), 0, kMaxSemanticClassIdx);
        if (sem == static_cast<int>(SemanticClass::SignalSign)) {
          if (minDistToGtGeometryXZ(world, allGt, g) > kEmptyGrayGoldMinDistM) {
            ++emptySign150;
          }
        } else if (sem == static_cast<int>(SemanticClass::Vehicle)) {
          if (minDistToGtGeometryXZ(world, allGt, g) > kEmptyVehicleMinDistM) {
            ++emptyVeh150;
          }
        }
      }

      if (s == kEarlyEvalStep || s == kLateEvalStep) {
        const int tot = static_cast<int>(out.v15Gaussians.size());
        int inGt = 0;
        int emptyGrayGold = 0;
        for (const auto& g : out.v15Gaussians) {
          const float d = minDistToGtGeometryXZ(world, allGt, g);
          if (d <= kInGtMaxDistM) {
            ++inGt;
          } else if (d > kEmptyGrayGoldMinDistM) {
            const int sem = std::clamp(
              static_cast<int>(std::lround(g.scaleSem.w)), 0, kMaxSemanticClassIdx);
            if (sem == static_cast<int>(SemanticClass::Static) ||
                sem == static_cast<int>(SemanticClass::SignalSign)) {
              ++emptyGrayGold;
            }
          }
        }
        const double gtFrac =
          (tot > 0) ? (static_cast<double>(inGt) / static_cast<double>(tot)) : 0.0;
        std::printf(
          "[GAUSS_PLACE] %s+%s step=%d total=%d inGT(<=2.5m)=%d (%.1f%%) emptyGrayGold(>4m)=%d\n",
          m.pipeVer, m.spatialRep, s, tot, inGt, gtFrac * 100.0, emptyGrayGold);
        EXPECT_GT(tot, 0) << m.pipeVer << "+" << m.spatialRep << " step=" << s;
        EXPECT_LT(tot, kMaxFrameGaussians) << m.pipeVer << "+" << m.spatialRep << " step=" << s;
        EXPECT_GE(gtFrac, kMinInGtFraction) << m.pipeVer << "+" << m.spatialRep << " step=" << s;
        EXPECT_LE(emptyGrayGold, kMaxFrameEmptyGrayGold)
          << m.pipeVer << "+" << m.spatialRep << " step=" << s;
      }

      world.stepAgents(dt);
      world.stepEgoAndPhysics(dt, cmd, {});
    }

    std::printf(
      "[GAUSS_HALLUC_150] %s+%s emptySign(>4m)=%d emptyVeh(>6.5m)=%d\n",
      m.pipeVer, m.spatialRep, emptySign150, emptyVeh150);
    EXPECT_LE(emptySign150, kMaxTotalEmptySigns150) << m.pipeVer << "+" << m.spatialRep;
    EXPECT_LE(emptyVeh150, kMaxTotalEmptyVehicles150) << m.pipeVer << "+" << m.spatialRep;

    pipe.destroy();
    rig.destroy();
  }
}

} // namespace
} // namespace cybercab
