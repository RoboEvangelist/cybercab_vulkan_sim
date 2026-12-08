#include "MetricsEvalHelpers.hpp"
#include "config/SimConfig.hpp"
#include "core/TraceLogger.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "perception/sota/LeWmLatentModel.hpp"
#include "perception/spatial/BevPillarSeedExtractor.hpp"
#include "perception/spatial/SpatialBackendFactory.hpp"
#include "perception/spatial/SpatialObstacleView.hpp"
#include "perception/v15/RoadGaussianSoA.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include <gtest/gtest.h>
#include <json/json.h>
#include <limits>
#include <malloc.h>
#include <sstream>
#include <vector>

namespace cybercab::spatial {
namespace {

using SpatialAbstractionGpuTest = testutil::SharedGpuMetricsTest;

long heapUsedBytes() { return static_cast<long>(::mallinfo2().uordblks); }

V15Gaussian3D mkGauss(float x, float y, float z, float op, float sx, float sy,
                      float sz, SemanticClass sem, bool dyn, float conf = 0.9f) {
  return {{x, y, z, op}, {sx, sy, sz, static_cast<float>(static_cast<int>(sem))},
          {dyn ? 3.0f : 0.0f, 0.0f, 0.0f, dyn ? 1.0f : 0.0f}, {0.5f, 0.6f, 0.7f, conf}};
}

class MockGf3Backend final : public SpatialBackendBase<MockGf3Backend> {
public:
  const char* backendId() const noexcept override { return "gaussianformer3_v16_mock"; }
  bool usesVoxelGrid() const noexcept override { return false; }
  bool producesGaussians() const noexcept override { return true; }
  bool splatsToVoxels() const noexcept override { return false; }
  void inferPrimitives(const SpatialBackendContext& ctx, PerceptionFrameOutput&,
                       std::vector<GaussianPrimitive3D>& out) {
    out.push_back(mkGauss(ctx.ego.pos.x + 8.0f, 0.55f, ctx.ego.pos.z, 0.90f,
                          0.8f, 0.5f, 0.8f, SemanticClass::Static, false, 0.92f));
    out.push_back(mkGauss(ctx.ego.pos.x + 12.0f, 0.8f, ctx.ego.pos.z - 1.5f, 0.88f,
                          0.9f, 0.7f, 2.0f, SemanticClass::Vehicle, true, 0.94f));
    V15Gaussian3D bad = out[0];
    bad.meanOpacity.w = std::numeric_limits<float>::quiet_NaN();
    out.push_back(bad);
  }
};

TEST(SpatialAbstractionUnitTest, ContractValidationCrtpAdapterAndRegistry) {
  EXPECT_FALSE((BevPillarHostView{}).isValid());
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const V15Gaussian3D ok = mkGauss(1, 1, 1, 0.8f, 0.5f, 0.5f, 0.5f, SemanticClass::Static, false);
  EXPECT_TRUE(isValidGaussianPrimitive(ok));
  V15Gaussian3D b0 = ok; b0.meanOpacity.w = 0.0f; EXPECT_FALSE(isValidGaussianPrimitive(b0));
  V15Gaussian3D b1 = ok; b1.meanOpacity.w = 1.2f; EXPECT_FALSE(isValidGaussianPrimitive(b1));
  V15Gaussian3D b2 = ok; b2.scaleSem.y = 1e-5f;   EXPECT_FALSE(isValidGaussianPrimitive(b2));
  V15Gaussian3D b3 = ok; b3.meanOpacity.x = nan;  EXPECT_FALSE(isValidGaussianPrimitive(b3));

  SimConfig::registerCustomSpatialRepMode("");
  SimConfig::registerCustomSpatialRepMode("unit_gf3");
  EXPECT_TRUE(SimConfig::isValidSpatialRepMode("unit_gf3"));
  SimConfig cfg = SimConfig::defaultConfig();
  cfg.spatialRepMode = "unit_gf3";
  EXPECT_TRUE(cfg.isPureGaussian());
  SimConfig::unregisterCustomSpatialRepMode("unit_gf3");
  EXPECT_FALSE(SimConfig::isValidSpatialRepMode("unit_gf3"));

  EgoState ego{};
  PerceptionFrameOutput out{};
  out.spatialGaussians().reserve(kMaxPublishedPrimitives);
  MockGf3Backend mock; mock.init(cfg);
  const SpatialBackendContext sCtx{cfg, ego, nullptr, nullptr, nullptr, nullptr, 0.027f};
  mock.step(sCtx, out);
  EXPECT_TRUE(out.spatialBackend.active);
  EXPECT_STREQ(out.spatialBackend.backendId, "gaussianformer3_v16_mock");
  EXPECT_EQ(out.spatialBackend.primitiveCount, 2u);
  EXPECT_EQ(out.spatialBackend.dynamicPrimitiveCount, 1u);
  EXPECT_EQ(out.spatialBackend.staticPrimitiveCount, 1u);
  EXPECT_EQ(out.spatialBackend.rejectedInvalidCount, 1u);
  const long h0 = heapUsedBytes();
  for (int i = 0; i < 20; ++i) mock.step(sCtx, out);
  EXPECT_EQ(heapUsedBytes() - h0, 0L);

  const std::string js = TraceLogger::formatFrameJson(0, 0.0f, cfg, ego, {}, out, {});
  Json::CharReaderBuilder rb; Json::Value root; std::string err; std::istringstream iss(js);
  ASSERT_TRUE(Json::parseFromStream(rb, iss, &root, &err)) << err;
  EXPECT_EQ(root["spatial_backend"]["rejected_invalid_count"].asUInt(), 1u);
  mock.reset();
}

TEST(SpatialAbstractionUnitTest, BevPillarExtractorAllBranchesAndZeroAlloc) {
  SimConfig cfg = SimConfig::defaultConfig();
  EgoState ego{};
  std::vector<TrackPriorGpu> tracks;
  std::vector<ActiveVoxel> seeds; seeds.reserve(512u);
  BevPillarSeedExtractor::extract(cfg, ego, BevPillarHostView{}, tracks, seeds);
  EXPECT_TRUE(seeds.empty());

  const int n = cfg.bevNx * cfg.bevNy;
  std::vector<Vec4> feat(static_cast<size_t>(n * 4), Vec4{});
  std::vector<Vec4> meta(static_cast<size_t>(n), Vec4{0.0f, 0.04f, 1.0f, 0.0f});
  std::vector<Vec4> zResp(static_cast<size_t>(n), Vec4{});
  auto seedCell = [&](float ex, float ey, Vec4 f0, Vec4 f1, Vec4 f2, Vec4 zr) {
    const int ix = static_cast<int>((ex - cfg.bevMinX) / ((cfg.bevMaxX - cfg.bevMinX) / cfg.bevNx));
    const int iy = static_cast<int>((ey - cfg.bevMinY) / ((cfg.bevMaxY - cfg.bevMinY) / cfg.bevNy));
    const int c = iy * cfg.bevNx + ix;
    meta[c] = {0.95f, 0.04f, 2.0f, 0.0f};
    feat[c * 4 + 0] = f0; feat[c * 4 + 1] = f1; feat[c * 4 + 2] = f2; zResp[c] = zr;
    return c;
  };
  seedCell(12.0f, 0.5f, {0, 0, 0.5f, 0}, {}, {}, {0.8f, 0.8f, 0.2f, 0.1f});
  seedCell(15.0f, 5.5f, {}, {}, {0, 0, 0, 0.9f}, {0.6f, 0.7f, 0.7f, 0.6f});
  seedCell(18.0f, 0.5f, {0, 0, 0.5f, 0}, {}, {}, {0.0f, 0.0f, 0.4f, 0.95f});
  seedCell(10.0f, -6.0f, {0, 0, 0.1f, 0}, {0, 0.9f, 0, 0}, {}, {0.7f, 0.7f, 0.2f, 0.0f});
  seedCell(20.0f, 0.5f, {}, {0.85f, 0, 0, 0}, {}, {0.9f, 0.8f, 0.1f, 0.0f});
  seedCell(1.0f, 0.0f, {}, {}, {}, {0.9f, 0.9f, 0.9f, 0.9f});

  TrackPriorGpu tr{{9.0f, 0.0f, 0.0f, 0.0f},
                   {1.0f, 2.0f, static_cast<float>(SemanticClass::Vehicle), 0.2f},
                   {0.0f, 0.9f, 1.0f, 1.0f}};
  tracks.push_back(tr);
  meta[seedCell(24.0f, 0.0f, {0, 0, 0.5f, 0}, {}, {}, {0.8f, 0.8f, 0.2f, 0})].z = 1.0f;

  const BevPillarHostView view{feat.data(), meta.data(), zResp.data(), cfg.bevNx, cfg.bevNy};
  BevPillarSeedExtractor::extract(cfg, ego, view, tracks, seeds);
  EXPECT_GE(seeds.size(), 5u);
  const long h0 = heapUsedBytes();
  for (int i = 0; i < 20; ++i) BevPillarSeedExtractor::extract(cfg, ego, view, tracks, seeds);
  EXPECT_EQ(heapUsedBytes() - h0, 0L);
}

TEST(SpatialAbstractionUnitTest, ObstacleViewSoAAndOverflowContracts) {
  SimConfig cfg = SimConfig::defaultConfig();
  WorldEngine w(cfg);
  const auto& st = w.ego();
  v15::RoadGaussianSoA soa;
  std::vector<V15Gaussian3D> mix{
    mkGauss(st.pos.x + 8.0f, 0.65f, st.pos.z, 0.90f, 0.4f, 0.5f, 0.4f, SemanticClass::Static, false, 0.90f),
    mkGauss(st.pos.x + 8.0f, 0.65f, st.pos.z + 20.0f, 0.90f, 0.5f, 0.5f, 0.5f, SemanticClass::Static, false, 0.90f),
    mkGauss(st.pos.x + 12.0f, 0.70f, st.pos.z, 0.90f, 0.8f, 0.7f, 1.8f, SemanticClass::Vehicle, true, 0.95f)};
  soa.packRoadBlockingWithOnRoadStatic(w, mix);
  EXPECT_EQ(soa.size(), 2u);
  EXPECT_GT(soa.queryOccupancyProb({st.pos.x + 8.0f, 0.65f, st.pos.z}, 0.0f), 0.7f);

  std::vector<V15Gaussian3D> crowd(v15::RoadGaussianSoA::kMaxGaussians + 5u, mix[2]);
  soa.packRoadBlockingWithOnRoadStatic(w, crowd);
  EXPECT_TRUE(soa.overflowed());

  PerceptionFrameOutput pf{};
  pf.v15Gaussians = mix;
  EXPECT_FALSE(hasBlindSpotVehicleObstacle(pf, st, st.pos.x, st.pos.z, 0.0f, -5.f, 5.f, 2.f, 2.2f, 0.5f));
  int tv = 0, tp = 0, sp = 0;
  accumulateGroundTruthSpatialCounts(pf, w, 60.0f, tv, tp, sp);
  EXPECT_GE(tv + tp + sp, 0);
}

TEST_F(SpatialAbstractionGpuTest, RegisteredMockGaussianFormer3DropInEndToEnd) {
  SpatialBackendFactory::registerBackend("gf3_v16_mock",
    [](const SimConfig&, v15::GaussianWorldModel*) { return std::make_unique<MockGf3Backend>(); });
  SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  cfg.pipelineVersion = "v15"; cfg.spatialRepMode = "gf3_v16_mock";
  WorldEngine world(cfg);
  CameraRigRenderer rig; rig.init(s_ctx, cfg, world);
  PerceptionPipeline pipe(cfg); pipe.init(s_ctx, rig);
  TrajectoryPlanner planner(cfg);
  EXPECT_EQ(pipe.occupancyFlow().voxelStateSSBO().handle(), VK_NULL_HANDLE);

  PerceptionFrameOutput out{}; PlannerCommand cmd{};
  rig.renderAllCameras(world, cfg, 0.0f);
  pipe.runFrame(s_ctx, rig, world, 1.0f / cfg.controlHz, true, out);
  planner.plan(world, out, cmd);
  EXPECT_EQ(out.spatialBackend.rejectedInvalidCount, 1u);
  EXPECT_STREQ(out.spatialBackend.backendId, "gaussianformer3_v16_mock");
  EXPECT_TRUE(out.activeVoxels.empty());
  EXPECT_FALSE(out.v15Gaussians.empty());
  EXPECT_EQ(pipe.gaussianFormer3D(), nullptr);

  sota::LeWmLatentModel lewm; cfg.worldModelMode = "lewm"; lewm.init(cfg);
  sota::LatentVec16 z{}; uint32_t mask = 0u;
  EXPECT_TRUE(lewm.encodeScene(cfg, world, out, z, mask));
  EXPECT_EQ(mask, 0u);
  pipe.destroy(); rig.destroy();
  SpatialBackendFactory::unregisterBackend("gf3_v16_mock");
}

}  // namespace
}  // namespace cybercab::spatial
