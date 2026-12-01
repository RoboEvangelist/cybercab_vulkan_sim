#include "config/SimConfig.hpp"
#include "perception/sota/DeformableAttention3D.hpp"
#include "perception/sota/Gaussian3DTypes.hpp"
#include "perception/sota/GaussianToVoxelSplatter.hpp"
#include "perception/sota/HJepaHierarchy.hpp"
#include "perception/sota/LeWmLatentModel.hpp"
#include "perception/sota/LeWmSceneEncoder.hpp"
#include "perception/sota/LeWmTypes.hpp"
#include "planning/SafetyCommon.hpp"
#include "planning/sota/WorldModelGuidance.hpp"
#include "planning/v15/AutoregSafety.hpp"
#include "world/WorldEngine.hpp"

#include <gtest/gtest.h>
#include <malloc.h>
#include <cmath>
#include <filesystem>
#include <set>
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

TEST(Phase1Phase2FmeaTest, SafetyCommonHelpersAndZeroAllocBehaviorAssign) {
  std::array<SoilCameraSummary, 8> cams{};
  for (int i = 0; i < 8; ++i) cams[static_cast<size_t>(i)].camIndex = i;
  cams[0].meanSoilProb = 0.80f;
  cams[0].tokenWeight = 0.20f;
  EXPECT_TRUE(safety::isCameraBlinded(cams[0]));
  EXPECT_EQ(safety::countSoiledForwardCameras(cams), 1);
  EXPECT_FALSE(safety::isForwardSoilRedundancyLost(cams));
  cams[1].meanSoilProb = 0.72f;
  cams[1].tokenWeight = 0.25f;
  cams[2].meanSoilProb = 0.65f;
  cams[2].tokenWeight = 0.30f;
  EXPECT_TRUE(safety::isForwardSoilRedundancyLost(cams));

  EXPECT_FLOAT_EQ(safety::signedLongitudinalSpeed({3.0f, 0.0f, 4.0f}, 0.6f, 0.8f), 5.0f);

  std::string beh;
  beh.reserve(32u);
  const void* origPtr = beh.data();
  safety::assignBehaviorString(beh, "SENSOR_SOILED_MRM");
  EXPECT_EQ(beh, "SENSOR_SOILED_MRM");
  EXPECT_EQ(beh.data(), origPtr);
  safety::assignBehaviorString(beh, "AEB_EMERGENCY_BRAKE");
  EXPECT_EQ(beh, "AEB_EMERGENCY_BRAKE");
  EXPECT_EQ(beh.data(), origPtr);
}

TEST(Phase1Phase2FmeaTest, AutoregSafetyNoAllocHandlesBlindAndZeroSpeed) {
  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);
  PerceptionFrameOutput perc{};
  for (int i = 0; i < 3; ++i) {
    perc.soilCameras[static_cast<size_t>(i)].meanSoilProb = 0.85f;
    perc.soilCameras[static_cast<size_t>(i)].tokenWeight = 0.15f;
  }
  const std::vector<Vec3> corrPts;
  const std::vector<float> corrArc;
  const v15::SafetyEvalInput in{
    cfg, world.ego(), perc, corrPts, corrArc, 8.5f, 40.0f, false, false, nullptr};
  const auto out = v15::evaluateAutoregSafetyNoAlloc(world, in, "CRUISING", 0.0f);
  EXPECT_TRUE(out.forwardRedundancyLost);
  EXPECT_STREQ(out.behavior, "SENSOR_SOILED_MRM");
  EXPECT_FLOAT_EQ(out.desiredSpeed, 0.0f);
}

TEST(Phase1Phase2FmeaTest, GaussianSplatterExcludesOccShadowSupportsFineGridAndPedTrack) {
  sota::Gaussian3DPrimitive occOnly{};
  occOnly.mean = {2.0f, 0.8f, 3.0f};
  occOnly.scale = {0.8f, 0.8f, 0.8f};
  occOnly.opacity = 0.90f;
  occOnly.semLogits.fill(-4.0f);
  occOnly.semLogits[static_cast<size_t>(SemanticClass::OccShadow)] = 6.0f;

  sota::Gaussian3DPrimitive staticObj{};
  staticObj.mean = {2.0f, 0.8f, 3.0f};
  staticObj.scale = {0.8f, 0.8f, 0.8f};
  staticObj.opacity = 0.65f;
  staticObj.semLogits.fill(-4.0f);
  staticObj.semLogits[static_cast<size_t>(SemanticClass::Static)] = 4.0f;

  SemanticClass outSem = SemanticClass::Empty;
  Vec3 outVel{};
  float outSigma = 0.0f;
  std::vector<sota::Gaussian3DPrimitive> list{occOnly, staticObj};
  const float occProb = sota::GaussianToVoxelSplatter::queryVoxelOccupancyAndSemantic(
    list, {2.0f, 0.8f, 3.0f}, 9.0f, outSem, outVel, outSigma);
  EXPECT_GT(occProb, 0.5f);
  EXPECT_EQ(outSem, SemanticClass::Static);

  // Fine 0.2m voxel grid span test (>2 cells along forward axis for a 2.18m truck/sedan).
  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);
  const EgoState& ego = world.ego();
  const sota::Quat3D egoQ = sota::Quat3D::fromYaw(ego.yaw);
  const Vec3 fwdVec = egoQ.rotateVector({0.0f, 0.0f, 1.0f});

  sota::Gaussian3DPrimitive veh{};
  veh.mean = ego.pos + fwdVec * 8.0f + Vec3{0.0f, 0.8f, 0.0f};
  veh.scale = {0.96f, 0.72f, 2.18f};
  veh.rot = egoQ;
  veh.opacity = 0.92f;
  veh.isDynamic = true;
  veh.fromTrack = true;
  veh.confidence = 0.92f;
  veh.semLogits.fill(-4.0f);
  veh.semLogits[static_cast<size_t>(SemanticClass::Vehicle)] = 6.0f;

  sota::GaussianToVoxelSplatter splatter;
  sota::GaussianFormer3DConfig fineGf{};
  fineGf.splatVoxelStepX = 0.20f;
  fineGf.splatVoxelStepY = 0.20f;
  fineGf.splatVoxelStepZ = 0.20f;
  std::vector<ActiveVoxel> fineVox;
  splatter.splatToVoxels(cfg, fineGf, ego, {veh}, fineVox);
  std::set<int> xBuckets;
  for (const auto& v : fineVox) {
    if (v.sem == SemanticClass::Vehicle) {
      xBuckets.insert(static_cast<int>(std::lround(v.egoX / 0.20f)));
    }
  }
  EXPECT_GE(xBuckets.size(), 6u);

  // Sub-voxel pedestrian track must still produce at least one Pedestrian voxel on 0.85m grid.
  sota::Gaussian3DPrimitive ped{};
  ped.mean = ego.pos + fwdVec * 6.5f + Vec3{0.0f, 0.85f, 0.0f};
  ped.scale = {0.32f, 0.90f, 0.32f};
  ped.rot = egoQ;
  ped.opacity = 0.90f;
  ped.isDynamic = true;
  ped.fromTrack = true;
  ped.confidence = 0.90f;
  ped.semLogits.fill(-4.0f);
  ped.semLogits[static_cast<size_t>(SemanticClass::Pedestrian)] = 6.0f;

  std::vector<ActiveVoxel> stdVox;
  splatter.splatToVoxels(cfg, sota::GaussianFormer3DConfig{}, ego, {ped}, stdVox);
  bool sawPed = false;
  for (const auto& v : stdVox) {
    if (v.sem == SemanticClass::Pedestrian) sawPed = true;
  }
  EXPECT_TRUE(sawPed);
}

TEST(Phase1Phase2FmeaTest, DeformableAttentionDoesNotBindStaticGaussianToDynamicTrack) {
  sota::Gaussian3DPrimitive statG{};
  statG.mean = {10.0f, 0.8f, 20.0f};
  statG.scale = {0.6f, 0.6f, 0.6f};
  statG.rot = sota::Quat3D::fromYaw(0.0f);
  statG.opacity = 0.80f;
  statG.isDynamic = false;
  statG.fromStaticMem = false;
  statG.semLogits.fill(-3.0f);
  statG.semLogits[static_cast<size_t>(SemanticClass::Static)] = 4.0f;

  Track3D vehTrack{};
  vehTrack.trackId = 7;
  vehTrack.semantic = SemanticClass::Vehicle;
  vehTrack.state = TrackState::Tracked;
  vehTrack.worldPos = {10.6f, 0.0f, 20.6f};
  vehTrack.worldVel = {6.0f, 0.0f, 0.0f};
  vehTrack.halfExtents = {0.96f, 0.72f, 2.18f};
  vehTrack.yaw = 0.75f;
  vehTrack.score = 0.95f;

  std::vector<sota::Gaussian3DPrimitive> gs{statG};
  std::vector<ActiveVoxel> vox;
  std::vector<Track3D> tracks{vehTrack};
  sota::DeformableAttention3D attn;
  uint32_t corrob = 0u;
  float meanRes = 0.0f;
  attn.refineWithViews(
    sota::GaussianFormer3DConfig{}, {}, {}, vox, tracks, gs, corrob, meanRes);
  EXPECT_EQ(gs[0].argmaxSemantic(), SemanticClass::Static);
  EXPECT_NEAR(gs[0].mean.x, 10.0f, 1e-4f);
  EXPECT_NEAR(gs[0].rot.toYaw(), 0.0f, 1e-4f);
}

TEST(Phase1Phase2FmeaTest, LeWmSceneEncoderOncomingBlindSpotAndNorthStopSign) {
  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);
  const sota::LeWmWeights weights = sota::LeWmWeights::defaultAnalytical();

  // Put ego in Lane 1 (+1.95m left) on South straight facing +X (yaw = pi/2).
  auto& ego = world.mutableEgo();
  const float uSouth = world.findClosestLoopU(ego.pos);
  const Vec3 cPt = world.centerline().getPointAt(uSouth);
  const Vec3 tan = world.centerline().getTangentAt(uSouth);
  const Vec3 left{tan.z, 0.0f, -tan.x};
  ego.pos = cPt + left * 1.95f;
  ego.yaw = std::atan2(tan.x, tan.z);
  ego.speed = 9.0f;

  PerceptionFrameOutput perc{};
  Track3D oncoming{};
  oncoming.trackId = 1;
  oncoming.semantic = SemanticClass::Vehicle;
  oncoming.state = TrackState::Tracked;
  oncoming.worldPos = ego.pos + tan * 18.0f;
  oncoming.worldVel = tan * (-12.0f);  // Opposite direction in Lane 1.
  oncoming.halfExtents = {0.96f, 0.72f, 2.18f};
  perc.tracks.push_back(oncoming);

  sota::LatentVec16 z{}, raw{};
  uint32_t fault = 0u;
  EXPECT_TRUE(sota::encodeSceneLatent16(cfg, world, perc, weights, z, fault, &raw));
  EXPECT_GT(raw[9], 0.25f);

  // Move ego back to Lane 0 (-1.95m) and test right-lane overtaking rear blind spot at sFwd=-10m.
  ego.pos = cPt - left * 1.95f;
  ego.speed = 6.0f;
  perc.tracks.clear();
  Track3D rearFast{};
  rearFast.trackId = 2;
  rearFast.semantic = SemanticClass::Vehicle;
  rearFast.state = TrackState::Tracked;
  const float bumperFwd = ego.hz + ego.centerOffsetForward;
  rearFast.worldPos = cPt + left * 1.95f + tan * (bumperFwd - 10.0f);
  rearFast.worldVel = tan * 14.0f;
  rearFast.halfExtents = {0.96f, 0.72f, 2.18f};
  perc.tracks.push_back(rearFast);
  EXPECT_TRUE(sota::encodeSceneLatent16(cfg, world, perc, weights, z, fault, &raw));
  EXPECT_GT(raw[10], 0.15f);

  // Northern stop sign (z < -36, x in 13..40): verify frontBumperX decreases risk ahead (x>14.5)
  // vs passed. On North straight, tan is (-1,0,0), yaw = -pi/2, sE = -1.
  perc.tracks.clear();
  ego.pos = {22.0f, 0.0f, -45.9f};
  ego.yaw = -kPi * 0.5f;
  ego.passedStopSignCooldown = 0.0f;
  sota::LatentVec16 rawNorthFar{};
  EXPECT_TRUE(sota::encodeSceneLatent16(cfg, world, perc, weights, z, fault, &rawNorthFar));
  ego.pos = {18.2f, 0.0f, -45.9f};
  sota::LatentVec16 rawNorthNear{};
  EXPECT_TRUE(sota::encodeSceneLatent16(cfg, world, perc, weights, z, fault, &rawNorthNear));
  EXPECT_GT(rawNorthNear[13], rawNorthFar[13]);
}

TEST(Phase1Phase2FmeaTest, LeWmSigRegRankCollapseAndPreClampOverflowFmea) {
  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  sota::LeWmLatentModel model;
  model.init(cfg);

  sota::SigRegMetrics m{};
  for (int i = 0; i < 8; ++i) {
    sota::LatentVec16 rank1Z{};
    rank1Z[0] = (i % 2 == 0) ? 1.5f : -1.5f;  // High variance on dim 0 only -> effRank == 1.0
    m = model.updateSigReg(rank1Z, 1.0f);
  }
  EXPECT_LT(m.effRank, 1.05f);
  EXPECT_GT(m.effRank, 0.90f);

  const auto p = std::filesystem::temp_directory_path() / "cybercab_phase2_huge_dyna.bin";
  std::filesystem::remove(p);
  sota::LeWmWeights hugeW = sota::LeWmWeights::defaultAnalytical();
  hugeW.dynA[0][0] = 50.0f;  // Pre-clamp rollout state exceeds kLeWmMaxLatentNorm.
  ASSERT_TRUE(hugeW.saveBinary(p.string()));
  SimConfig customCfg = cfg;
  customCfg.wmSota.weightsPath = p.string();
  sota::LeWmLatentModel hugeModel;
  hugeModel.init(customCfg);
  sota::LatentVec16 z0{};
  z0[0] = 1.0f;
  sota::LatentVec16 zNext{};
  EXPECT_FALSE(hugeModel.predictNext(z0, {}, 0.25f, zNext));
  std::filesystem::remove(p);
}

TEST(Phase1Phase2FmeaTest, HJepaStopHoldBlindReturnAndGuidanceBoundsAndZeroHeapGrowth) {
  const SimConfig cfg = SimConfig::loadFromYaml(resolveAssetPath("config/cybercab_sim.yaml"));
  WorldEngine world(cfg);
  sota::LeWmLatentModel model;
  model.init(cfg);

  sota::LatentVec16 z{};
  const auto stopMacro = sota::HJepaHierarchy::planMacroSubgoal(
    cfg, world.ego(), z, model, true, false);
  EXPECT_EQ(stopMacro.code, sota::MacroSubgoal::StopHold);
  uint32_t cemFault = 0u;
  const auto cem = sota::HJepaHierarchy::optimizeActionCem(
    cfg, world.ego(), z, stopMacro, model, -1.95f, 1.0f, cemFault);
  EXPECT_TRUE(cem.valid);
  EXPECT_LT(cem.recommendedSpeedScale, 0.20f);

  // In Lane 1 with blind-spot occupied (z[10] = 0.8), must NOT pick ReturnRight.
  sota::LatentVec16 zBlind = {};
  zBlind[1] = 1.0f;
  zBlind[10] = 0.8f;
  const auto lane1Macro = sota::HJepaHierarchy::planMacroSubgoal(
    cfg, world.ego(), zBlind, model, false, false);
  EXPECT_NE(lane1Macro.code, sota::MacroSubgoal::ReturnRight);

  // FMEA fallback lock + guidance soil guard & 34f cap.
  sota::HJepaHierarchy hjepa;
  PerceptionFrameOutput perc{};
  WorldModelSotaSummary sum{};
  sum.active = true;
  sum.fmeaFallbackTriggered = true;
  sum.macroSubgoalCode = static_cast<int>(sota::MacroSubgoal::StopHold);
  sum.recommendedSpeedScale = 0.0f;
  hjepa.runHierarchy(cfg, world, perc, model, z, sum);
  EXPECT_EQ(sum.macroSubgoalCode, static_cast<int>(sota::MacroSubgoal::StopHold));
  EXPECT_FLOAT_EQ(sum.recommendedSpeedScale, 0.0f);

  SimConfig hjepaCfg = cfg;
  hjepaCfg.worldModelMode = "hjepa";
  perc.worldModelSota = {};
  perc.worldModelSota.active = true;
  perc.worldModelSota.hierarchical = true;
  perc.worldModelSota.macroSubgoalCode = static_cast<int>(sota::MacroSubgoal::KeepLane);
  perc.worldModelSota.recommendedLatM = -1.95f;
  const float gCost = sota::candidateGuidanceCost(hjepaCfg, perc, 1.95f, 1, 0, false);
  EXPECT_LE(gCost, 34.0f);
  EXPECT_GT(gCost, 20.0f);
  for (int c = 0; c < 3; ++c) {
    perc.soilCameras[static_cast<size_t>(c)].meanSoilProb = 0.85f;
    perc.soilCameras[static_cast<size_t>(c)].tokenWeight = 0.15f;
  }
  EXPECT_FLOAT_EQ(sota::candidateGuidanceCost(hjepaCfg, perc, 1.95f, 1, 0, false), 0.0f);

  // Zero net heap growth over 500 steady-state world-model steps.
  perc = PerceptionFrameOutput{};
  WorldModelSotaSummary wmOut{};
  for (int w = 0; w < 10; ++w) {
    model.stepFrame(hjepaCfg, world, perc, 0.05f, wmOut);
    hjepa.runHierarchy(hjepaCfg, world, perc, model, model.lastLatent(), wmOut);
  }
  const long heapBefore = currentHeapUsedBytes();
  for (int i = 0; i < 500; ++i) {
    model.stepFrame(hjepaCfg, world, perc, 0.05f, wmOut);
    hjepa.runHierarchy(hjepaCfg, world, perc, model, model.lastLatent(), wmOut);
  }
  EXPECT_EQ(currentHeapUsedBytes(), heapBefore);
}

}  // namespace
}  // namespace cybercab
