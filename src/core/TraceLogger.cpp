#include "core/TraceLogger.hpp"
#include "perception/HeadingMath.hpp"
#include "planning/SafetyCommon.hpp"
#include <cmath>
#include <cstdio>
#include <string_view>

namespace cybercab {
namespace {

float finiteOrZero(float v) {
  return (std::isfinite(v) && v != 0.0f) ? v : 0.0f;
}

double finiteOrZeroD(double v) {
  return (std::isfinite(v) && v != 0.0) ? v : 0.0;
}

class JsonWriter {
public:
  explicit JsonWriter(std::string& out) : out_(out) {
    out_.clear();
    out_.push_back('{');
  }

  void finish() { out_.push_back('}'); }

  void beginObject(std::string_view key) {
    commaIfNeeded();
    appendKey(key);
    out_.push_back('{');
    needComma_ = false;
  }

  void endObject() {
    out_.push_back('}');
    needComma_ = true;
  }

  void beginArray(std::string_view key) {
    commaIfNeeded();
    appendKey(key);
    out_.push_back('[');
    needComma_ = false;
  }

  void endArray() {
    out_.push_back(']');
    needComma_ = true;
  }

  void beginElemObject() {
    commaIfNeeded();
    out_.push_back('{');
    needComma_ = false;
  }

  void fieldInt(std::string_view key, int val) {
    commaIfNeeded();
    appendKey(key);
    appendFmt("%d", val);
    needComma_ = true;
  }

  void fieldUInt(std::string_view key, uint32_t val) {
    commaIfNeeded();
    appendKey(key);
    appendFmt("%u", val);
    needComma_ = true;
  }

  void fieldBool(std::string_view key, bool val) {
    commaIfNeeded();
    appendKey(key);
    out_.append(val ? "true" : "false");
    needComma_ = true;
  }

  void fieldFloat(std::string_view key, float val) {
    commaIfNeeded();
    appendKey(key);
    appendFmt("%.9g", static_cast<double>(finiteOrZero(val)));
    needComma_ = true;
  }

  void fieldDouble(std::string_view key, double val) {
    commaIfNeeded();
    appendKey(key);
    appendFmt("%.15g", finiteOrZeroD(val));
    needComma_ = true;
  }

  void fieldStr(std::string_view key, std::string_view val) {
    commaIfNeeded();
    appendKey(key);
    appendEscapedString(val);
    needComma_ = true;
  }

private:
  void commaIfNeeded() {
    if (needComma_) out_.push_back(',');
  }

  void appendKey(std::string_view key) {
    appendEscapedString(key);
    out_.push_back(':');
  }

  template <typename T>
  void appendFmt(const char* fmt, T val) {
    char buf[48];
    const int n = std::snprintf(buf, sizeof(buf), fmt, val);
    if (n > 0) {
      out_.append(buf, static_cast<size_t>(std::min<int>(n, sizeof(buf) - 1)));
    }
  }

  void appendEscapedString(std::string_view sv) {
    out_.push_back('"');
    for (unsigned char ch : sv) {
      switch (ch) {
        case '"': out_.append("\\\""); break;
        case '\\': out_.append("\\\\"); break;
        case '\b': out_.append("\\b"); break;
        case '\f': out_.append("\\f"); break;
        case '\n': out_.append("\\n"); break;
        case '\r': out_.append("\\r"); break;
        case '\t': out_.append("\\t"); break;
        default:
          if (ch < 0x20u) {
            char ubuf[7];
            std::snprintf(ubuf, sizeof(ubuf), "\\u%04x", static_cast<unsigned>(ch));
            out_.append(ubuf, 6u);
          } else {
            out_.push_back(static_cast<char>(ch));
          }
          break;
      }
    }
    out_.push_back('"');
  }

  std::string& out_;
  bool needComma_ = false;
};

void writeStageModule(JsonWriter& jw, std::string_view key,
                      const pipeline::StageModuleTelemetry& m,
                      bool includeCpuMs) {
  jw.beginObject(key);
  jw.fieldBool("active", m.active);
  jw.fieldStr("backend_id", m.backendId ? m.backendId : "none");
  jw.fieldUInt("output_count", m.outputCount);
  jw.fieldUInt("rejected_invalid_count", m.rejectedInvalidCount);
  jw.fieldBool("fmea_fallback", m.fmeaFallback);
  if (includeCpuMs) {
    jw.fieldFloat("stage_cpu_ms", m.stageCpuMs);
  }
  jw.endObject();
}

} // namespace

TraceLogger::~TraceLogger() {
  close();
}

bool TraceLogger::open(const std::string& jsonlPath) {
  close();
  lineScratch_.reserve(8192u);
  file_.open(jsonlPath, std::ios::out | std::ios::trunc);
  return file_.is_open();
}

void TraceLogger::close() {
  if (file_.is_open()) {
    file_.close();
  }
}

void TraceLogger::logFrame(int stepIdx, float simTimeSec,
                           const SimConfig& cfg,
                           const EgoState& ego,
                           const PlannerCommand& cmd,
                           const PerceptionFrameOutput& perc,
                           const ContactEvent& contact) {
  if (!file_.is_open()) return;
  formatFrameJsonTo(lineScratch_, stepIdx, simTimeSec, cfg, ego, cmd, perc, contact);
  lineScratch_.push_back('\n');
  file_.write(lineScratch_.data(), static_cast<std::streamsize>(lineScratch_.size()));
}

void TraceLogger::formatFrameJsonTo(std::string& out,
                                    int stepIdx, float simTimeSec,
                                    const SimConfig& cfg,
                                    const EgoState& ego,
                                    const PlannerCommand& cmd,
                                    const PerceptionFrameOutput& perc,
                                    const ContactEvent& contact) {
  if (out.capacity() < 4096u) out.reserve(4096u);
  JsonWriter jw(out);
  jw.fieldInt("step", stepIdx);
  jw.fieldFloat("time_sec", simTimeSec);

  jw.beginObject("ego");
  jw.fieldFloat("x", ego.pos.x);
  jw.fieldFloat("z", ego.pos.z);
  jw.fieldFloat("yaw", ego.yaw);
  jw.fieldFloat("speed_ms", ego.speed);
  jw.fieldFloat("accel_ms2", ego.accel);
  jw.fieldFloat("steer_rad", ego.steerAngle);
  jw.fieldFloat("pitch_rad", ego.pitch);
  jw.fieldFloat("roll_rad", ego.roll);
  jw.fieldStr("behavior", cmd.behaviorState);
  jw.fieldFloat("rss_safe_dist_m", cmd.rssSafeDist);
  jw.fieldFloat("min_obs_dist_m", cmd.minObstacleDist);
  jw.fieldBool("aeb_active", cmd.aebActive);
  jw.endObject();

  jw.beginArray("soil");
  for (int c = 0; c < 8; ++c) {
    jw.beginElemObject();
    if (c < static_cast<int>(cfg.cameras.size())) {
      jw.fieldStr("cam", cfg.cameras[c].id);
      jw.fieldBool("gt_soiled", cfg.cameras[c].soiled);
    } else {
      jw.fieldStr("cam", "");
      jw.fieldBool("gt_soiled", false);
    }
    jw.fieldFloat("soil_prob", perc.soilCameras[c].meanSoilProb);
    jw.fieldFloat("token_weight", perc.soilCameras[c].tokenWeight);
    jw.fieldFloat("epistemic_var", perc.soilCameras[c].meanEpistemicVar);
    jw.endObject();
  }
  jw.endArray();
  jw.fieldFloat("forward_epistemic_sigma", perc.forwardEpistemicSigma);
  jw.fieldInt("soiled_fwd_cams", safety::countSoiledForwardCameras(perc.soilCameras));

  jw.beginArray("tracks");
  for (const auto& t : perc.tracks) {
    jw.beginElemObject();
    jw.fieldInt("id", t.trackId);
    jw.fieldInt("sem", static_cast<int>(t.semantic));
    jw.fieldFloat("x", t.worldPos.x);
    jw.fieldFloat("z", t.worldPos.z);
    jw.fieldFloat("vx", t.worldVel.x);
    jw.fieldFloat("vz", t.worldVel.z);
    jw.fieldFloat("yaw", t.yaw);
    jw.fieldFloat("yaw_sigma_rad", t.yawSigmaRad);
    jw.fieldFloat("heading_entropy", normalizedHeadingEntropy(t.yawSigmaRad));
    jw.fieldBool("heading_locked", t.headingLocked);
    jw.fieldFloat("score", t.score);
    jw.fieldFloat("pos_sigma_m", t.posSigmaM);
    jw.fieldBool("low_conf_stage2", t.matchedLowConf);
    jw.fieldInt("hits", t.hits);
    jw.fieldFloat("age_sec", t.timeSinceUpdateSec);
    jw.fieldInt("corrob_cams", t.corroboratingCamCount);
    jw.fieldInt("corrob_mask", static_cast<int>(t.corroboratingCamMask));
    jw.endObject();
  }
  jw.endArray();

  jw.beginObject("bevformer");
  jw.fieldInt("observed_cells", perc.bevSummary.observedCells);
  jw.fieldFloat("mean_observability", perc.bevSummary.meanObservability);
  jw.fieldFloat("mean_epistemic_var", perc.bevSummary.meanEpistemicVar);
  jw.endObject();

  jw.fieldInt("observed_voxels", static_cast<int>(perc.activeVoxels.size()));
  jw.fieldInt("shadow_voxels", static_cast<int>(perc.shadowVoxels.size()));
  jw.fieldInt("world_ghosts", static_cast<int>(perc.worldGhosts.size()));
  jw.fieldInt("detections_2d", static_cast<int>(perc.detections2D.size()));
  jw.fieldInt("detections_3d", static_cast<int>(perc.detections3D.size()));

  jw.beginObject("eval_metrics");
  jw.fieldDouble("det_recall", perc.eval.detRecall);
  jw.fieldDouble("det_precision", perc.eval.detPrecision);
  jw.fieldDouble("pos_rmse_m", perc.eval.trackPosRmseM);
  jw.fieldInt("matched_gt", perc.eval.matchedGtObjects);
  jw.fieldInt("total_gt", perc.eval.totalGtDynamic);
  jw.fieldInt("ghost_ped_dets", perc.eval.ghostPedDetections);
  jw.fieldInt("ghost_veh_dets", perc.eval.ghostVehDetections);
  jw.fieldInt("misclassified_trucks", perc.eval.misclassifiedTrucks);
  jw.fieldInt("truck_veh_voxels", perc.eval.truckVehVoxels);
  jw.fieldInt("truck_ped_voxels", perc.eval.truckPedVoxels);
  jw.fieldInt("sign_pole_voxels", perc.eval.signPoleVoxels);
  jw.fieldDouble("total_pipeline_ms", perc.eval.totalPipelineMs);
  jw.endObject();

  jw.beginObject("gpu_stage_ms");
  for (const auto& kv : perc.gpuStageMs) {
    jw.fieldDouble(kv.first, kv.second);
  }
  jw.endObject();

  if (perc.v15.active) {
    jw.beginObject("v15");
    jw.fieldBool("active", true);
    jw.fieldInt("gear", ego.gear);
    jw.fieldFloat("lat_offset_m", ego.currentLateralOffset);
    jw.fieldFloat("preferred_lane_offset_m", perc.v15.preferredLaneOffsetM);
    jw.fieldFloat("calib_pitch_deg", perc.v15.calibPitchDeg);
    jw.fieldFloat("calib_roll_deg", perc.v15.calibRollDeg);
    jw.fieldBool("siren_detected", perc.v15.sirenDetected);
    jw.fieldFloat("siren_confidence", perc.v15.sirenConfidence);
    jw.fieldFloat("siren_bearing_rad", perc.v15.sirenBearingRad);
    jw.fieldFloat("siren_doppler_hz", perc.v15.sirenDopplerHz);
    jw.fieldFloat("rear_clearance_m", perc.v15.rearClearanceM);
    jw.fieldFloat("latent_novelty", perc.v15.latentNovelty);
    jw.fieldFloat("surprise_sigma_delta", perc.v15.surpriseSigmaDelta);
    jw.fieldFloat("static_skip_ratio", perc.v15.staticSkipRatio);
    jw.fieldFloat("token_sparsity_ratio", perc.v15.tokenSparsityRatio);
    jw.fieldFloat("kv_cache_reuse_ratio", perc.v15.kvCacheReuseRatio);
    jw.fieldFloat("effective_speedup_x", perc.v15.effectiveSpeedupX);
    jw.fieldInt("gaussian_count", static_cast<int>(perc.v15Gaussians.size()));
    jw.fieldInt("reality_view_bytes", static_cast<int>(perc.v15RealityRgba.size()));
    jw.endObject();
  }

  if (perc.spatialBackend.active) {
    jw.beginObject("spatial_backend");
    jw.fieldBool("active", true);
    jw.fieldStr("backend_id",
                perc.spatialBackend.backendId ? perc.spatialBackend.backendId : "");
    jw.fieldBool("uses_voxel_grid", perc.spatialBackend.usesVoxelGrid);
    jw.fieldBool("produces_gaussians", perc.spatialBackend.producesGaussians);
    jw.fieldBool("splats_to_voxels", perc.spatialBackend.splatsToVoxels);
    jw.fieldUInt("seed_count", perc.spatialBackend.seedCount);
    jw.fieldUInt("primitive_count", perc.spatialBackend.primitiveCount);
    jw.fieldUInt("dynamic_count", perc.spatialBackend.dynamicPrimitiveCount);
    jw.fieldUInt("static_count", perc.spatialBackend.staticPrimitiveCount);
    jw.fieldUInt("rejected_invalid_count",
                 perc.spatialBackend.rejectedInvalidCount);
    jw.fieldFloat("mean_opacity", perc.spatialBackend.meanOpacity);
    jw.fieldFloat("mean_confidence", perc.spatialBackend.meanConfidence);
    if (!perc.gpuStageMs.empty()) {
      jw.fieldFloat("stage_cpu_ms", perc.spatialBackend.stageCpuMs);
    }
    jw.endObject();
  }

  if (perc.gaussianFormer3D.active) {
    jw.beginObject("gaussianformer3d");
    jw.fieldBool("active", true);
    jw.fieldBool("used_deformable_attn", perc.gaussianFormer3D.usedDeformableAttn);
    jw.fieldUInt("init_seed_count", perc.gaussianFormer3D.initSeedCount);
    jw.fieldUInt("gaussian_count", perc.gaussianFormer3D.gaussianCount);
    jw.fieldUInt("cam_corroborated_count", perc.gaussianFormer3D.camCorroboratedCount);
    jw.fieldUInt("splatted_voxel_count", perc.gaussianFormer3D.splattedVoxelCount);
    jw.fieldFloat("mean_opacity", perc.gaussianFormer3D.meanOpacity);
    jw.fieldFloat("mean_semantic_conf", perc.gaussianFormer3D.meanSemanticConf);
    jw.fieldFloat("mean_scale_m", perc.gaussianFormer3D.meanScaleM);
    jw.fieldFloat("attn_residual_m", perc.gaussianFormer3D.attnResidualM);
    jw.endObject();
  }

  if (perc.worldModelSota.active) {
    jw.beginObject("world_model_sota");
    jw.fieldStr("mode", cfg.worldModelMode);
    jw.fieldBool("hierarchical", perc.worldModelSota.hierarchical);
    jw.fieldBool("weights_from_file", perc.worldModelSota.weightsLoadedFromFile);
    jw.fieldBool("fmea_fallback", perc.worldModelSota.fmeaFallbackTriggered);
    jw.fieldUInt("fmea_fault_mask", perc.worldModelSota.fmeaFaultMask);
    jw.fieldFloat("pred_surprise", perc.worldModelSota.predSurprise);
    jw.fieldFloat("surprise_sigma_delta", perc.worldModelSota.surpriseSigmaDelta);
    jw.fieldFloat("sigreg_loss", perc.worldModelSota.sigregLoss);
    jw.fieldFloat("latent_norm", perc.worldModelSota.latentNorm);
    jw.fieldFloat("best_rollout_energy", perc.worldModelSota.bestRolloutEnergy);
    jw.fieldInt("macro_subgoal", perc.worldModelSota.macroSubgoalCode);
    jw.fieldFloat("macro_subgoal_lat_m", perc.worldModelSota.macroSubgoalLatM);
    jw.fieldFloat("macro_subgoal_speed_ms", perc.worldModelSota.macroSubgoalSpeedMs);
    jw.fieldFloat("rec_lat_m", perc.worldModelSota.recommendedLatM);
    jw.fieldFloat("rec_speed_scale", perc.worldModelSota.recommendedSpeedScale);
    jw.fieldDouble("stage_cpu_ms", perc.worldModelSota.stageCpuMs);
    jw.endObject();
  }

  if (perc.pipelineModules.active || cmd.plannerBackend.active) {
    const bool incCpu = !perc.gpuStageMs.empty();
    jw.beginObject("pipeline_modules");
    writeStageModule(jw, "soil", perc.pipelineModules.soil, incCpu);
    writeStageModule(jw, "frontend", perc.pipelineModules.frontEnd, incCpu);
    writeStageModule(jw, "detector", perc.pipelineModules.detector, incCpu);
    writeStageModule(jw, "tracker", perc.pipelineModules.tracker, incCpu);
    writeStageModule(jw, "bev", perc.pipelineModules.bev, incCpu);
    writeStageModule(jw, "spatial", perc.pipelineModules.spatial, incCpu);
    writeStageModule(jw, "world_model", perc.pipelineModules.worldModel, incCpu);
    const pipeline::StageModuleTelemetry plTel{
      cmd.plannerBackend.active, cmd.plannerBackend.backendId, 0u,
      cmd.plannerBackend.trajectoryPoints, 0u,
      cmd.plannerBackend.fmeaFallback, cmd.plannerBackend.stageCpuMs};
    writeStageModule(jw, "planner", plTel, incCpu);
    jw.endObject();
  }

  jw.fieldBool("sat_contact", contact.occurred);
  if (contact.occurred) {
    jw.fieldStr("sat_contact_other", contact.otherId);
  }
  jw.finish();
}

std::string TraceLogger::formatFrameJson(int stepIdx, float simTimeSec,
                                         const SimConfig& cfg,
                                         const EgoState& ego,
                                         const PlannerCommand& cmd,
                                         const PerceptionFrameOutput& perc,
                                         const ContactEvent& contact) {
  std::string out;
  out.reserve(4096u);
  formatFrameJsonTo(out, stepIdx, simTimeSec, cfg, ego, cmd, perc, contact);
  return out;
}

} // namespace cybercab
