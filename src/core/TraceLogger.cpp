#include "core/TraceLogger.hpp"
#include "planning/SafetyCommon.hpp"
#include <cmath>
#include <json/json.h>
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

  void rawJsonField(std::string_view key, const Json::Value& v) {
    commaIfNeeded();
    appendKey(key);
    Json::StreamWriterBuilder wb;
    wb["indentation"] = "";
    out_.append(Json::writeString(wb, v));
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
  if (perc.v15.active) {
    Json::Value jV15;
    jV15["active"] = true;
    jV15["gear"] = ego.gear;
    jV15["lat_offset_m"] = finiteOrZero(ego.currentLateralOffset);
    jV15["preferred_lane_offset_m"] =
      finiteOrZero(perc.v15.preferredLaneOffsetM);
    jV15["calib_pitch_deg"] = finiteOrZero(perc.v15.calibPitchDeg);
    jV15["calib_roll_deg"] = finiteOrZero(perc.v15.calibRollDeg);
    jV15["siren_detected"] = perc.v15.sirenDetected;
    jV15["siren_confidence"] = finiteOrZero(perc.v15.sirenConfidence);
    jV15["siren_bearing_rad"] = finiteOrZero(perc.v15.sirenBearingRad);
    jV15["siren_doppler_hz"] = finiteOrZero(perc.v15.sirenDopplerHz);
    jV15["rear_clearance_m"] = finiteOrZero(perc.v15.rearClearanceM);
    jV15["latent_novelty"] = finiteOrZero(perc.v15.latentNovelty);
    jV15["surprise_sigma_delta"] = finiteOrZero(perc.v15.surpriseSigmaDelta);
    jV15["static_skip_ratio"] = finiteOrZero(perc.v15.staticSkipRatio);
    jV15["token_sparsity_ratio"] = finiteOrZero(perc.v15.tokenSparsityRatio);
    jV15["kv_cache_reuse_ratio"] = finiteOrZero(perc.v15.kvCacheReuseRatio);
    jV15["effective_speedup_x"] = finiteOrZero(perc.v15.effectiveSpeedupX);
    jV15["gaussian_count"] = static_cast<int>(perc.v15Gaussians.size());
    jV15["reality_view_bytes"] = static_cast<int>(perc.v15RealityRgba.size());
    jw.rawJsonField("v15", jV15);
  }

  if (perc.gaussianFormer3D.active) {
    Json::Value jGf;
    jGf["active"] = true;
    jGf["used_deformable_attn"] = perc.gaussianFormer3D.usedDeformableAttn;
    jGf["init_seed_count"] = perc.gaussianFormer3D.initSeedCount;
    jGf["gaussian_count"] = perc.gaussianFormer3D.gaussianCount;
    jGf["cam_corroborated_count"] = perc.gaussianFormer3D.camCorroboratedCount;
    jGf["splatted_voxel_count"] = perc.gaussianFormer3D.splattedVoxelCount;
    jGf["mean_opacity"] = finiteOrZero(perc.gaussianFormer3D.meanOpacity);
    jGf["mean_semantic_conf"] =
      finiteOrZero(perc.gaussianFormer3D.meanSemanticConf);
    jGf["mean_scale_m"] = finiteOrZero(perc.gaussianFormer3D.meanScaleM);
    jGf["attn_residual_m"] = finiteOrZero(perc.gaussianFormer3D.attnResidualM);
    jw.rawJsonField("gaussianformer3d", jGf);
  }

  if (perc.worldModelSota.active) {
    Json::Value jWm;
    jWm["mode"] = cfg.worldModelMode;
    jWm["hierarchical"] = perc.worldModelSota.hierarchical;
    jWm["weights_from_file"] = perc.worldModelSota.weightsLoadedFromFile;
    jWm["fmea_fallback"] = perc.worldModelSota.fmeaFallbackTriggered;
    jWm["fmea_fault_mask"] = static_cast<Json::UInt>(perc.worldModelSota.fmeaFaultMask);
    jWm["pred_surprise"] = finiteOrZero(perc.worldModelSota.predSurprise);
    jWm["surprise_sigma_delta"] =
      finiteOrZero(perc.worldModelSota.surpriseSigmaDelta);
    jWm["sigreg_loss"] = finiteOrZero(perc.worldModelSota.sigregLoss);
    jWm["latent_norm"] = finiteOrZero(perc.worldModelSota.latentNorm);
    jWm["best_rollout_energy"] =
      finiteOrZero(perc.worldModelSota.bestRolloutEnergy);
    jWm["macro_subgoal"] = perc.worldModelSota.macroSubgoalCode;
    jWm["macro_subgoal_lat_m"] =
      finiteOrZero(perc.worldModelSota.macroSubgoalLatM);
    jWm["macro_subgoal_speed_ms"] =
      finiteOrZero(perc.worldModelSota.macroSubgoalSpeedMs);
    jWm["rec_lat_m"] = finiteOrZero(perc.worldModelSota.recommendedLatM);
    jWm["rec_speed_scale"] =
      finiteOrZero(perc.worldModelSota.recommendedSpeedScale);
    jWm["stage_cpu_ms"] = finiteOrZeroD(perc.worldModelSota.stageCpuMs);
    jw.rawJsonField("world_model_sota", jWm);
  }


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
