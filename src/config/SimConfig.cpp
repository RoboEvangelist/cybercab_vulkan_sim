#include "config/SimConfig.hpp"
#include "core/BackendRegistry.hpp"

#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace cybercab {

namespace {

enum StageSlot {
  kSlotSoil = 0, kSlotFrontEnd, kSlotDetector, kSlotTracker,
  kSlotBev, kSlotSpatial, kSlotWorldModel, kSlotPlanner, kNumStageSlots
};

CustomModeSet& stageModeSet(StageSlot slot) {
  static CustomModeSet sets[kNumStageSlots];
  return sets[slot];
}

template <typename T>
T readOr(const YAML::Node& node, const char* key, const T& fallback) {
    if (node && node[key]) {
        return node[key].as<T>();
    }
    return fallback;
}

Vec3 readVec3Or(const YAML::Node& node, const char* key, const Vec3& fallback) {
    if (node && node[key] && node[key].IsSequence() && node[key].size() == 3) {
        return {
            node[key][0].as<float>(),
            node[key][1].as<float>(),
            node[key][2].as<float>()
        };
    }
    return fallback;
}

} // namespace

bool SimConfig::isValidResMode(const std::string& mode) {
  return mode == "half" || mode == "full" ||
         mode == "cybercab_binned" || mode == "cybercab";
}

#define CYBERCAB_DEFINE_CUSTOM_MODE_API(Suffix, Slot) \
  void SimConfig::registerCustom##Suffix##Mode(const std::string& m) { \
    stageModeSet(Slot).registerMode(m); \
  } \
  void SimConfig::unregisterCustom##Suffix##Mode(const std::string& m) { \
    stageModeSet(Slot).unregisterMode(m); \
  } \
  bool SimConfig::isCustom##Suffix##Mode(const std::string& m) { \
    return stageModeSet(Slot).contains(m); \
  }

CYBERCAB_DEFINE_CUSTOM_MODE_API(Soil, kSlotSoil)
CYBERCAB_DEFINE_CUSTOM_MODE_API(FrontEnd, kSlotFrontEnd)
CYBERCAB_DEFINE_CUSTOM_MODE_API(Detector, kSlotDetector)
CYBERCAB_DEFINE_CUSTOM_MODE_API(Tracker, kSlotTracker)
CYBERCAB_DEFINE_CUSTOM_MODE_API(Bev, kSlotBev)
CYBERCAB_DEFINE_CUSTOM_MODE_API(SpatialRep, kSlotSpatial)
CYBERCAB_DEFINE_CUSTOM_MODE_API(WorldModel, kSlotWorldModel)
CYBERCAB_DEFINE_CUSTOM_MODE_API(Planner, kSlotPlanner)
#undef CYBERCAB_DEFINE_CUSTOM_MODE_API

bool SimConfig::isValidSoilMode(const std::string& mode) {
  return mode == "auto" || mode == "gpu_soil" || isCustomSoilMode(mode);
}
bool SimConfig::isValidFrontEndMode(const std::string& mode) {
  return mode == "auto" || mode == "none" || mode == "v15_photon_plucker" ||
         isCustomFrontEndMode(mode);
}
bool SimConfig::isValidDetectorMode(const std::string& mode) {
  return mode == "auto" || mode == "rtdetr" || isCustomDetectorMode(mode);
}
bool SimConfig::isValidTrackerMode(const std::string& mode) {
  return mode == "auto" || mode == "bytetrack" || isCustomTrackerMode(mode);
}
bool SimConfig::isValidBevMode(const std::string& mode) {
  return mode == "auto" || mode == "bevformer" || isCustomBevMode(mode);
}
bool SimConfig::isValidSpatialRepMode(const std::string& mode) {
  return mode == "auto" || mode == "gaussians" || mode == "legacy" ||
         mode == "gaussianformer3d" || isCustomSpatialRepMode(mode);
}
bool SimConfig::isValidWorldModelMode(const std::string& mode) {
  return mode == "auto" || cybercab::isValidWorldModelMode(mode) ||
         isCustomWorldModelMode(mode);
}
bool SimConfig::isValidPlannerMode(const std::string& mode) {
  return mode == "auto" || mode == "quintic_rss" || mode == "autoreg" ||
         isCustomPlannerMode(mode);
}

std::array<CamResPreset, 4> SimConfig::resolutionPresets() const {
  return {{
    {"half", camWidth, camHeight, "Legacy Half"},
    {"full", fullCamWidth, fullCamHeight, "Legacy Full"},
    {"cybercab_binned", cybercabBinnedCamWidth, cybercabBinnedCamHeight,
     "Cybercab 2x2"},
    {"cybercab", cybercabCamWidth, cybercabCamHeight, "Cybercab 5MP"}}};
}

CamResPreset SimConfig::resolveInitialRes() const {
  for (const auto& p : resolutionPresets()) {
    if (initialResMode == p.mode) return p;
  }
  return resolutionPresets()[0];
}

CamResPreset SimConfig::nextResolutionPreset(int curW, int curH) const {
  const auto presets = resolutionPresets();
  for (size_t i = 0; i < presets.size(); ++i) {
    if (presets[i].width == curW && presets[i].height == curH) {
      return presets[(i + 1u) % presets.size()];
    }
  }
  return presets[0];
}

SimConfig SimConfig::defaultConfig() {
    SimConfig cfg;
    cfg.cameras = {
        {"CAM_FRONT_MAIN", "FRONT MAIN", "Windshield Header Primary Forward Imager (50 deg HFOV)",
         50.0f, 58.0f, {1.48f, 0.00f, 1.42f}, {0.0f, -1.5f, 0.0f},
         {-0.062f, 0.014f, 0.0002f, -0.0001f}, {0.220f, 0.741f, 0.973f}, false},
        {"CAM_FRONT_NARROW", "FRONT NARROW", "Long-Range Telephoto Imager for Signals & Horizon (28 deg HFOV)",
         28.0f, 85.0f, {1.49f, -0.07f, 1.42f}, {0.0f, -0.8f, 0.0f},
         {-0.018f, 0.004f, 0.0001f, 0.0001f}, {0.984f, 0.749f, 0.141f}, false},
        {"CAM_FRONT_WIDE", "FRONT WIDE", "Wide Fisheye Crosswalk, Cut-In & Intersection Imager (120 deg HFOV)",
         120.0f, 36.0f, {1.49f, 0.07f, 1.42f}, {0.0f, -3.5f, 0.0f},
         {-0.245f, 0.072f, -0.0004f, 0.0002f}, {0.204f, 0.827f, 0.600f}, false},
        {"CAM_PILLAR_LEFT", "PILLAR L", "Left B-Pillar Forward-Oblique Cross-Traffic Imager (90 deg HFOV)",
         90.0f, 38.0f, {0.65f, 0.84f, 1.30f}, {0.0f, -3.0f, 55.0f},
         {-0.112f, 0.024f, 0.0002f, 0.0001f}, {0.655f, 0.545f, 0.980f}, false},
        {"CAM_PILLAR_RIGHT", "PILLAR R", "Right B-Pillar Forward-Oblique Curb & Pedestrian Imager (90 deg HFOV)",
         90.0f, 38.0f, {0.65f, -0.84f, 1.30f}, {0.0f, -3.0f, -55.0f},
         {-0.112f, 0.024f, -0.0002f, 0.0001f}, {0.655f, 0.545f, 0.980f}, false},
        {"CAM_REPEATER_LEFT", "REPEATER L", "Left Front Fender Rearward Blind-Spot & Lane-Change Imager (85 deg HFOV)",
         85.0f, 34.0f, {1.72f, 0.88f, 0.78f}, {0.0f, -2.5f, 138.0f},
         {-0.105f, 0.022f, 0.0001f, -0.0002f}, {0.957f, 0.447f, 0.714f}, false},
        {"CAM_REPEATER_RIGHT", "REPEATER R", "Right Front Fender Rearward Blind-Spot & Curb Imager (85 deg HFOV)",
         85.0f, 34.0f, {1.72f, -0.88f, 0.78f}, {0.0f, -2.5f, -138.0f},
         {-0.105f, 0.022f, -0.0001f, -0.0002f}, {0.957f, 0.447f, 0.714f}, false},
        {"CAM_REAR", "REAR", "Rear Decklid Surround & Following-Traffic Imager (100 deg HFOV)",
         100.0f, 38.0f, {-1.15f, 0.00f, 1.12f}, {0.0f, -5.0f, 180.0f},
         {-0.165f, 0.038f, 0.0000f, 0.0003f}, {0.984f, 0.443f, 0.522f}, false}
    };
    return cfg;
}

SimConfig SimConfig::loadFromYaml(const std::string& path) {
    YAML::Node root = YAML::LoadFile(path);
    SimConfig cfg = defaultConfig();

    if (const auto sim = root["simulation"]) {
        cfg.controlHz = readOr(sim, "control_hz", cfg.controlHz);
        cfg.camWidth = readOr(sim, "cam_width", cfg.camWidth);
        cfg.camHeight = readOr(sim, "cam_height", cfg.camHeight);
        cfg.fullCamWidth = readOr(sim, "full_cam_width", cfg.fullCamWidth);
        cfg.fullCamHeight = readOr(sim, "full_cam_height", cfg.fullCamHeight);
    cfg.cybercabBinnedCamWidth = readOr(
      sim, "cybercab_binned_cam_width", cfg.cybercabBinnedCamWidth);
    cfg.cybercabBinnedCamHeight = readOr(
      sim, "cybercab_binned_cam_height", cfg.cybercabBinnedCamHeight);
    cfg.cybercabCamWidth =
      readOr(sim, "cybercab_cam_width", cfg.cybercabCamWidth);
    cfg.cybercabCamHeight =
      readOr(sim, "cybercab_cam_height", cfg.cybercabCamHeight);
        cfg.initialResMode = readOr(sim, "initial_res_mode", cfg.initialResMode);
        cfg.initialViewMode = readOr(sim, "initial_view_mode", cfg.initialViewMode);
        cfg.initialCamOverlay = readOr(sim, "initial_cam_overlay", cfg.initialCamOverlay);
        cfg.driveMode = readOr(sim, "drive_mode", cfg.driveMode);
        cfg.aebEnabled = readOr(sim, "aeb_enabled", cfg.aebEnabled);
        cfg.useVulkanValidation = readOr(sim, "use_vulkan_validation", cfg.useVulkanValidation);
        cfg.pipelineVersion = readOr(sim, "pipeline_version", cfg.pipelineVersion);
    cfg.lightingMode = readOr(sim, "lighting_mode", cfg.lightingMode);
    cfg.spatialRepMode = readOr(sim, "spatial_rep_mode", cfg.spatialRepMode);
    cfg.worldModelMode = readOr(sim, "world_model_mode", cfg.worldModelMode);
    cfg.soilMode = readOr(sim, "soil_mode", cfg.soilMode);
    cfg.frontEndMode = readOr(sim, "frontend_mode", cfg.frontEndMode);
    cfg.detectorMode = readOr(sim, "detector_mode", cfg.detectorMode);
    cfg.trackerMode = readOr(sim, "tracker_mode", cfg.trackerMode);
    cfg.bevMode = readOr(sim, "bev_mode", cfg.bevMode);
    cfg.plannerMode = readOr(sim, "planner_mode", cfg.plannerMode);
    cfg.wmSota.weightsPath =
      readOr<std::string>(sim, "world_model_weights", cfg.wmSota.weightsPath);
    cfg.cameraKnockRpyDeg =
      readVec3Or(sim, "camera_knock_rpy_deg", cfg.cameraKnockRpyDeg);
        cfg.v15PolicyPath = readOr(sim, "v15_policy_config", cfg.v15PolicyPath);
    }

    if (const auto perc = root["perception"]) {
        if (const auto bb = perc["backbone"]) {
            cfg.featWidth = readOr(bb, "feat_width", cfg.featWidth);
            cfg.featHeight = readOr(bb, "feat_height", cfg.featHeight);
            cfg.featChannels = readOr(bb, "channels", cfg.featChannels);
        }
        if (const auto soil = perc["soil_detector"]) {
            cfg.soilPatchCols = readOr(soil, "patch_cols", cfg.soilPatchCols);
            cfg.soilPatchRows = readOr(soil, "patch_rows", cfg.soilPatchRows);
            cfg.soilEdgeThreshold = readOr(soil, "edge_threshold", cfg.soilEdgeThreshold);
            cfg.soilGlareThreshold = readOr(soil, "glare_threshold", cfg.soilGlareThreshold);
            cfg.soilMinTokenWeight = readOr(soil, "min_token_weight", cfg.soilMinTokenWeight);
            cfg.soilBaseEpistemicVar = readOr(soil, "base_epistemic_var", cfg.soilBaseEpistemicVar);
            cfg.soilVarGain = readOr(soil, "soil_var_gain", cfg.soilVarGain);
        }
        if (const auto det = perc["rtdetr"]) {
            cfg.rtdetrNumQueries = readOr(det, "num_queries", cfg.rtdetrNumQueries);
            cfg.rtdetrDecoderLayers = readOr(det, "num_decoder_layers", cfg.rtdetrDecoderLayers);
            cfg.rtdetrHighConfThresh = readOr(det, "high_conf_thresh", cfg.rtdetrHighConfThresh);
            cfg.rtdetrLowConfThresh = readOr(det, "low_conf_thresh", cfg.rtdetrLowConfThresh);
            cfg.rtdetrNmsIouThresh = readOr(det, "nms_iou_thresh", cfg.rtdetrNmsIouThresh);
            cfg.rtdetrMaxRangeM = readOr(det, "max_det_range_m", cfg.rtdetrMaxRangeM);
        }
        if (const auto bt = perc["bytetrack"]) {
            cfg.btMaxTracks = readOr(bt, "max_tracks", cfg.btMaxTracks);
            cfg.btMaxTimeLostSec = readOr(bt, "max_time_lost_sec", cfg.btMaxTimeLostSec);
            cfg.btHighMatchDistM = readOr(bt, "high_match_dist_m", cfg.btHighMatchDistM);
            cfg.btLowMatchDistM = readOr(bt, "low_match_dist_m", cfg.btLowMatchDistM);
            cfg.btProcessNoisePos = readOr(bt, "process_noise_pos", cfg.btProcessNoisePos);
            cfg.btProcessNoiseVel = readOr(bt, "process_noise_vel", cfg.btProcessNoiseVel);
            cfg.btBaseMeasNoiseM = readOr(bt, "base_meas_noise_m", cfg.btBaseMeasNoiseM);
        }
        if (const auto bev = perc["bevformer"]) {
            cfg.bevNx = readOr(bev, "grid_nx", cfg.bevNx);
            cfg.bevNy = readOr(bev, "grid_ny", cfg.bevNy);
            cfg.bevMinX = readOr(bev, "min_x", cfg.bevMinX);
            cfg.bevMaxX = readOr(bev, "max_x", cfg.bevMaxX);
            cfg.bevMinY = readOr(bev, "min_y", cfg.bevMinY);
            cfg.bevMaxY = readOr(bev, "max_y", cfg.bevMaxY);
            cfg.bevChannels = readOr(bev, "channels", cfg.bevChannels);
            cfg.bevTemporalBlend = readOr(bev, "temporal_blend", cfg.bevTemporalBlend);
            if (bev["z_anchors"] && bev["z_anchors"].IsSequence()) {
                cfg.bevZAnchors.clear();
                for (const auto& z : bev["z_anchors"]) {
                    cfg.bevZAnchors.push_back(z.as<float>());
                }
            }
        }
        if (const auto occ = perc["occupancy_flow"]) {
            cfg.occMinX = readOr(occ, "min_x", cfg.occMinX);
            cfg.occMaxX = readOr(occ, "max_x", cfg.occMaxX);
            cfg.occStepX = readOr(occ, "step_x", cfg.occStepX);
            cfg.occMinY = readOr(occ, "min_y", cfg.occMinY);
            cfg.occMaxY = readOr(occ, "max_y", cfg.occMaxY);
            cfg.occStepY = readOr(occ, "step_y", cfg.occStepY);
            cfg.occMinZ = readOr(occ, "min_z", cfg.occMinZ);
            cfg.occMaxZ = readOr(occ, "max_z", cfg.occMaxZ);
            cfg.occStepZ = readOr(occ, "step_z", cfg.occStepZ);
            cfg.occDecayRate = readOr(occ, "confidence_decay_rate", cfg.occDecayRate);
            cfg.occThreshold = readOr(occ, "occ_threshold", cfg.occThreshold);
            cfg.occEnableShadows = readOr(occ, "enable_shadows", cfg.occEnableShadows);
        }
        if (const auto wm = perc["world_model"]) {
            cfg.wmUncertaintyGrowthRate = readOr(wm, "uncertainty_growth_rate", cfg.wmUncertaintyGrowthRate);
            if (wm["horizons_sec"] && wm["horizons_sec"].IsSequence()) {
                cfg.wmHorizonsSec.clear();
                for (const auto& h : wm["horizons_sec"]) {
                    cfg.wmHorizonsSec.push_back(h.as<float>());
                }
            }
        }
        if (const auto ps = perc["photon_sensor"]) {
            cfg.photonNoiseEnabled = readOr(ps, "enable_noise", cfg.photonNoiseEnabled);
            cfg.photonShotNoiseA = readOr(ps, "shot_noise_a_dn", cfg.photonShotNoiseA);
            cfg.photonReadNoiseB = readOr(ps, "read_noise_b_dn2", cfg.photonReadNoiseB);
            cfg.photonNoiseSeed = readOr(ps, "seed", cfg.photonNoiseSeed);
      cfg.photonRccbMosaic =
        readOr(ps, "enable_rccb_mosaic", cfg.photonRccbMosaic);
        }
        if (const auto gf = perc["gaussianformer3d"]) {
            cfg.gf3d.maxGaussians = readOr(gf, "max_gaussians", cfg.gf3d.maxGaussians);
            cfg.gf3d.numRefinementLayers = readOr(gf, "num_refinement_layers", cfg.gf3d.numRefinementLayers);
            cfg.gf3d.numDeformableSamplePts = readOr(gf, "num_deformable_sample_pts", cfg.gf3d.numDeformableSamplePts);
            cfg.gf3d.mergeRadiusM = readOr(gf, "merge_radius_m", cfg.gf3d.mergeRadiusM);
            cfg.gf3d.minInitConf = readOr(gf, "min_init_conf", cfg.gf3d.minInitConf);
            cfg.gf3d.voxelScaleX = readOr(gf, "voxel_scale_x", cfg.gf3d.voxelScaleX);
            cfg.gf3d.voxelScaleY = readOr(gf, "voxel_scale_y", cfg.gf3d.voxelScaleY);
            cfg.gf3d.voxelScaleZ = readOr(gf, "voxel_scale_z", cfg.gf3d.voxelScaleZ);
            cfg.gf3d.splatRadiusSigmaMul = readOr(gf, "splat_radius_sigma_mul", cfg.gf3d.splatRadiusSigmaMul);
            cfg.gf3d.splatSigmaCutoffSq = readOr(gf, "splat_sigma_cutoff_sq", cfg.gf3d.splatSigmaCutoffSq);
            cfg.gf3d.minVoxelOccProb = readOr(gf, "min_voxel_occ_prob", cfg.gf3d.minVoxelOccProb);
            cfg.gf3d.splatVoxelStepX = readOr(gf, "splat_voxel_step_x", cfg.gf3d.splatVoxelStepX);
            cfg.gf3d.splatVoxelStepY = readOr(gf, "splat_voxel_step_y", cfg.gf3d.splatVoxelStepY);
            cfg.gf3d.splatVoxelStepZ = readOr(gf, "splat_voxel_step_z", cfg.gf3d.splatVoxelStepZ);
            cfg.gf3d.camAttnWeight = readOr(gf, "cam_attn_weight", cfg.gf3d.camAttnWeight);
            cfg.gf3d.lidarAttnWeight = readOr(gf, "lidar_attn_weight", cfg.gf3d.lidarAttnWeight);
            cfg.gf3d.temporalSmoothAlpha = readOr(gf, "temporal_smooth_alpha", cfg.gf3d.temporalSmoothAlpha);
            cfg.gf3d.enableDeformableAttn = readOr(gf, "enable_deformable_attn", cfg.gf3d.enableDeformableAttn);
        }
        loadWorldModelSotaYaml(perc["lewm_hjepa"], cfg.wmSota);
    }

    if (const auto pl = root["planning"]) {
        cfg.targetCruiseSpeedMs = readOr(pl, "target_cruise_speed_ms", cfg.targetCruiseSpeedMs);
        cfg.numPlannerCandidates = readOr(pl, "num_candidates", cfg.numPlannerCandidates);
        cfg.trajSteps = readOr(pl, "traj_steps", cfg.trajSteps);
        if (const auto rss = pl["rss"]) {
            cfg.rssTReactSec = readOr(rss, "t_react_sec", cfg.rssTReactSec);
            cfg.rssABrakeMs2 = readOr(rss, "a_brake_rss_ms2", cfg.rssABrakeMs2);
            cfg.rssABrakeAebMs2 = readOr(rss, "a_brake_aeb_ms2", cfg.rssABrakeAebMs2);
            cfg.rssDBufferM = readOr(rss, "d_buffer_m", cfg.rssDBufferM);
            cfg.rssUncertaintyBufferGain = readOr(rss, "uncertainty_buffer_gain", cfg.rssUncertaintyBufferGain);
        }
    }

    if (const auto veh = root["vehicle"]) {
        cfg.wheelbaseM = readOr(veh, "wheelbase_m", cfg.wheelbaseM);
        cfg.maxSteerRad = readOr(veh, "max_steer_rad", cfg.maxSteerRad);
        cfg.egoHx = readOr(veh, "half_width_m", cfg.egoHx);
        cfg.egoHy = readOr(veh, "half_height_m", cfg.egoHy);
        cfg.egoHz = readOr(veh, "half_length_m", cfg.egoHz);
        cfg.egoCenterOffsetFwd = readOr(veh, "center_offset_fwd_m", cfg.egoCenterOffsetFwd);
        cfg.suspensionKSpring = readOr(veh, "suspension_k_spring", cfg.suspensionKSpring);
        cfg.suspensionCDamper = readOr(veh, "suspension_c_damper", cfg.suspensionCDamper);
    }

    if (root["cameras"] && root["cameras"].IsSequence()) {
        cfg.cameras.clear();
        for (const auto& c : root["cameras"]) {
            CameraSpec spec;
            spec.id = readOr<std::string>(c, "id", "CAM");
            spec.shortName = readOr<std::string>(c, "short_name", spec.id);
            spec.desc = readOr<std::string>(c, "desc", "");
            spec.hfovDeg = readOr(c, "hfov_deg", 50.0f);
            spec.maxRangeM = readOr(c, "max_range_m", 50.0f);
            spec.posIso = readVec3Or(c, "pos_iso", {0.0f, 0.0f, 1.2f});
            spec.rpyDeg = readVec3Or(c, "rpy_deg", {0.0f, 0.0f, 0.0f});
            if (c["distortion"] && c["distortion"].IsSequence() && c["distortion"].size() == 4) {
                for (int k = 0; k < 4; ++k) spec.distortion[k] = c["distortion"][k].as<float>();
            }
            spec.uiColor = readVec3Or(c, "color", {0.22f, 0.74f, 0.97f});
            spec.soiled = readOr(c, "soiled", false);
            cfg.cameras.push_back(spec);
        }
        if (cfg.cameras.size() != 8) {
            throw std::runtime_error("Expected exactly 8 cameras in config YAML");
        }
    }

  const bool finiteParams =
    std::isfinite(cfg.controlHz) && std::isfinite(cfg.occMinX) &&
    std::isfinite(cfg.occMaxX) && std::isfinite(cfg.occStepX) &&
    std::isfinite(cfg.occMinY) && std::isfinite(cfg.occMaxY) &&
    std::isfinite(cfg.occStepY) && std::isfinite(cfg.occMinZ) &&
    std::isfinite(cfg.occMaxZ) && std::isfinite(cfg.occStepZ) &&
    std::isfinite(cfg.rtdetrLowConfThresh) &&
    std::isfinite(cfg.rtdetrHighConfThresh) &&
    std::isfinite(cfg.soilMinTokenWeight) &&
    std::isfinite(cfg.photonShotNoiseA) &&
    std::isfinite(cfg.photonReadNoiseB) &&
    std::isfinite(cfg.targetCruiseSpeedMs) &&
    std::isfinite(cfg.wheelbaseM) && std::isfinite(cfg.maxSteerRad);
  if (!finiteParams || cfg.controlHz <= 0.0f || cfg.camWidth <= 0 ||
      cfg.camHeight <= 0 || cfg.fullCamWidth < cfg.camWidth ||
      cfg.fullCamHeight < cfg.camHeight || cfg.cybercabBinnedCamWidth <= 0 ||
      cfg.cybercabBinnedCamHeight <= 0 ||
      cfg.cybercabCamWidth < cfg.cybercabBinnedCamWidth ||
      cfg.cybercabCamHeight < cfg.cybercabBinnedCamHeight ||
      cfg.featWidth <= 0 || cfg.featHeight <= 0 || cfg.bevNx <= 0 ||
      cfg.bevNy <= 0 || cfg.bevNx > 512 || cfg.bevNy > 512 ||
      cfg.occStepX <= 0.0f || cfg.occStepY <= 0.0f ||
      cfg.occStepZ <= 0.0f || cfg.occNx() <= 0 || cfg.occNy() <= 0 ||
      cfg.occNz() <= 0 || cfg.occNx() > 512 || cfg.occNy() > 512 ||
      cfg.occNz() > 64 || cfg.rtdetrLowConfThresh <= 0.0f ||
      cfg.rtdetrLowConfThresh >= cfg.rtdetrHighConfThresh ||
      cfg.soilMinTokenWeight <= 0.0f || cfg.soilMinTokenWeight >= 1.0f ||
      cfg.targetCruiseSpeedMs <= 0.0f || cfg.wheelbaseM <= 0.0f ||
      cfg.maxSteerRad <= 0.0f || cfg.maxSteerRad > 1.3f) {
    throw std::runtime_error("Invalid numeric parameter bounds in SimConfig YAML");
  }
  if (!SimConfig::isValidResMode(cfg.initialResMode)) {
    throw std::runtime_error(
      "simulation.initial_res_mode invalid: \"" + cfg.initialResMode + "\"");
  }
  if (cfg.pipelineVersion != "v14" && cfg.pipelineVersion != "v15") {
    throw std::runtime_error(
      "simulation.pipeline_version must be \"v14\" or \"v15\", got \"" +
      cfg.pipelineVersion + "\"");
  }
  if (cfg.lightingMode != "day" && cfg.lightingMode != "night_glare") {
    throw std::runtime_error(
      "simulation.lighting_mode must be \"day\" or \"night_glare\", got \"" +
      cfg.lightingMode + "\"");
  }
  if (!SimConfig::isValidSpatialRepMode(cfg.spatialRepMode)) {
    throw std::runtime_error(
      "simulation.spatial_rep_mode must be \"auto\", \"gaussians\", "
      "\"legacy\", or \"gaussianformer3d\", got \"" +
      cfg.spatialRepMode + "\"");
  }
  if (!SimConfig::isValidWorldModelMode(cfg.worldModelMode)) {
    throw std::runtime_error(
      "simulation.world_model_mode must be \"auto\", \"legacy\", \"lewm\", or \"hjepa\", got \"" +
      cfg.worldModelMode + "\"");
  }
  auto checkStageMode = [](const char* k, bool ok, const std::string& v) {
    if (!ok) {
      throw std::runtime_error(std::string("simulation.") + k + " invalid: \"" + v + "\"");
    }
  };
  checkStageMode("soil_mode", SimConfig::isValidSoilMode(cfg.soilMode), cfg.soilMode);
  checkStageMode("frontend_mode", SimConfig::isValidFrontEndMode(cfg.frontEndMode), cfg.frontEndMode);
  checkStageMode("detector_mode", SimConfig::isValidDetectorMode(cfg.detectorMode), cfg.detectorMode);
  checkStageMode("tracker_mode", SimConfig::isValidTrackerMode(cfg.trackerMode), cfg.trackerMode);
  checkStageMode("bev_mode", SimConfig::isValidBevMode(cfg.bevMode), cfg.bevMode);
  checkStageMode("planner_mode", SimConfig::isValidPlannerMode(cfg.plannerMode), cfg.plannerMode);
  if (!validateWorldModelSotaParams(cfg.wmSota)) {
    throw std::runtime_error("Invalid numeric bounds in perception.lewm_hjepa");
  }
  if (!(cfg.photonShotNoiseA >= 0.0f) || !(cfg.photonReadNoiseB >= 0.0f)) {
    throw std::runtime_error("perception.photon_sensor noise parameters must be >= 0");
  }

  if (!cfg.v15PolicyPath.empty()) {
    std::filesystem::path polP(cfg.v15PolicyPath);
    if (!std::filesystem::exists(polP)) {
      const auto relToCfg =
        std::filesystem::path(path).parent_path() / polP.filename();
      polP = std::filesystem::exists(relToCfg)
        ? relToCfg
        : (std::filesystem::path(CYBERCAB_SOURCE_DIR) / cfg.v15PolicyPath);
    }
    if (!std::filesystem::exists(polP)) {
      throw std::runtime_error(
        "v15_policy_path file not found: \"" + cfg.v15PolicyPath + "\"");
    }
    cfg.v15Policy = V15PolicyConfig::loadFromYaml(polP.string());
  }

  return cfg;
}

} // namespace cybercab
