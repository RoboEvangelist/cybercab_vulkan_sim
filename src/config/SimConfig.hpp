#pragma once

#include "config/V15PolicyConfig.hpp"
#include "config/WorldModelSotaConfig.hpp"
#include "core/Math.hpp"
#include <array>
#include <string>
#include <vector>

namespace cybercab {

inline constexpr int kLegacyHalfCamW = 320;
inline constexpr int kLegacyHalfCamH = 240;
inline constexpr int kLegacyFullCamW = 640;
inline constexpr int kLegacyFullCamH = 480;
inline constexpr int kCybercabBinnedCamW = 1448;
inline constexpr int kCybercabBinnedCamH = 938;
inline constexpr int kCybercabNativeCamW = 2896;
inline constexpr int kCybercabNativeCamH = 1876;

struct CamResPreset {
  const char* mode;
  int width;
  int height;
  const char* label;
};

struct CameraIntrinsics {
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float hfovRad = 0.0f;
    float vfovRad = 0.0f;
    float vfovDeg = 0.0f;
  int width = kLegacyHalfCamW;
  int height = kLegacyHalfCamH;
};

struct CameraSpec {
    std::string id;
    std::string shortName;
    std::string desc;
    float hfovDeg = 50.0f;
    float maxRangeM = 58.0f;
    Vec3 posIso{};          // ISO 8855 Ego frame: X fwd, Y left, Z up
    Vec3 rpyDeg{};          // roll (deg), pitch (deg, negative=down), yaw (deg, positive=left)
    std::array<float, 4> distortion{0.0f, 0.0f, 0.0f, 0.0f}; // k1, k2, p1, p2
    Vec3 uiColor{0.22f, 0.74f, 0.97f};
    bool soiled = false;    // Ground-truth simulation injection flag

    static CameraIntrinsics computeIntrinsics(float hfovDeg, int width, int height) {
      CameraIntrinsics out;
      out.width = width;
      out.height = height;
      const float aspect = static_cast<float>(width) / static_cast<float>(height);
      out.hfovRad = degToRad(hfovDeg);
      const float halfTanH = std::tan(out.hfovRad * 0.5f);
      out.vfovRad = 2.0f * std::atan(halfTanH / aspect);
      out.vfovDeg = radToDeg(out.vfovRad);
      out.fx = static_cast<float>(width) / (2.0f * halfTanH);
      out.fy = static_cast<float>(height) / (2.0f * std::tan(out.vfovRad * 0.5f));
      out.cx = static_cast<float>(width) * 0.5f;
      out.cy = static_cast<float>(height) * 0.5f;
      return out;
    }

    static Mat4 computeExtrinsicEgoFromCamISO(const Vec3& posIso, const Vec3& rpyDeg) {
      Mat4 B0{};
      B0.at(1, 0) = -1.0f;
      B0.at(2, 1) = -1.0f;
      B0.at(0, 2) = 1.0f;
      B0.at(3, 3) = 1.0f;
      const float r = degToRad(rpyDeg.x);
      const float p = degToRad(rpyDeg.y);
      const float y = degToRad(rpyDeg.z);
      const Mat4 R = Mat4::rotZ(y) * Mat4::rotY(-p) * Mat4::rotX(r) * B0;
      return Mat4::translation(posIso) * R;
    }

    static Mat4 computeExtrinsicVehicleLocalFromCam(const Vec3& posIso,
                                                   const Vec3& rpyDeg) {
      const Mat4 T_ego_cam = computeExtrinsicEgoFromCamISO(posIso, rpyDeg);
      Mat4 M{};
      M.at(0, 1) = 1.0f;
      M.at(1, 2) = 1.0f;
      M.at(2, 0) = 1.0f;
      M.at(3, 3) = 1.0f;
      return M * T_ego_cam;
    }

    CameraIntrinsics intrinsics(int width, int height) const {
      return computeIntrinsics(hfovDeg, width, height);
    }

    // Pinhole render overscan so Brown-Conrady barrel distortion fills the image (single source of truth).
    float renderOverscan() const {
      return (distortion[0] < -0.14f) ? 1.24f : 1.04f;
    }

    // Extrinsic T_{ego <- cam} in ISO 8855 Ego frame (X fwd, Y left, Z up)
    // to CV Camera frame (X right, Y down, Z fwd).
    Mat4 extrinsicEgoFromCamISO() const {
      return computeExtrinsicEgoFromCamISO(posIso, rpyDeg);
    }

    Mat4 extrinsicCamFromEgoISO() const {
        return extrinsicEgoFromCamISO().inverseRigid();
    }

    // Extrinsic T_{vehLocal <- cam} where Vehicle Local is (+X left, +Y up, +Z fwd).
    Mat4 extrinsicVehicleLocalFromCam() const {
      return computeExtrinsicVehicleLocalFromCam(posIso, rpyDeg);
    }
};

struct SimConfig {
    // Simulation
    float controlHz = 36.0f;
  int camWidth = kLegacyHalfCamW;
  int camHeight = kLegacyHalfCamH;
  int fullCamWidth = kLegacyFullCamW;
  int fullCamHeight = kLegacyFullCamH;
  int cybercabBinnedCamWidth = kCybercabBinnedCamW;
  int cybercabBinnedCamHeight = kCybercabBinnedCamH;
  int cybercabCamWidth = kCybercabNativeCamW;
  int cybercabCamHeight = kCybercabNativeCamH;
  std::string initialResMode = "half";
    std::string initialViewMode = "chase";
    std::string initialCamOverlay = "neural";
    std::string driveMode = "auto";
    bool aebEnabled = true;
    bool useVulkanValidation = false;
    // Perception architecture selector: "v14" (RT-DETR/BEVFormer/voxel) | "v15" (photon-count/Plücker/Gaussian)
    std::string pipelineVersion = "v14";
    bool isV15() const { return pipelineVersion == "v15"; }
  std::string lightingMode = "day";
  bool isNightGlare() const { return lightingMode == "night_glare"; }
  // 3D spatial representation selector: "auto" (v14=voxels, v15=gaussians) | "gaussians" | "legacy" | "gaussianformer3d"
  std::string spatialRepMode = "auto";
  bool isPureGaussian() const {
    return spatialRepMode == "gaussians" ||
           (spatialRepMode == "auto" && isV15()) ||
           isCustomSpatialRepMode(spatialRepMode);
  }
  bool isGaussianFormer3D() const { return spatialRepMode == "gaussianformer3d"; }
  bool usesGaussianFormerStage() const {
    return isGaussianFormer3D() || (isPureGaussian() && !isV15());
  }
  bool usesVoxelGrid() const { return !isPureGaussian(); }
  static bool isValidSpatialRepMode(const std::string& mode);
  static void registerCustomSpatialRepMode(const std::string& mode);
  static void unregisterCustomSpatialRepMode(const std::string& mode);
  static bool isCustomSpatialRepMode(const std::string& mode);
  // Stage-2/3 World Model selector: "legacy" | "lewm" | "hjepa" | custom
  std::string worldModelMode = "legacy";
  std::string soilMode = "auto";
  std::string frontEndMode = "auto";
  std::string detectorMode = "auto";
  std::string trackerMode = "auto";
  std::string bevMode = "auto";
  std::string plannerMode = "auto";
  bool isLeWorldModel() const { return worldModelMode == "lewm"; }
  bool isHJepa() const { return worldModelMode == "hjepa"; }
  bool usesSotaWorldModel() const {
    return isLeWorldModel() || isHJepa() || isCustomWorldModelMode(worldModelMode);
  }
  static bool isValidSoilMode(const std::string& mode);
  static bool isValidFrontEndMode(const std::string& mode);
  static bool isValidDetectorMode(const std::string& mode);
  static bool isValidTrackerMode(const std::string& mode);
  static bool isValidBevMode(const std::string& mode);
  static bool isValidWorldModelMode(const std::string& mode);
  static bool isValidPlannerMode(const std::string& mode);
  static void registerCustomSoilMode(const std::string& m);
  static void unregisterCustomSoilMode(const std::string& m);
  static bool isCustomSoilMode(const std::string& m);
  static void registerCustomFrontEndMode(const std::string& m);
  static void unregisterCustomFrontEndMode(const std::string& m);
  static bool isCustomFrontEndMode(const std::string& m);
  static void registerCustomDetectorMode(const std::string& m);
  static void unregisterCustomDetectorMode(const std::string& m);
  static bool isCustomDetectorMode(const std::string& m);
  static void registerCustomTrackerMode(const std::string& m);
  static void unregisterCustomTrackerMode(const std::string& m);
  static bool isCustomTrackerMode(const std::string& m);
  static void registerCustomBevMode(const std::string& m);
  static void unregisterCustomBevMode(const std::string& m);
  static bool isCustomBevMode(const std::string& m);
  static void registerCustomWorldModelMode(const std::string& m);
  static void unregisterCustomWorldModelMode(const std::string& m);
  static bool isCustomWorldModelMode(const std::string& m);
  static void registerCustomPlannerMode(const std::string& m);
  static void unregisterCustomPlannerMode(const std::string& m);
  static bool isCustomPlannerMode(const std::string& m);
  Vec3 cameraKnockRpyDeg{0.0f, 0.0f, 0.0f};
    std::string v15PolicyPath = "config/v15_policy.yaml";
    V15PolicyConfig v15Policy{};

    // Backbone
    int featWidth = 40;
    int featHeight = 30;
    int featChannels = 16;

    // Soil Detector
    int soilPatchCols = 10;
    int soilPatchRows = 8;
    float soilEdgeThreshold = 0.045f;
    float soilGlareThreshold = 0.82f;
    float soilMinTokenWeight = 0.18f;
    float soilBaseEpistemicVar = 0.04f;
    float soilVarGain = 0.85f;

    // RT-DETR
    int rtdetrNumQueries = 16;
    int rtdetrDecoderLayers = 2;
    float rtdetrHighConfThresh = 0.46f;
    float rtdetrLowConfThresh = 0.22f;
    float rtdetrNmsIouThresh = 0.45f;
    float rtdetrMaxRangeM = 65.0f;

    // ByteTrack
    int btMaxTracks = 64;
    float btMaxTimeLostSec = 1.5f;
    float btHighMatchDistM = 4.0f;
    float btLowMatchDistM = 5.2f;
    float btProcessNoisePos = 0.18f;
    float btProcessNoiseVel = 0.85f;
    float btBaseMeasNoiseM = 0.45f;

    // BEVFormer
    int bevNx = 60;
    int bevNy = 40;
    float bevMinX = -22.0f;
    float bevMaxX = 38.0f;
    float bevMinY = -20.0f;
    float bevMaxY = 20.0f;
    std::vector<float> bevZAnchors{0.45f, 1.05f, 1.75f, 2.65f};
    int bevChannels = 16;
    float bevTemporalBlend = 0.45f;

    // Occupancy & Flow
    float occMinX = -22.0f;
    float occMaxX = 38.0f;
    float occStepX = 1.0f;
    float occMinY = -20.0f;
    float occMaxY = 20.0f;
    float occStepY = 1.0f;
    float occMinZ = 0.25f;
    float occMaxZ = 4.25f;
    float occStepZ = 0.5f;
    float occDecayRate = 1.15f;
    float occThreshold = 0.38f;
    bool occEnableShadows = true;

    int occNx() const { return static_cast<int>(std::round((occMaxX - occMinX) / occStepX)); }
    int occNy() const { return static_cast<int>(std::round((occMaxY - occMinY) / occStepY)); }
    int occNz() const { return static_cast<int>(std::round((occMaxZ - occMinZ) / occStepZ)); }
    int occTotalVoxels() const { return occNx() * occNy() * occNz(); }

    // World Model
    std::vector<float> wmHorizonsSec{0.5f, 1.0f, 1.5f, 2.0f};
    float wmUncertaintyGrowthRate = 0.90f;
    WorldModelSotaParams wmSota{};

    // v15 Module 1 photon sensor (Poisson-Gaussian noise: var_DN = a * mean_DN + b), used only when isV15()
    bool photonNoiseEnabled = true;
    float photonShotNoiseA = 0.4096f; // DN per DN (= 1 / gain[e-/DN]); 40000 e- full well over 14-bit ADC
    float photonReadNoiseB = 1.51f;   // DN^2 (= (read_noise_e / gain)^2); 3 e- read noise
    uint32_t photonNoiseSeed = 1234u;
  bool photonRccbMosaic = false;

  // Stage 1 GaussianFormer3D voxel/volume & deformable attention parameters
  struct GaussianFormer3DParams {
    uint32_t maxGaussians = 512u;
    uint32_t numRefinementLayers = 2u;
    uint32_t numDeformableSamplePts = 7u;
    float mergeRadiusM = 0.75f;
    float minInitConf = 0.25f;
    float voxelScaleX = 0.72f;
    float voxelScaleY = 0.80f;
    float voxelScaleZ = 0.72f;
    float splatRadiusSigmaMul = 1.25f;
    float splatSigmaCutoffSq = 2.50f;
    float minVoxelOccProb = 0.38f;
    float splatVoxelStepX = 0.0f;
    float splatVoxelStepY = 0.0f;
    float splatVoxelStepZ = 0.0f;
    float camAttnWeight = 0.55f;
    float lidarAttnWeight = 0.45f;
    float temporalSmoothAlpha = 0.30f;
    bool enableDeformableAttn = true;
  } gf3d{};

    // Planning & RSS
    float targetCruiseSpeedMs = 10.5f;
    int numPlannerCandidates = 9;
    int trajSteps = 24;
    float rssTReactSec = 0.25f;
    float rssABrakeMs2 = 6.5f;
    float rssABrakeAebMs2 = 8.5f;
    float rssDBufferM = 2.6f;
    float rssUncertaintyBufferGain = 1.8f;

    // Vehicle
    float wheelbaseM = 2.75f;
    float maxSteerRad = 0.54f;
    float egoHx = 0.96f;
    float egoHy = 0.70f;
    float egoHz = 2.19f;
    float egoCenterOffsetFwd = 1.25f;
    float suspensionKSpring = 68.0f;
    float suspensionCDamper = 11.5f;

    std::vector<CameraSpec> cameras;

  std::array<CamResPreset, 4> resolutionPresets() const;
  CamResPreset resolveInitialRes() const;
  CamResPreset nextResolutionPreset(int curW, int curH) const;
  static bool isValidResMode(const std::string& mode);

    static SimConfig loadFromYaml(const std::string& path);
    static SimConfig defaultConfig();
};

} // namespace cybercab
