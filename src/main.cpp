#include "app/VulkanViewer.hpp"
#include "config/SimConfig.hpp"
#include "core/GpuProfiler.hpp"
#include "core/TraceLogger.hpp"
#include "core/VulkanContext.hpp"
#include "core/VulkanPipeline.hpp"
#include "perception/PerceptionPipeline.hpp"
#include "app/VisualWorldInterpolator.hpp"
#include "planning/SimulationSync.hpp"
#include "planning/TrajectoryPlanner.hpp"
#include "sensors/CameraRigRenderer.hpp"
#include "world/WorldEngine.hpp"

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct CliArgs {
  std::string configPath = "config/cybercab_sim.yaml";
  bool explicitConfig = false;
  bool headless = false;
  int steps = 120;
  std::string scenario = "nominal";
  std::string tracePath;
  std::string dumpDir;
  std::string carDumpPath;
  std::string resMode;
  std::string pipelineVer;
  std::string lightingMode;
  std::string spatialRepMode;
  std::string worldModelMode;
  std::string worldModelWeights;
  std::string soilMode;
  std::string frontEndMode;
  std::string detectorMode;
  std::string trackerMode;
  std::string bevMode;
  std::string plannerMode;
};

bool isValidScenario(const std::string& scenario) {
  static constexpr const char* kValid[] = {
    "", "nominal", "default", "none", "jaywalk", "occluded",
    "hardbrake", "soil_front", "soil_mrm", "siren", "red_light"};
  for (const char* valid : kValid) {
    if (scenario == valid) return true;
  }
  return false;
}

CliArgs parseArgs(int argc, char** argv) {
  CliArgs args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto requireVal = [&](const std::string& flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value for CLI flag " + flag);
      }
      return argv[++i];
    };
    if (a == "--config") {
      args.configPath = requireVal(a);
      args.explicitConfig = true;
    } else if (a == "--headless") {
      args.headless = true;
    } else if (a == "--steps") {
      const std::string val = requireVal(a);
      char* end = nullptr;
      errno = 0;
      const long parsed = std::strtol(val.c_str(), &end, 10);
      if (errno != 0 || end == val.c_str() || *end != '\0' ||
          parsed <= 0 || parsed > 1000000) {
        throw std::runtime_error(
          "--steps must be a positive integer, got \"" + val + "\"");
      }
      args.steps = static_cast<int>(parsed);
    } else if (a == "--scenario") {
      args.scenario = requireVal(a);
      if (!isValidScenario(args.scenario)) {
        throw std::runtime_error(
          "--scenario must be nominal|jaywalk|occluded|hardbrake|"
          "soil_front|soil_mrm|siren|red_light, got \"" + args.scenario + "\"");
      }
    } else if (a == "--trace") {
      args.tracePath = requireVal(a);
    } else if (a == "--dump-dir") {
      args.dumpDir = requireVal(a);
    } else if (a == "--car-dump") {
      args.carDumpPath = requireVal(a);
    } else if (a == "--res") {
      args.resMode = requireVal(a);
    } else if (a == "--pipeline") {
      args.pipelineVer = requireVal(a);
    } else if (a == "--lighting") {
      args.lightingMode = requireVal(a);
    } else if (a == "--spatial-rep") {
      args.spatialRepMode = requireVal(a);
    } else if (a == "--world-model") {
      args.worldModelMode = requireVal(a);
    } else if (a == "--world-model-weights") {
      args.worldModelWeights = requireVal(a);
    } else if (a == "--soil") {
      args.soilMode = requireVal(a);
    } else if (a == "--frontend") {
      args.frontEndMode = requireVal(a);
    } else if (a == "--detector") {
      args.detectorMode = requireVal(a);
    } else if (a == "--tracker") {
      args.trackerMode = requireVal(a);
    } else if (a == "--bev") {
      args.bevMode = requireVal(a);
    } else if (a == "--planner") {
      args.plannerMode = requireVal(a);
    } else if (a == "--help" || a == "-h") {
      std::cout
        << "Usage: cybercab_sim [--config path.yaml] [--pipeline v14|v15]"
        << " [--soil auto|gpu_soil] [--frontend auto|none|v15_photon_plucker]"
        << " [--detector auto|rtdetr] [--tracker auto|bytetrack]"
        << " [--bev auto|bevformer] [--spatial-rep auto|gaussians|legacy|gaussianformer3d]"
        << " [--world-model auto|legacy|lewm|hjepa] [--planner auto|quintic_rss|autoreg]"
        << " [--world-model-weights path.bin] [--lighting day|night_glare] [--headless] [--steps N]"
        << " [--scenario nominal|jaywalk|occluded|hardbrake|soil_front|soil_mrm|siren|red_light]"
        << " [--trace out.jsonl] [--dump-dir dir] [--car-dump out.bmp]"
        << " [--res half|full|cybercab_binned|cybercab]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown CLI argument: \"" + a + "\"");
    }
  }
  return args;
}

void applyScenario(const std::string& scenario, cybercab::SimConfig& cfg,
                   cybercab::WorldEngine& world) {
  if (scenario == "jaywalk") {
    world.triggerJaywalkerCutIn();
  } else if (scenario == "occluded") {
    world.triggerOccludedDartOut();
  } else if (scenario == "hardbrake") {
    world.triggerLeadHardBrake();
  } else if (scenario == "soil_front") {
    cfg.cameras[0].soiled = true;
    cfg.cameras[2].soiled = true;
    cfg.cameras[3].soiled = true;
  } else if (scenario == "soil_mrm") {
    for (int c = 0; c < 5 && c < static_cast<int>(cfg.cameras.size()); ++c) {
      cfg.cameras[static_cast<size_t>(c)].soiled = true;
    }
  } else if (scenario == "siren") {
    world.triggerEmergencySiren();
  } else if (scenario == "red_light") {
    world.setForcedRedSignal(true);
  }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const CliArgs args = parseArgs(argc, argv);
        const std::string resolvedCfg = cybercab::resolveAssetPath(args.configPath);
        if (args.explicitConfig && !std::filesystem::exists(resolvedCfg)) {
          throw std::runtime_error(
            "--config file does not exist: \"" + args.configPath + "\"");
        }
        cybercab::SimConfig cfg = std::filesystem::exists(resolvedCfg)
                                ? cybercab::SimConfig::loadFromYaml(resolvedCfg)
                                : cybercab::SimConfig::defaultConfig();
        if (!args.resMode.empty()) {
          if (!cybercab::SimConfig::isValidResMode(args.resMode)) {
            throw std::runtime_error(
              "--res must be half|full|cybercab_binned|cybercab, got \"" +
              args.resMode + "\"");
          }
          cfg.initialResMode = args.resMode;
        }
        if (!args.pipelineVer.empty()) {
            if (args.pipelineVer != "v14" && args.pipelineVer != "v15") {
                throw std::runtime_error("--pipeline must be \"v14\" or \"v15\", got \"" + args.pipelineVer + "\"");
            }
            cfg.pipelineVersion = args.pipelineVer;
        }
        if (!args.spatialRepMode.empty()) {
            if (!cybercab::SimConfig::isValidSpatialRepMode(args.spatialRepMode)) {
                throw std::runtime_error(
                  "--spatial-rep must be auto|gaussians|legacy|gaussianformer3d, got \"" +
                  args.spatialRepMode + "\"");
            }
            cfg.spatialRepMode = args.spatialRepMode;
        }
        if (!cybercab::SimConfig::isValidSpatialRepMode(cfg.spatialRepMode)) {
            throw std::runtime_error(
              "spatial_rep_mode must be auto|gaussians|legacy|gaussianformer3d, got \"" +
              cfg.spatialRepMode + "\"");
        }
        if (!args.worldModelMode.empty()) {
            if (!cybercab::SimConfig::isValidWorldModelMode(args.worldModelMode)) {
                throw std::runtime_error("--world-model must be legacy|lewm|hjepa, got \"" + args.worldModelMode + "\"");
            }
            cfg.worldModelMode = args.worldModelMode;
        }
        if (!cybercab::SimConfig::isValidWorldModelMode(cfg.worldModelMode)) {
            throw std::runtime_error("world_model_mode invalid: \"" + cfg.worldModelMode + "\"");
        }
        auto applyCliStage = [](const char* flag, const std::string& val,
                                bool (*validFn)(const std::string&), std::string& dst) {
          if (val.empty()) return;
          if (!validFn(val)) {
            throw std::runtime_error(std::string("Invalid value for ") + flag + ": \"" + val + "\"");
          }
          dst = val;
        };
        applyCliStage("--soil", args.soilMode, cybercab::SimConfig::isValidSoilMode, cfg.soilMode);
        applyCliStage("--frontend", args.frontEndMode, cybercab::SimConfig::isValidFrontEndMode, cfg.frontEndMode);
        applyCliStage("--detector", args.detectorMode, cybercab::SimConfig::isValidDetectorMode, cfg.detectorMode);
        applyCliStage("--tracker", args.trackerMode, cybercab::SimConfig::isValidTrackerMode, cfg.trackerMode);
        applyCliStage("--bev", args.bevMode, cybercab::SimConfig::isValidBevMode, cfg.bevMode);
        applyCliStage("--planner", args.plannerMode, cybercab::SimConfig::isValidPlannerMode, cfg.plannerMode);
        if (!args.worldModelWeights.empty()) {
          const std::string resolvedWeights =
            cybercab::resolveAssetPath(args.worldModelWeights);
          if (std::filesystem::exists(resolvedWeights)) {
            cfg.wmSota.weightsPath = resolvedWeights;
          } else if (std::filesystem::exists(args.worldModelWeights)) {
            cfg.wmSota.weightsPath = args.worldModelWeights;
          } else {
            throw std::runtime_error(
              "--world-model-weights file does not exist: \"" +
              args.worldModelWeights + "\"");
          }
        }
    if (!args.lightingMode.empty()) {
      if (args.lightingMode != "day" && args.lightingMode != "night_glare") {
        throw std::runtime_error(
          "--lighting must be \"day\" or \"night_glare\", got \"" +
          args.lightingMode + "\"");
      }
      cfg.lightingMode = args.lightingMode;
    }

        cybercab::WorldEngine world(cfg);
        applyScenario(args.scenario, cfg, world);
        cybercab::VulkanContext ctx;
        cybercab::CameraRigRenderer rig;
        cybercab::PerceptionPipeline perception(cfg);
        cybercab::TrajectoryPlanner planner(cfg);
        cybercab::GpuProfiler profiler;
        cybercab::TraceLogger tracer;

        if (!args.tracePath.empty()) {
            if (!tracer.open(args.tracePath)) {
              std::cerr << "[WARN] Failed to open trace file: "
                        << args.tracePath << "\n";
            }
        }
        if (!args.dumpDir.empty()) {
            std::filesystem::create_directories(args.dumpDir);
        }

        cybercab::PerceptionFrameOutput percOut;
        cybercab::PlannerCommand planCmd;
        const float dtControl = 1.0f / cfg.controlHz;

        if (args.headless) {
            ctx.init(cfg.useVulkanValidation, nullptr);
            std::cout << "Vulkan Headless GPU: " << ctx.deviceName() << "\n";
            rig.init(ctx, cfg, world);
            perception.init(ctx, rig);
            profiler.init(ctx, 64);

            if (!args.carDumpPath.empty()) {
                rig.dumpEgoShowcaseBMP(world, args.carDumpPath);
            }

            cybercab::SimulationSyncClock clock;
            for (int step = 0; step < args.steps; ++step) {
                clock.stepFrame(dtControl, dtControl, dtControl * 2.0f,
                    [&](float simTime, float percDt) {
                        perception.runCamerasAndFrame(
                          ctx, rig, world, simTime, percDt, cfg.occEnableShadows,
                          percOut, &profiler);
                    },
                    [&](int tickIdx, float simTime, float tickDt) {
                        planner.plan(world, percOut, planCmd);
                        if (!args.dumpDir.empty() && (tickIdx == 0 || tickIdx == args.steps / 2 || tickIdx == args.steps - 1)) {
                            char ppmName[256];
                            std::snprintf(ppmName, sizeof(ppmName), "%s/cam_grid_step_%04d.ppm", args.dumpDir.c_str(), tickIdx);
                            rig.dumpCameraGridPPM(ppmName);
                        }
                        world.stepAgents(tickDt);
                        world.stepEgoAndPhysics(tickDt, planCmd, cybercab::ManualInput{});
                        if (tracer.isOpen()) {
                            tracer.logFrame(tickIdx, simTime, cfg, world.ego(), planCmd, percOut, world.lastContact());
                        }
                    });

                if (step % 20 == 0 || step == args.steps - 1) {
                    double totGpuMs = 0.0;
                    for (const auto& kv : percOut.gpuStageMs) totGpuMs += kv.second;
                    std::cout << std::fixed << std::setprecision(2)
                              << "[step " << std::setw(3) << step << "] state=" << planCmd.behaviorState
                              << " v=" << world.ego().speed << "m/s"
                              << " rss=" << planCmd.rssSafeDist << "m"
                              << " fwdSig=" << percOut.forwardEpistemicSigma
                              << " det3D=" << percOut.detections3D.size()
                              << " trk=" << percOut.tracks.size()
                              << " vox=" << percOut.activeVoxels.size()
                              << " shad=" << percOut.shadowVoxels.size()
                              << " gpu=" << totGpuMs << "ms";
                    if (percOut.gaussianFormer3D.active) {
                        std::cout << " gf3d=" << percOut.gaussianFormer3D.gaussianCount
                                  << " corr=" << percOut.gaussianFormer3D.camCorroboratedCount
                                  << " splat=" << percOut.gaussianFormer3D.splattedVoxelCount;
                    } else if (!percOut.v15Gaussians.empty()) {
                        std::cout << " gauss=" << percOut.v15Gaussians.size();
                    }
                    std::cout << "\n";
                }
            }

            profiler.destroy();
            perception.destroy();
            rig.destroy();
            ctx.cleanup();
            return 0;
        }

        // Interactive SDL2 + Vulkan Window Mode
        cybercab::VulkanViewer viewer;
        viewer.init(cfg, world, rig, perception, ctx);
        profiler.init(ctx, 64);
        std::cout << "Vulkan Interactive GPU: " << ctx.deviceName() << "\n";

        cybercab::ViewerToggleState toggles =
          cybercab::ViewerToggleState::forConfig(cfg);
        if (cfg.initialViewMode == "fsd") toggles.viewMode = cybercab::ViewMode::FsdVoxel;
        else if (cfg.initialViewMode == "bev") toggles.viewMode = cybercab::ViewMode::BevTactical;
        else if (cfg.initialViewMode == "reality") toggles.viewMode = cybercab::ViewMode::RealityView;

        cybercab::ManualInput manual;
        std::string toastMsg = "Vulkan 8-Cam Perception Ready (" + ctx.deviceName() + ")";
        auto lastTime = std::chrono::steady_clock::now();
        cybercab::SimulationSyncClock clock;
        cybercab::VisualWorldInterpolator visualInterp;
        constexpr float kMaxInteractiveFrameDtSec = 0.05f;
        constexpr float kMinInterpAlpha = 0.0f;
        constexpr float kMaxInterpAlpha = 1.0f;

        while (viewer.pollEvents(cfg, world, rig, perception, manual, toggles, toastMsg)) {
            const auto now = std::chrono::steady_clock::now();
            const float rawDt = std::chrono::duration<float>(now - lastTime).count();
            lastTime = now;

            clock.stepFrame(rawDt, dtControl, kMaxInteractiveFrameDtSec,
                [&](float simTime, float percDt) {
                    perception.runCamerasAndFrame(
                      ctx, rig, world, simTime, percDt, toggles.showShadows,
                      percOut, &profiler);
                },
                [&](int tickIdx, float simTime, float tickDt) {
                    visualInterp.captureBeforeStep(world);
                    planner.plan(world, percOut, planCmd);
                    world.stepAgents(tickDt);
                    world.stepEgoAndPhysics(tickDt, planCmd, manual);
                    if (tracer.isOpen()) {
                        tracer.logFrame(tickIdx, simTime, cfg, world.ego(), planCmd, percOut, world.lastContact());
                    }
                });

            const float interpAlpha = cybercab::clampf(
                clock.accumSec / dtControl, kMinInterpAlpha, kMaxInterpAlpha);
            const cybercab::VisualWorldPoseView visualPose =
                visualInterp.interpolate(world, interpAlpha);
            viewer.renderFrame(cfg, world, rig, percOut, planCmd, toggles, toastMsg, &visualPose);
        }

        if (ctx.device() != VK_NULL_HANDLE) vkDeviceWaitIdle(ctx.device());
        profiler.destroy();
        perception.destroy();
        rig.destroy();
        viewer.destroy();
        ctx.cleanup();
        return 0;
    } catch (const std::exception& e) {
      std::cerr << "[ERROR] " << e.what() << "\n";
      return EXIT_FAILURE;
    }
}
