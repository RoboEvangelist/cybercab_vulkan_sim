#pragma once
// Lightweight POD per-stage module telemetry embedded in PerceptionFrameOutput.

#include <cstdint>

namespace cybercab::pipeline {

struct StageModuleTelemetry {
  bool active = false;
  const char* backendId = "none";
  uint32_t inputCount = 0u;
  uint32_t outputCount = 0u;
  uint32_t rejectedInvalidCount = 0u;
  bool fmeaFallback = false;
  float stageCpuMs = 0.0f;
};

struct PipelineModulesTelemetry {
  bool active = false;
  StageModuleTelemetry soil{};
  StageModuleTelemetry frontEnd{};
  StageModuleTelemetry detector{};
  StageModuleTelemetry tracker{};
  StageModuleTelemetry bev{};
  StageModuleTelemetry spatial{};
  StageModuleTelemetry worldModel{};
};

}  // namespace cybercab::pipeline
