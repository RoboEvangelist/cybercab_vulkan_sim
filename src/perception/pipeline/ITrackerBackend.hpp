#pragma once
// Polymorphic multi-object 3D tracker interface and zero-alloc CRTP base
// so ByteTrack or custom trackers (e.g., OC-SORT) swap cleanly.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/pipeline/PipelineContract.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace cybercab::pipeline {

class ITrackerBackend {
public:
  virtual ~ITrackerBackend() = default;
  virtual const char* backendId() const noexcept = 0;
  virtual void init(const SimConfig& cfg) = 0;
  virtual void reset() = 0;
  virtual void stepCpu(const SimConfig& cfg, float dt, const EgoState& ego,
                       PerceptionFrameOutput& out,
                       std::vector<TrackPriorGpu>& outTrackPriors) = 0;
};

template <typename Derived>
class TrackerBackendBase : public ITrackerBackend {
public:
  void init(const SimConfig& cfg) final {
    candScratch_.reserve(static_cast<size_t>(std::max(1, cfg.btMaxTracks)));
    derived().onInit(cfg);
  }

  void reset() final {
    candScratch_.clear();
    derived().onReset();
  }

  void stepCpu(const SimConfig& cfg, float dt, const EgoState& ego,
               PerceptionFrameOutput& out,
               std::vector<TrackPriorGpu>& outTrackPriors) final {
    const auto t0 = std::chrono::steady_clock::now();
    candScratch_.clear();
    out.tracks.clear();

    derived().inferTracks(cfg, dt, ego, out.detections3D, candScratch_);

    uint32_t rejected = 0u;
    const size_t maxTr = static_cast<size_t>(std::max(1, cfg.btMaxTracks));
    for (const auto& tr : candScratch_) {
      if (out.tracks.size() >= maxTr) { ++rejected; continue; }
      if (pipeline::isValidTrack3D(tr)) {
        out.tracks.push_back(tr);
      } else {
        ++rejected;
      }
    }
    derived().exportPriors(cfg, ego, out.tracks, outTrackPriors);

    out.pipelineModules.tracker = {
      true, backendId(),
      static_cast<uint32_t>(out.detections3D.size()),
      static_cast<uint32_t>(out.tracks.size()),
      rejected, rejected > 0u,
      std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count()};
  }

protected:
  void onInit(const SimConfig&) {}
  void onReset() {}
  void inferTracks(const SimConfig&, float, const EgoState&,
                   const std::vector<Detection3D>&, std::vector<Track3D>&) {}

  void exportPriors(const SimConfig& cfg, const EgoState& ego,
                    const std::vector<Track3D>& tracks,
                    std::vector<TrackPriorGpu>& out) const {
    out.assign(static_cast<size_t>(std::max(1, cfg.btMaxTracks)), TrackPriorGpu{});
    const float s = std::sin(ego.yaw);
    const float c = std::cos(ego.yaw);
    int idx = 0;
    for (const auto& tr : tracks) {
      if (idx >= cfg.btMaxTracks) break;
      if (tr.state != TrackState::Tracked && tr.state != TrackState::Lost) continue;
      const float dx = tr.worldPos.x - ego.pos.x;
      const float dz = tr.worldPos.z - ego.pos.z;
      TrackPriorGpu g{};
      g.posVel = {dx * s + dz * c, dx * c - dz * s, tr.worldVel.x, tr.worldVel.z};
      g.sizeMeta = {tr.halfExtents.x, tr.halfExtents.z,
                    static_cast<float>(static_cast<int>(tr.semantic)), tr.posSigmaM};
      g.yawValid = {tr.yaw, tr.score, static_cast<float>(tr.trackId), 1.0f};
      out[static_cast<size_t>(idx++)] = g;
    }
  }

private:
  Derived& derived() noexcept { return static_cast<Derived&>(*this); }
  std::vector<Track3D> candScratch_;
};

}  // namespace cybercab::pipeline
