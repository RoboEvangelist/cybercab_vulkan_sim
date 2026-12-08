#pragma once
// Stateless, zero-allocation extractor converting 2D BEVFormer pillar features
// + track priors into sparse 3D structure seeds (Static, SignalSign, Overhang)
// so pure-Gaussian backends operate without a dense 3D occupancy voxel grid.

#include "config/SimConfig.hpp"
#include "perception/PerceptionTypes.hpp"
#include "perception/spatial/SpatialContract.hpp"
#include <vector>

namespace cybercab::spatial {

class BevPillarSeedExtractor {
public:
  static void extract(const SimConfig& cfg,
                      const EgoState& ego,
                      const BevPillarHostView& view,
                      const std::vector<TrackPriorGpu>& tracks,
                      std::vector<ActiveVoxel>& outSeeds);
};

}  // namespace cybercab::spatial
