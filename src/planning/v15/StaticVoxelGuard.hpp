#pragma once
// Pure grounded on-road Static-class obstacle filters shared by FSD v15
// safety shield and autoregressive rollout scoring (delegating to spatial view).

#include "perception/spatial/SpatialStaticGuard.hpp"

namespace cybercab::v15 {

using spatial::kStaticVoxMinYM;
using spatial::kStaticVoxMaxYM;
using spatial::kStaticVoxMinConf;
using spatial::kStaticVoxMinOccSigma;
using spatial::kStaticVoxMaxRoadLatM;
using spatial::kStaticGaussMinYM;
using spatial::kStaticGaussMaxYM;
using spatial::kStaticGaussMinOpacity;

using spatial::isGroundedStaticVoxel;
using spatial::voxelRoadLateralM;
using spatial::isOnRoadBlockingStaticVoxel;
using spatial::isGroundedStaticGaussian;
using spatial::gaussianRoadLateralM;
using spatial::isOnRoadBlockingStaticGaussian;

}  // namespace cybercab::v15
