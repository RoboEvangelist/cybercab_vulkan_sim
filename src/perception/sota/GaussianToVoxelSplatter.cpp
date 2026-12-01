#include "perception/sota/GaussianToVoxelSplatter.hpp"

#include "perception/BEVFormer.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cybercab::sota {
namespace {

constexpr int kMaxSplatSpanXY = 2;
constexpr int kMaxSplatSpanZ = 2;
constexpr float kBaseEpistemicSigmaM = 0.24f;
constexpr float kMinDynEpistemicSigmaM = 0.05f;
constexpr float kMinStaticEpistemicSigmaM = 0.11f;
constexpr float kMaxEpistemicSigmaM = 0.85f;
constexpr float kCorrobSigmaDecay = 0.35f;
constexpr float kPriorVoxelWeight = 0.30f;
constexpr float kSplatVoxelWeight = 1.00f;
constexpr float kMinWeightEps = 1e-5f;

} // namespace

void GaussianToVoxelSplatter::reserve(size_t maxVoxels) {
    const size_t cap = std::max<size_t>(maxVoxels, 1024u);
    cellIndexMap_.assign(cap, -1);
    accumScratch_.reserve(cap);
    prevNx_ = 0;
    prevNy_ = 0;
    prevNz_ = 0;
}

int GaussianToVoxelSplatter::packCellKey(int ix, int iy, int iz, int nx, int ny) {
    return (iz * ny + iy) * nx + ix;
}

float GaussianToVoxelSplatter::queryVoxelOccupancyAndSemantic(
    const std::vector<Gaussian3DPrimitive>& gaussians,
    const Vec3& worldPt,
    float cutoffSq,
    SemanticClass& outSem,
    Vec3& outVel,
    float& outEpistemicSigma) {
    double emptyProd = 1.0;
    std::array<float, kNumGaussianSemClasses> semWeighted{};
    std::array<float, kNumGaussianSemClasses> probs{};
    float velX = 0.0f;
    float velZ = 0.0f;
    float wSum = 0.0f;
    uint32_t maxCorrob = 0u;

    for (const auto& g : gaussians) {
        if (g.opacity < kMinGaussianOpacity) continue;
        const Vec3 local = g.rot.invRotateVector(worldPt - g.mean);
        const float sx = std::max(kDefaultMinScaleM, g.scale.x);
        const float sy = std::max(kDefaultMinScaleM, g.scale.y);
        const float sz = std::max(kDefaultMinScaleM, g.scale.z);
        const float mSq = (local.x * local.x) / (sx * sx) +
                          (local.y * local.y) / (sy * sy) +
                          (local.z * local.z) / (sz * sz);
        if (mSq > cutoffSq) continue;

        const float contrib = clampf(g.opacity * std::exp(kGaussianExpHalf * mSq),
                                     0.0f, kMaxGaussianOpacity);
        emptyProd *= (1.0 - static_cast<double>(contrib));
        g.softmaxProbs(probs);
        for (uint32_t c = 0u; c < kNumGaussianSemClasses; ++c) {
            semWeighted[c] += contrib * probs[c];
        }
        velX += g.velWorld.x * contrib;
        velZ += g.velWorld.z * contrib;
        wSum += contrib;
        maxCorrob = std::max(maxCorrob, g.camCorrobCount);
    }

    const float occProb = clampf(static_cast<float>(1.0 - emptyProd), 0.0f, 1.0f);
    uint32_t bestCls = 0u;
    float bestScore = -1.0f;
    constexpr uint32_t kNumPhysicalSemClasses = static_cast<uint32_t>(SemanticClass::OccShadow);
    for (uint32_t c = 1u; c < kNumPhysicalSemClasses; ++c) {
      if (semWeighted[c] > bestScore) {
        bestScore = semWeighted[c];
        bestCls = c;
      }
    }
    outSem = (bestScore > kMinWeightEps) ? static_cast<SemanticClass>(bestCls) : SemanticClass::Empty;
    outVel = (wSum > kMinWeightEps) ? Vec3{velX / wSum, 0.0f, velZ / wSum} : Vec3{};
    outEpistemicSigma = clampf(
        kBaseEpistemicSigmaM / (1.0f + kCorrobSigmaDecay * static_cast<float>(maxCorrob)),
        kMinDynEpistemicSigmaM, kMaxEpistemicSigmaM);
    return occProb;
}

uint32_t GaussianToVoxelSplatter::splatToVoxels(const SimConfig& cfg,
                                              const GaussianFormer3DConfig& gfCfg,
                                              const EgoState& ego,
                                              const std::vector<Gaussian3DPrimitive>& gaussians,
                                              std::vector<ActiveVoxel>& inOutVoxels) {
    const float stepX = (gfCfg.splatVoxelStepX > 0.05f) ? gfCfg.splatVoxelStepX : cfg.occStepX;
    const float stepY = (gfCfg.splatVoxelStepY > 0.05f) ? gfCfg.splatVoxelStepY : cfg.occStepY;
    const float stepZ = (gfCfg.splatVoxelStepZ > 0.05f) ? gfCfg.splatVoxelStepZ : cfg.occStepZ;
    const int nx = std::max(1, static_cast<int>(std::lround((cfg.occMaxX - cfg.occMinX) / stepX)));
    const int ny = std::max(1, static_cast<int>(std::lround((cfg.occMaxY - cfg.occMinY) / stepY)));
    const int nz = std::max(1, static_cast<int>(std::lround((cfg.occMaxZ - cfg.occMinZ) / stepZ)));
    const size_t totalCells = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);

    if (cellIndexMap_.size() == totalCells &&
        prevNx_ == nx && prevNy_ == ny && prevNz_ == nz) {
      for (const auto& acc : accumScratch_) {
        cellIndexMap_[static_cast<size_t>(packCellKey(acc.ix, acc.iy, acc.iz, nx, ny))] = -1;
      }
    } else {
      if (cellIndexMap_.capacity() < totalCells) cellIndexMap_.reserve(totalCells);
      cellIndexMap_.assign(totalCells, -1);
      prevNx_ = nx;
      prevNy_ = ny;
      prevNz_ = nz;
    }
    accumScratch_.clear();

    const Mat4 worldFromIso = BEVFormer::worldFromIsoEgo(ego);
    const Mat4 isoFromWorld = worldFromIso.inverseRigid();

    auto getOrCreateSlot = [&](int ix, int iy, int iz) -> int {
        const int key = packCellKey(ix, iy, iz, nx, ny);
        int& slot = cellIndexMap_[static_cast<size_t>(key)];
        if (slot < 0) {
            slot = static_cast<int>(accumScratch_.size());
            CellAccum cell{};
            cell.ix = ix;
            cell.iy = iy;
            cell.iz = iz;
            accumScratch_.push_back(cell);
        }
        return slot;
    };

    // Preserve prior non-shadow observations without double-counting into Gaussian products.
    for (const auto& v : inOutVoxels) {
        if (v.sem == SemanticClass::Empty || v.sem == SemanticClass::OccShadow) continue;
        const int ix = static_cast<int>(std::floor((v.egoX - cfg.occMinX) / stepX));
        const int iy = static_cast<int>(std::floor((v.egoY - cfg.occMinY) / stepY));
        const int iz = static_cast<int>(std::floor((v.wy - cfg.occMinZ) / stepZ));
        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) continue;

        const int slot = getOrCreateSlot(ix, iy, iz);
        auto& acc = accumScratch_[static_cast<size_t>(slot)];
        const float cleanConf = clampf(v.confidence, 0.0f, kMaxGaussianOpacity);
        acc.priorConf = std::max(acc.priorConf, cleanConf);
        const float priorW = cleanConf * kPriorVoxelWeight;
        const uint32_t cls = std::min(static_cast<uint32_t>(v.sem), kNumGaussianSemClasses - 1u);
        acc.semWeighted[cls] += priorW;
        acc.velXSum += v.vx * priorW;
        acc.velZSum += v.vz * priorW;
        acc.wSum += priorW;
    }
    const size_t priorCellCount = accumScratch_.size();

  // Splat live-observed anisotropic 3D Gaussians over local voxel neighborhood.
  constexpr int kMaxHorizSpan = 14;
  constexpr int kMaxVertSpan = 10;
  const int maxSpanX = std::min(kMaxHorizSpan, std::max(kMaxSplatSpanXY, static_cast<int>(std::ceil(3.0f / stepX))));
  const int maxSpanY = std::min(kMaxHorizSpan, std::max(kMaxSplatSpanXY, static_cast<int>(std::ceil(3.0f / stepY))));
  const int maxSpanZ = std::min(kMaxVertSpan, std::max(kMaxSplatSpanZ, static_cast<int>(std::ceil(1.6f / stepZ))));
  const float horizStepMax = std::max(stepX, stepY);
  const float horizStepMin = std::min(stepX, stepY);
  std::array<float, kNumGaussianSemClasses> probs{};
  for (const auto& g : gaussians) {
    if (g.opacity < kMinGaussianOpacity || g.fromStaticMem) continue;
    const Vec3 centerIso = isoFromWorld.transformPoint(g.mean);
    const SemanticClass gSem = g.argmaxSemantic();
    const float trackFloorXZ = g.fromTrack
      ? ((gSem == SemanticClass::Pedestrian) ? (0.56f * horizStepMax) : (0.45f * horizStepMin))
      : 0.0f;
    const float sx = clampf(std::max(trackFloorXZ, g.scale.x * gfCfg.voxelScaleX),
                            kDefaultMinScaleM, kDefaultMaxScaleM);
    const float sy = clampf(g.scale.y * gfCfg.voxelScaleY, kDefaultMinScaleM, kDefaultMaxScaleM);
    const float sz = clampf(std::max(trackFloorXZ, g.scale.z * gfCfg.voxelScaleZ),
                            kDefaultMinScaleM, kDefaultMaxScaleM);
    const float rIso = gfCfg.splatRadiusSigmaMul * std::max({sx, sy, sz});
    const bool compactSplat = (!g.isDynamic || rIso <= 1.25f);
    const int capX = compactSplat
      ? std::min(maxSpanX, std::max(1, static_cast<int>(std::lround(1.0f / stepX))))
      : maxSpanX;
    const int capY = compactSplat
      ? std::min(maxSpanY, std::max(1, static_cast<int>(std::lround(1.0f / stepY))))
      : maxSpanY;
    const int capZ = (!g.isDynamic && gSem != SemanticClass::SignalSign)
      ? std::min(maxSpanZ, std::max(1, static_cast<int>(std::lround(0.5f / stepZ))))
      : maxSpanZ;
    const int spanX = std::min(capX, static_cast<int>(std::ceil(rIso / stepX)));
    const int spanY = std::min(capY, static_cast<int>(std::ceil(rIso / stepY)));
    const int spanZ = std::min(capZ, static_cast<int>(std::ceil(rIso / stepZ)));

    const int cx = static_cast<int>(std::floor((centerIso.x - cfg.occMinX) / stepX));
    const int cy = static_cast<int>(std::floor((centerIso.y - cfg.occMinY) / stepY));
    const int cz = static_cast<int>(std::floor((centerIso.z - cfg.occMinZ) / stepZ));

    const int ixMin = std::max(0, cx - spanX), ixMax = std::min(nx - 1, cx + spanX);
    const int iyMin = std::max(0, cy - spanY), iyMax = std::min(ny - 1, cy + spanY);
    const int izMin = std::max(0, cz - spanZ), izMax = std::min(nz - 1, cz + spanZ);
    if (ixMin > ixMax || iyMin > iyMax || izMin > izMax) continue;

    g.softmaxProbs(probs);
    const float trPadXZ = 0.55f * horizStepMax;
    const float trPadY = 0.55f * stepZ;
    const float invSxSq = 1.0f / (sx * sx);
    const float invSySq = 1.0f / (sy * sy);
    const float invSzSq = 1.0f / (sz * sz);

    for (int iz = izMin; iz <= izMax; ++iz) {
      const float zIso = cfg.occMinZ + (static_cast<float>(iz) + 0.5f) * stepZ;
      for (int iy = iyMin; iy <= iyMax; ++iy) {
        const float yIso = cfg.occMinY + (static_cast<float>(iy) + 0.5f) * stepY;
        for (int ix = ixMin; ix <= ixMax; ++ix) {
          const int key = packCellKey(ix, iy, iz, nx, ny);
          const int existingSlot = cellIndexMap_[static_cast<size_t>(key)];
          const bool hasPriorCell =
            (existingSlot >= 0 && static_cast<size_t>(existingSlot) < priorCellCount);
          if (!g.fromTrack && !hasPriorCell) {
            continue;
          }
          const float xIso = cfg.occMinX + (static_cast<float>(ix) + 0.5f) * stepX;
          const Vec3 wp = worldFromIso.transformPoint({xIso, yIso, zIso});
          const Vec3 local = g.rot.invRotateVector(wp - g.mean);
          if (g.fromTrack &&
              (std::abs(local.x) > g.scale.x + trPadXZ ||
               std::abs(local.y) > g.scale.y + trPadY ||
               std::abs(local.z) > g.scale.z + trPadXZ)) {
            continue;
          }
          const float mSq = (local.x * local.x) * invSxSq +
                            (local.y * local.y) * invSySq +
                            (local.z * local.z) * invSzSq;
          if (mSq > gfCfg.splatSigmaCutoffSq) continue;

                    const float w = clampf(g.opacity * kSplatVoxelWeight * std::exp(kGaussianExpHalf * mSq),
                                           0.0f, kMaxGaussianOpacity);
                    const int slot = getOrCreateSlot(ix, iy, iz);
                    auto& acc = accumScratch_[static_cast<size_t>(slot)];
                    if (g.fromTrack) {
                        acc.emptyProd *= (1.0 - static_cast<double>(w));
                        ++acc.dynSplatCount;
                    } else {
                        acc.maxStaticOcc = std::max(acc.maxStaticOcc, w);
                        ++acc.staticSplatCount;
                    }
                    for (uint32_t c = 0u; c < kNumGaussianSemClasses; ++c) {
                        acc.semWeighted[c] += w * probs[c];
                    }
                    acc.velXSum += g.velWorld.x * w;
                    acc.velZSum += g.velWorld.z * w;
                    acc.wSum += w;
                    acc.maxCorrob = std::max(acc.maxCorrob, g.camCorrobCount);
                }
            }
        }
    }

    // Rebuild refined activeVoxels without dropping below grid capacity reservation.
    inOutVoxels.clear();
    uint32_t splattedCount = 0u;
    const float occThresh = std::max(gfCfg.minVoxelOccProb, cfg.occThreshold * 0.85f);
    for (const auto& acc : accumScratch_) {
        const float dynOcc = (acc.dynSplatCount > 0u)
            ? clampf(static_cast<float>(1.0 - acc.emptyProd), 0.0f, 1.0f) : 0.0f;
        const float staticOcc = (acc.staticSplatCount > 0u && acc.maxCorrob > 0u)
            ? std::max(acc.priorConf, lerpf(acc.priorConf, acc.maxStaticOcc, 0.45f)) : acc.priorConf;
        const float occProb = std::max(dynOcc, staticOcc);

    constexpr uint32_t kNumPhysicalSemClasses = static_cast<uint32_t>(SemanticClass::OccShadow);
    uint32_t bestCls = 0u;
    float bestScore = -1.0f;
    for (uint32_t c = 1u; c < kNumPhysicalSemClasses; ++c) {
      if (acc.semWeighted[c] > bestScore) {
        bestScore = acc.semWeighted[c];
        bestCls = c;
      }
    }
        if (bestScore <= kMinWeightEps) continue;

        const float cellThresh = (bestCls == static_cast<uint32_t>(SemanticClass::SignalSign))
            ? std::min(occThresh, 0.25f) : occThresh;
        if (occProb < cellThresh) continue;

        const float xIso = cfg.occMinX + (static_cast<float>(acc.ix) + 0.5f) * stepX;
        const float yIso = cfg.occMinY + (static_cast<float>(acc.iy) + 0.5f) * stepY;
        const float zIso = cfg.occMinZ + (static_cast<float>(acc.iz) + 0.5f) * stepZ;
        const Vec3 wp = worldFromIso.transformPoint({xIso, yIso, zIso});
        const float invW = (acc.wSum > kMinWeightEps) ? (1.0f / acc.wSum) : 0.0f;
        const SemanticClass outSem = static_cast<SemanticClass>(bestCls);
        const bool isDynCls = (outSem == SemanticClass::Vehicle || outSem == SemanticClass::Pedestrian);
        const float minSigma = isDynCls ? kMinDynEpistemicSigmaM : kMinStaticEpistemicSigmaM;
        const float sigma = clampf(
            kBaseEpistemicSigmaM / (1.0f + kCorrobSigmaDecay * static_cast<float>(acc.maxCorrob)),
            minSigma, kMaxEpistemicSigmaM);

        inOutVoxels.push_back(ActiveVoxel{
            xIso, yIso, zIso, wp.x, wp.z,
            outSem,
            occProb,
            acc.velXSum * invW,
            acc.velZSum * invW,
            sigma
        });
        ++splattedCount;
    }

    int staticMemFused = 0;
    for (const auto& g : gaussians) {
        if (!g.fromStaticMem || !g.staticMemLocked || g.confidence < 0.55f || staticMemFused >= 32) continue;
        const Vec3 iso = isoFromWorld.transformPoint(g.mean);
        if (iso.x <= 0.0f || std::abs(iso.y) <= 2.2f) continue;
        if (iso.x < cfg.occMinX || iso.x > cfg.occMaxX ||
            iso.y < cfg.occMinY || iso.y > cfg.occMaxY ||
            g.mean.y < 0.0f || g.mean.y > cfg.occMaxZ) continue;
        inOutVoxels.push_back(ActiveVoxel{
            iso.x, iso.y, g.mean.y, g.mean.x, g.mean.z,
            g.argmaxSemantic(),
            g.confidence,
            0.0f, 0.0f,
            kMinDynEpistemicSigmaM
        });
        ++staticMemFused;
        ++splattedCount;
    }
    return splattedCount;
}

} // namespace cybercab::sota
