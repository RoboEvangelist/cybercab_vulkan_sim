#include "perception/v15/LatentPredictor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace cybercab::v15 {
namespace {

constexpr size_t kFrameN = static_cast<size_t>(PatchTokenizer::kTokensPerFrame);
constexpr int kViewW = PatchTokenizer::kGridW;
constexpr int kViewH = PatchTokenizer::kGridH;
constexpr float kTokenActiveThresh = 0.035f;
constexpr float kFwdFlowSpeedThreshMs = 2.5f;
constexpr float kYawShiftPatchGain = 18.0f;
constexpr int kCorridorMinGx = 10, kCorridorMaxGx = 21;
constexpr int kCorridorMinGy = 9, kCorridorMaxGy = 19;
constexpr size_t kTopKCorridorResiduals = 16u;

float tokenDiff(const PatchTokenGpu& a, const PatchTokenGpu& b) {
    const float dr = std::abs(a.app0.x - b.app0.x) + std::abs(a.app0.y - b.app0.y) + std::abs(a.app0.z - b.app0.z);
    const float de = std::abs(a.app1.y - b.app1.y) + std::abs(a.app1.z - b.app1.z) + std::abs(a.app1.w - b.app1.w);
    return 0.45f * dr + 0.85f * de;
}

} // namespace

void LatentPredictor::reset() {
  last_ = {};
  cachedRingHandle_ = VK_NULL_HANDLE;
  cachedSlot_ = -1;
}

LatentEvalResult LatentPredictor::evaluateTokens(const PatchTokenGpu* prevSlot, const PatchTokenGpu* currSlot,
                                                 const EgoState& prevEgo, const EgoState& currEgo,
                                                 uint32_t validSlots, float staticSkipRatio,
                                                 const V15PolicyConfig& policy) {
    constexpr float kValidTokenWeightThresh = 0.5f;
    constexpr uint32_t kMinPairSlots = 2u;
    constexpr float kMaxKvReuseRatio = 0.75f;
    constexpr float kStaticWorkWeight = 0.45f;
    constexpr float kKvWorkWeight = 0.35f;
    constexpr float kBaseWorkFrac = 0.45f;
    constexpr float kActiveWorkWeight = 0.55f;
    constexpr float kFp16SpeedupFactor = 2.0f;
    constexpr float kMinEffectiveWorkFrac = 0.18f;
    constexpr int kBaseSearchDelta = 1;
    constexpr int kFastFwdSearchDy = 2;
    constexpr float kInitBestDiff = 10.0f;
    constexpr float kValidDiffMax = 9.0f;
    constexpr std::array<int, 2> kFwdViews{1, 8}; // Front-Main + VRU corridor
    constexpr size_t kMaxCorridorSamples = 288u;

    LatentEvalResult res{};
    if (!currSlot) return res;

    int activeCnt = 0;
    for (size_t i = 0; i < kFrameN; ++i) {
        const auto& t = currSlot[i];
        const float activity = t.app1.y + std::sqrt(t.app1.z * t.app1.z + t.app1.w * t.app1.w);
        if (t.app0.w > kValidTokenWeightThresh && activity > kTokenActiveThresh) ++activeCnt;
    }
    const float activeFrac = static_cast<float>(activeCnt) / static_cast<float>(kFrameN);
    res.telemetry.tokenSparsityRatio = 1.0f - activeFrac;
    res.telemetry.staticSkipRatio = clampf(staticSkipRatio, 0.0f, 1.0f);
    res.telemetry.kvCacheReuseRatio = (validSlots >= kMinPairSlots)
        ? clampf(static_cast<float>(std::min<uint32_t>(validSlots, PatchTokenizer::kHistoryFrames) - 1u) /
                 static_cast<float>(PatchTokenizer::kHistoryFrames), 0.0f, kMaxKvReuseRatio)
        : 0.0f;
    const float workFrac = (1.0f - kStaticWorkWeight * res.telemetry.staticSkipRatio) *
                           (1.0f - kKvWorkWeight * res.telemetry.kvCacheReuseRatio) *
                           (kBaseWorkFrac + kActiveWorkWeight * activeFrac);
    res.telemetry.effectiveSpeedupX = kFp16SpeedupFactor / std::max(kMinEffectiveWorkFrac, workFrac);

    if (!prevSlot || validSlots < kMinPairSlots) return res;

    const int yawShift = static_cast<int>(std::lround(wrapAngle(currEgo.yaw - prevEgo.yaw) * kYawShiftPatchGain));
    const int dyHi = (currEgo.speed > kFwdFlowSpeedThreshMs) ? kFastFwdSearchDy : kBaseSearchDelta;
    std::array<float, kMaxCorridorSamples> residuals{};
    size_t resCount = 0u;
    for (int v : kFwdViews) {
        const size_t base =
            static_cast<size_t>(v) * static_cast<size_t>(kViewW * kViewH);
        for (int gy = kCorridorMinGy; gy <= kCorridorMaxGy; ++gy) {
            for (int gx = kCorridorMinGx; gx <= kCorridorMaxGx; ++gx) {
                const PatchTokenGpu& c =
                    currSlot[base + static_cast<size_t>(gy) * kViewW + gx];
                if (c.app0.w < kValidTokenWeightThresh) continue;
                float best = kInitBestDiff;
                for (int dy = -kBaseSearchDelta; dy <= dyHi; ++dy) {
                    const int py = std::clamp(gy + dy, 0, kViewH - 1);
                    for (int dx = -kBaseSearchDelta; dx <= kBaseSearchDelta; ++dx) {
                        const int px = std::clamp(gx - yawShift + dx, 0, kViewW - 1);
                        const PatchTokenGpu& p =
                            prevSlot[base + static_cast<size_t>(py) * kViewW + px];
                        if (p.app0.w > kValidTokenWeightThresh) best = std::min(best, tokenDiff(c, p));
                    }
                }
                if (best < kValidDiffMax && resCount < kMaxCorridorSamples) {
                    residuals[resCount++] = best;
                }
            }
        }
    }
    if (resCount > 0u) {
        const size_t topK = std::min<size_t>(kTopKCorridorResiduals, resCount);
        auto beginIt = residuals.begin();
        auto endIt = residuals.begin() + static_cast<std::ptrdiff_t>(resCount);
        std::nth_element(beginIt, endIt - static_cast<std::ptrdiff_t>(topK), endIt);
        double topSum = 0.0;
        for (size_t i = resCount - topK; i < resCount; ++i) {
            topSum += residuals[i];
        }
        const float peakSurprise =
            static_cast<float>(topSum / static_cast<double>(topK));
        const float excess = peakSurprise - policy.latentSurpriseBaseline;
        res.latentNovelty = clampf(excess / policy.latentSurpriseScale, 0.0f, 1.0f);
        res.surpriseSigmaDelta = policy.latentSigmaGain * res.latentNovelty;
    }
    return res;
}

LatentEvalResult LatentPredictor::evaluate(const PatchTokenizer& patches, const StaticSpatialMemory& staticMem,
                                           const V15PolicyConfig& policy) {
    constexpr uint32_t kMinPairSlots = 2u;
    constexpr VkDeviceSize kSlotBytes = static_cast<VkDeviceSize>(kFrameN) * sizeof(PatchTokenGpu);
    constexpr VkDeviceSize kMinRingBytes =
        static_cast<VkDeviceSize>(PatchTokenizer::kHistoryFrames) * kSlotBytes;

    const float skipRatio = staticMem.readbackStats().selectiveRefreshSkipRatio;
    const uint32_t valid = patches.validSlots();
    const VkBuffer ringHandle = patches.ringSSBO().handle();
    if (ringHandle == VK_NULL_HANDLE || valid == 0u) {
        last_ = {};
        cachedRingHandle_ = VK_NULL_HANDLE;
        cachedSlot_ = -1;
        last_.telemetry.staticSkipRatio = clampf(skipRatio, 0.0f, 1.0f);
        return last_;
    }

    const uint32_t currSlot = patches.latestWrittenSlot();
    const uint32_t prevSlot = (valid >= kMinPairSlots)
        ? ((currSlot + PatchTokenizer::kHistoryFrames - 1u) % PatchTokenizer::kHistoryFrames)
        : currSlot;
    const auto& egos = patches.slotEgoStates();

    const auto* mappedRing = static_cast<const PatchTokenGpu*>(patches.ringSSBO().mappedData());
    if (mappedRing != nullptr && patches.ringSSBO().size() >= kMinRingBytes) {
        patches.ringSSBO().invalidateCacheRange(
            static_cast<VkDeviceSize>(currSlot) * kSlotBytes, kSlotBytes);
        const PatchTokenGpu* prevPtr = nullptr;
        if (valid >= kMinPairSlots) {
            if (cachedRingHandle_ != ringHandle || cachedSlot_ != static_cast<int>(prevSlot)) {
                patches.ringSSBO().invalidateCacheRange(
                    static_cast<VkDeviceSize>(prevSlot) * kSlotBytes, kSlotBytes);
            }
            prevPtr = mappedRing + static_cast<size_t>(prevSlot) * kFrameN;
        }
        const PatchTokenGpu* currPtr = mappedRing + static_cast<size_t>(currSlot) * kFrameN;
        cachedRingHandle_ = ringHandle;
        cachedSlot_ = static_cast<int>(currSlot);
        last_ = evaluateTokens(prevPtr, currPtr, egos[prevSlot],
                               egos[currSlot], valid, skipRatio, policy);
        return last_;
    }

    const PatchTokenGpu* prevPtr = nullptr;
    if (valid >= kMinPairSlots) {
        if (cachedRingHandle_ == ringHandle &&
            cachedSlot_ == static_cast<int>(prevSlot) &&
            currScratch_.size() == kFrameN) {
            std::swap(prevScratch_, currScratch_);
        } else {
            prevScratch_.resize(kFrameN);
            patches.ringSSBO().download(
                prevScratch_.data(), kSlotBytes,
                static_cast<VkDeviceSize>(prevSlot) * kSlotBytes);
        }
        prevPtr = prevScratch_.data();
    }
    currScratch_.resize(kFrameN);
    patches.ringSSBO().download(
        currScratch_.data(), kSlotBytes,
        static_cast<VkDeviceSize>(currSlot) * kSlotBytes);
    cachedRingHandle_ = ringHandle;
    cachedSlot_ = static_cast<int>(currSlot);
    last_ = evaluateTokens(prevPtr, currScratch_.data(), egos[prevSlot],
                           egos[currSlot], valid, skipRatio, policy);
    return last_;
}

} // namespace cybercab::v15
