#include "perception/v15/AudioTokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace cybercab::v15 {
namespace {

const Vec3 kMicPosVeh[AudioTokenizer::kNumMics] = {
    { 0.055f, 1.45f,  0.055f}, // compact 11cm roof-pod array (< lambda/2 -> zero grating lobes)
    {-0.055f, 1.45f,  0.055f},
    { 0.055f, 1.45f, -0.055f},
    {-0.055f, 1.45f, -0.055f},
};

float hashNoise(uint32_t s) {
    s ^= s >> 16;
    s *= 0x7feb352du;
    s ^= s >> 15;
    s *= 0x846ca68bu;
    s ^= s >> 16;
    return (static_cast<float>(s & 0xFFFFu) / 32767.5f) - 1.0f;
}

constexpr float kTwoPi = 2.0f * kPi;
constexpr float kHannHalfWeight = 0.5f;
constexpr float kGoertzelCoeffScale = 2.0f;

const std::array<float, AudioTokenizer::kFrameSamples>& hannWindow() {
    static const std::array<float, AudioTokenizer::kFrameSamples> kWin = []() {
        std::array<float, AudioTokenizer::kFrameSamples> w{};
        const float denom = static_cast<float>(AudioTokenizer::kFrameSamples - 1);
        for (int i = 0; i < AudioTokenizer::kFrameSamples; ++i) {
            w[static_cast<size_t>(i)] =
                kHannHalfWeight -
                kHannHalfWeight * std::cos((kTwoPi * static_cast<float>(i)) / denom);
        }
        return w;
    }();
    return kWin;
}

float goertzelPowerPreWindowed(const float* winSamples, int count, float targetHz, float fs) {
    const float w = kTwoPi * targetHz / fs;
    const float coeff = kGoertzelCoeffScale * std::cos(w);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    for (int i = 0; i < count; ++i) {
        s0 = winSamples[i] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    const float countF = static_cast<float>(count);
    return (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (countF * countF);
}

float sampleLinear(const float* buf, float idx) {
    const int k0 = static_cast<int>(std::floor(idx));
    const float f = idx - static_cast<float>(k0);
    return buf[k0] * (1.0f - f) + buf[k0 + 1] * f;
}

float beamPower(const std::array<std::array<float, AudioTokenizer::kFrameSamples>, AudioTokenizer::kNumMics>& pcm,
                float theta) {
    const Vec3 u{std::sin(theta), 0.0f, std::cos(theta)};
    float shifts[AudioTokenizer::kNumMics]{};
    for (int m = 0; m < AudioTokenizer::kNumMics; ++m) {
        shifts[m] = (kMicPosVeh[m].dot(u) / AudioTokenizer::kSpeedOfSound) *
                    static_cast<float>(AudioTokenizer::kSampleRateHz);
    }
    double pSum = 0.0;
    for (int n = 25; n < AudioTokenizer::kFrameSamples - 25; ++n) {
        float acc = 0.0f;
        for (int m = 0; m < AudioTokenizer::kNumMics; ++m) {
            acc += sampleLinear(pcm[m].data(), static_cast<float>(n) - shifts[m]);
        }
        pSum += static_cast<double>(acc * acc);
    }
    return static_cast<float>(pSum);
}

} // namespace

void AudioTokenizer::synthesize48kHzFrame(const WorldEngine& world, uint32_t frameSeed,
                                          std::array<std::array<float, kFrameSamples>, kNumMics>& outPcm,
                                          float ambientNoiseRms) {
    const EgoState& ego = world.ego();
    const EmergencySirenState& siren = world.siren();
    const Mat4 worldFromEgo = world.getEgoWorldMatrix();
    const Vec3 egoVelW{std::sin(ego.yaw) * ego.speed, 0.0f, std::cos(ego.yaw) * ego.speed};

    Vec3 micW0[kNumMics]{};
    for (int m = 0; m < kNumMics; ++m) micW0[m] = worldFromEgo.transformPoint(kMicPosVeh[m]);

    for (int m = 0; m < kNumMics; ++m) {
        for (int n = 0; n < kFrameSamples; ++n) {
            float val = ambientNoiseRms * hashNoise(frameSeed * 9781u + static_cast<uint32_t>(m * kFrameSamples + n));
            if (siren.active) {
                const float t = static_cast<float>(n) / static_cast<float>(kSampleRateHz);
                const Vec3 src = siren.pos + siren.vel * t;
                const Vec3 rx = micW0[m] + egoVelW * t;
                const float dist = std::max(1.0f, (rx - src).norm());
                const float tRet = siren.phase + t - dist / kSpeedOfSound;
                const float phiWail = 2.0f * kPi * (siren.baseFreqHz * tRet -
                    (180.0f / (2.0f * kPi * 1.3f)) * std::cos(2.0f * kPi * 1.3f * tRet));
                const float phiPilot = 2.0f * kPi * kPilotCarrierHz * tRet;
                const float amp = 8.0f / std::max(dist, 2.0f);
                val += amp * (0.55f * std::sin(phiPilot) + 0.45f * std::sin(phiWail));
            }
            outPcm[m][n] = val;
        }
    }
}

AudioToken AudioTokenizer::process48kHzFrame(const std::array<std::array<float, kFrameSamples>, kNumMics>& pcm) {
    constexpr std::array<float, 5> kSirenBandHz{720.0f, 820.0f, 920.0f, 1040.0f, 1180.0f};
    constexpr std::array<float, 3> kAmbBandHz{180.0f, 280.0f, 380.0f};
    constexpr float kNumAmbBandsF = static_cast<float>(kAmbBandHz.size());
    constexpr float kMinAmbPower = 1e-7f;
    constexpr float kSnrBaseline = 4.0f;
    constexpr float kSnrScale = 16.0f;
    constexpr float kSirenDetectConfThresh = 0.35f;
    constexpr int kCoarseAzimuthBins = 36;
    constexpr int kFineAzimuthHalfSteps = 8;
    constexpr float kFineAzimuthStepDeg = 1.25f;
    constexpr float kInitBestPower = -1.0f;
    constexpr int kNumDopplerBins = 64;
    constexpr float kDopplerStartHz = 856.0f;
    constexpr float kDopplerStepHz = 2.0f;
    constexpr float kDopplerNormHz = 60.0f;
    constexpr float kMinSnrForLog = 1.0f;
    constexpr float kLogSnrNorm = 3.0f;
    constexpr float kPeakFreqNormHz = 1500.0f;

    AudioToken tok{};
    const auto& win = hannWindow();
    std::array<std::array<float, kFrameSamples>, kNumMics> winPcm{};
    for (int m = 0; m < kNumMics; ++m) {
        const float* src = pcm[static_cast<size_t>(m)].data();
        float* dst = winPcm[static_cast<size_t>(m)].data();
        for (int i = 0; i < kFrameSamples; ++i) {
            dst[i] = src[i] * win[static_cast<size_t>(i)];
        }
    }

    const float fs = static_cast<float>(kSampleRateHz);
    float sirenPower = 0.0f, ambPower = 0.0f;
    for (int m = 0; m < kNumMics; ++m) {
        const float* wm = winPcm[static_cast<size_t>(m)].data();
        for (const float f : kSirenBandHz) {
            sirenPower = std::max(sirenPower, goertzelPowerPreWindowed(wm, kFrameSamples, f, fs));
        }
        float localAmb = 0.0f;
        for (const float f : kAmbBandHz) {
            localAmb += goertzelPowerPreWindowed(wm, kFrameSamples, f, fs);
        }
        ambPower += localAmb / kNumAmbBandsF;
    }
    ambPower = std::max(kMinAmbPower, ambPower / static_cast<float>(kNumMics));
    const float snr = sirenPower / ambPower;
    tok.confidence = clampf((snr - kSnrBaseline) / kSnrScale, 0.0f, 1.0f);
    tok.sirenDetected = (tok.confidence > kSirenDetectConfThresh);
    if (!tok.sirenDetected) return tok;

    float bestTheta = 0.0f, bestP = kInitBestPower;
    for (int k = 0; k < kCoarseAzimuthBins; ++k) {
        const float th = -kPi + (kTwoPi * static_cast<float>(k)) /
                                   static_cast<float>(kCoarseAzimuthBins);
        const float p = beamPower(pcm, th);
        if (p > bestP) { bestP = p; bestTheta = th; }
    }
    const float coarseTh = bestTheta;
    for (int k = -kFineAzimuthHalfSteps; k <= kFineAzimuthHalfSteps; ++k) {
        const float th = wrapAngle(coarseTh + degToRad(kFineAzimuthStepDeg * static_cast<float>(k)));
        const float p = beamPower(pcm, th);
        if (p > bestP) { bestP = p; bestTheta = th; }
    }
    tok.bearingVehRad = wrapAngle(bestTheta);

    float bestF = kPilotCarrierHz, bestFp = kInitBestPower;
    for (int i = 0; i <= kNumDopplerBins; ++i) {
        const float f = kDopplerStartHz + kDopplerStepHz * static_cast<float>(i);
        float pSum = 0.0f;
        for (int m = 0; m < kNumMics; ++m) {
            pSum += goertzelPowerPreWindowed(
                winPcm[static_cast<size_t>(m)].data(), kFrameSamples, f, fs);
        }
        const float p = pSum / static_cast<float>(kNumMics);
        if (p > bestFp) {
            bestFp = p;
            bestF = f;
        }
    }
    tok.peakFreqHz = bestF;
    tok.dopplerShiftHz = bestF - kPilotCarrierHz;
    tok.embed = {tok.confidence, std::sin(tok.bearingVehRad), std::cos(tok.bearingVehRad),
                 clampf(tok.dopplerShiftHz / kDopplerNormHz, -1.0f, 1.0f),
                 clampf(std::log10(std::max(snr, kMinSnrForLog)) / kLogSnrNorm, 0.0f, 1.0f),
                 bestF / kPeakFreqNormHz, 0.0f, 1.0f};
    return tok;
}

AudioToken AudioTokenizer::stepFromWorld(const WorldEngine& world, uint32_t frameIdx) {
    std::array<std::array<float, kFrameSamples>, kNumMics> pcm{};
    synthesize48kHzFrame(world, frameIdx, pcm);
    return process48kHzFrame(pcm);
}

} // namespace cybercab::v15
