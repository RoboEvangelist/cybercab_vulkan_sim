#pragma once

#include "world/WorldEngine.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace cybercab {

/// Zero-allocation fixed-capacity visual pose interpolator decouples 36 Hz
/// physics/perception updates from 60-240 Hz swapchain presentation without
/// mutating authoritative WorldEngine simulation state.
class VisualWorldInterpolator {
public:
    static constexpr size_t kMaxVisualVehicles = 32u;
    static constexpr size_t kMaxVisualPedestrians = 32u;
    static constexpr float kMaxInterpStepDistM = 6.0f;
    static constexpr float kMaxInterpStepDistSqM =
        kMaxInterpStepDistM * kMaxInterpStepDistM;
    static constexpr float kMinAlpha = 0.0f;
    static constexpr float kMaxAlpha = 1.0f;

    void reset() noexcept {
        hasPrev_ = false;
        prevVehicleCount_ = 0u;
        prevPedCount_ = 0u;
    }

    bool hasPreviousSnapshot() const noexcept { return hasPrev_; }

    void captureBeforeStep(const WorldEngine& world) noexcept {
        const EgoState& ego = world.ego();
        prevEgo_.pos = ego.pos;
        prevEgo_.yaw = ego.yaw;
        prevEgo_.pitch = ego.pitch;
        prevEgo_.roll = ego.roll;
        prevEgo_.steerAngle = ego.steerAngle;
        prevEgo_.wheelSpin = ego.wheelSpin;

        const auto& vehs = world.vehicles();
        prevVehicleCount_ = std::min(vehs.size(), kMaxVisualVehicles);
        for (size_t i = 0u; i < prevVehicleCount_; ++i) {
            prevVehicles_[i].pos = vehs[i].pos;
            prevVehicles_[i].yaw = vehs[i].yaw;
        }

        const auto& peds = world.pedestrians();
        prevPedCount_ = std::min(peds.size(), kMaxVisualPedestrians);
        for (size_t i = 0u; i < prevPedCount_; ++i) {
            prevPeds_[i].x = peds[i].x;
            prevPeds_[i].z = peds[i].z;
            prevPeds_[i].yaw = peds[i].yaw;
            prevPeds_[i].legAngle = peds[i].legAngle;
            prevPeds_[i].armAngle = peds[i].armAngle;
        }
        hasPrev_ = true;
    }

    VisualWorldPoseView interpolate(const WorldEngine& world, float rawAlpha) noexcept {
        const float alpha = sanitizeAlpha(rawAlpha);
        const EgoState& currEgo = world.ego();
        copyEgoPodFields(outEgo_, currEgo);

        const auto& vehs = world.vehicles();
        const size_t vehCount = std::min(vehs.size(), kMaxVisualVehicles);
        const auto& peds = world.pedestrians();
        const size_t pedCount = std::min(peds.size(), kMaxVisualPedestrians);

        const float egoDx = currEgo.pos.x - prevEgo_.pos.x;
        const float egoDz = currEgo.pos.z - prevEgo_.pos.z;
        const bool egoTeleported =
            !std::isfinite(egoDx) || !std::isfinite(egoDz) ||
            (egoDx * egoDx + egoDz * egoDz) > kMaxInterpStepDistSqM;

        const bool canInterpEgo = hasPrev_ && !egoTeleported;
        if (canInterpEgo) {
            outEgo_.pos = {
                lerpf(prevEgo_.pos.x, currEgo.pos.x, alpha),
                lerpf(prevEgo_.pos.y, currEgo.pos.y, alpha),
                lerpf(prevEgo_.pos.z, currEgo.pos.z, alpha)};
            outEgo_.yaw =
                wrapAngle(prevEgo_.yaw + alpha * wrapAngle(currEgo.yaw - prevEgo_.yaw));
            outEgo_.pitch =
                prevEgo_.pitch + alpha * wrapAngle(currEgo.pitch - prevEgo_.pitch);
            outEgo_.roll =
                prevEgo_.roll + alpha * wrapAngle(currEgo.roll - prevEgo_.roll);
            outEgo_.steerAngle =
                prevEgo_.steerAngle + alpha * wrapAngle(currEgo.steerAngle - prevEgo_.steerAngle);
            outEgo_.wheelSpin =
                lerpf(prevEgo_.wheelSpin, currEgo.wheelSpin, alpha);
        }

        const bool canInterpVehs =
            hasPrev_ && (vehs.size() == prevVehicleCount_) &&
            (vehs.size() <= kMaxVisualVehicles);
        for (size_t i = 0u; i < vehCount; ++i) {
            const auto& cv = vehs[i];
            if (canInterpVehs) {
                const auto& pv = prevVehicles_[i];
                const float dx = cv.pos.x - pv.pos.x;
                const float dz = cv.pos.z - pv.pos.z;
                if (std::isfinite(dx) && std::isfinite(dz) &&
                    (dx * dx + dz * dz) <= kMaxInterpStepDistSqM) {
                    outVehicles_[i].pos = {
                        lerpf(pv.pos.x, cv.pos.x, alpha),
                        lerpf(pv.pos.y, cv.pos.y, alpha),
                        lerpf(pv.pos.z, cv.pos.z, alpha)};
                    outVehicles_[i].yaw =
                        wrapAngle(pv.yaw + alpha * wrapAngle(cv.yaw - pv.yaw));
                    continue;
                }
            }
            outVehicles_[i].pos = cv.pos;
            outVehicles_[i].yaw = cv.yaw;
        }

        const bool canInterpPeds =
            hasPrev_ && (peds.size() == prevPedCount_) &&
            (peds.size() <= kMaxVisualPedestrians);
        for (size_t i = 0u; i < pedCount; ++i) {
            const auto& cp = peds[i];
            if (canInterpPeds) {
                const auto& pp = prevPeds_[i];
                const float dx = cp.x - pp.x;
                const float dz = cp.z - pp.z;
                if (std::isfinite(dx) && std::isfinite(dz) &&
                    (dx * dx + dz * dz) <= kMaxInterpStepDistSqM) {
                    outPeds_[i].x = lerpf(pp.x, cp.x, alpha);
                    outPeds_[i].z = lerpf(pp.z, cp.z, alpha);
                    outPeds_[i].yaw =
                        wrapAngle(pp.yaw + alpha * wrapAngle(cp.yaw - pp.yaw));
                    outPeds_[i].legAngle = lerpf(pp.legAngle, cp.legAngle, alpha);
                    outPeds_[i].armAngle = lerpf(pp.armAngle, cp.armAngle, alpha);
                    continue;
                }
            }
            outPeds_[i].x = cp.x;
            outPeds_[i].z = cp.z;
            outPeds_[i].yaw = cp.yaw;
            outPeds_[i].legAngle = cp.legAngle;
            outPeds_[i].armAngle = cp.armAngle;
        }

        return VisualWorldPoseView{
            &outEgo_,
            outVehicles_.data(),
            vehCount,
            outPeds_.data(),
            pedCount};
    }

private:
    struct EgoPoseSnapshot {
        Vec3 pos{};
        float yaw = 0.0f;
        float pitch = 0.0f;
        float roll = 0.0f;
        float steerAngle = 0.0f;
        float wheelSpin = 0.0f;
    };

    static float sanitizeAlpha(float rawAlpha) noexcept {
        if (!std::isfinite(rawAlpha)) {
            return kMaxAlpha;
        }
        return clampf(rawAlpha, kMinAlpha, kMaxAlpha);
    }

    static void copyEgoPodFields(EgoState& dst, const EgoState& src) noexcept {
        dst.pos = src.pos;
        dst.yaw = src.yaw;
        dst.speed = src.speed;
        dst.accel = src.accel;
        dst.steerAngle = src.steerAngle;
        dst.yawRate = src.yawRate;
        dst.wheelSpin = src.wheelSpin;
        dst.pitch = src.pitch;
        dst.pitchRate = src.pitchRate;
        dst.roll = src.roll;
        dst.rollRate = src.rollRate;
        dst.currentLateralOffset = src.currentLateralOffset;
        dst.gear = src.gear;
        dst.autoshiftHoldSec = src.autoshiftHoldSec;
        dst.stopSignHoldTimer = src.stopSignHoldTimer;
        dst.passedStopSignCooldown = src.passedStopSignCooldown;
        dst.rssSafeDist = src.rssSafeDist;
        dst.minObstacleDist = src.minObstacleDist;
        dst.aebActive = src.aebActive;
        dst.collisionHoldTimer = src.collisionHoldTimer;
        dst.loopProgressU = src.loopProgressU;
        dst.hx = src.hx;
        dst.hy = src.hy;
        dst.hz = src.hz;
        dst.centerOffsetForward = src.centerOffsetForward;
    }

    bool hasPrev_ = false;
    EgoPoseSnapshot prevEgo_{};
    size_t prevVehicleCount_ = 0u;
    std::array<VisualVehiclePose, kMaxVisualVehicles> prevVehicles_{};
    size_t prevPedCount_ = 0u;
    std::array<VisualPedestrianPose, kMaxVisualPedestrians> prevPeds_{};

    EgoState outEgo_{};
    std::array<VisualVehiclePose, kMaxVisualVehicles> outVehicles_{};
    std::array<VisualPedestrianPose, kMaxVisualPedestrians> outPeds_{};
};

}  // namespace cybercab
