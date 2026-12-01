// Shared GLSL library for every Cybercab compute/graphics shader.
// Mirrors the C++ structs in src/perception/PerceptionTypes.hpp and src/sensors/CameraModel.hpp.
#ifndef CYBERCAB_COMMON_GLSL
#define CYBERCAB_COMMON_GLSL

const uint SEM_EMPTY       = 0u;
const uint SEM_VEHICLE     = 1u;
const uint SEM_PEDESTRIAN  = 2u;
const uint SEM_SIGNAL_SIGN = 3u;
const uint SEM_STATIC      = 4u;
const uint SEM_OVERHANG    = 5u;
const uint SEM_CURB        = 6u;
const uint SEM_OCC_SHADOW  = 7u;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
float relu(float v) { return max(v, 0.0); }
float sigmoid(float v) { return 1.0 / (1.0 + exp(-clamp(v, -12.0, 12.0))); }
float silu(float v) { return v * sigmoid(v); }

// Brown-Conrady lens model, d = (k1, k2, p1, p2), operating on normalized image coordinates.
vec2 brownConradyTangential(vec2 xu, vec4 d) {
    float r2 = dot(xu, xu);
    return vec2(2.0 * d.z * xu.x * xu.y + d.w * (r2 + 2.0 * xu.x * xu.x),
                d.z * (r2 + 2.0 * xu.y * xu.y) + 2.0 * d.w * xu.x * xu.y);
}

vec2 brownConradyDistort(vec2 xu, vec4 d) {
    float r2 = dot(xu, xu);
    float radial = 1.0 + d.x * r2 + d.y * r2 * r2;
    return xu * radial + brownConradyTangential(xu, d);
}

// 5-iteration damped 2D Newton-Raphson inversion of Brown-Conrady distortion.
vec2 brownConradyUndistort(vec2 xd, vec4 d) {
    vec2 xu = xd;
    for (int it = 0; it < 5; ++it) {
        const float x = xu.x;
        const float y = xu.y;
        const float r2 = x * x + y * y;
        const float rad = 1.0 + d.x * r2 + d.y * r2 * r2;
        const float dRad = d.x + 2.0 * d.y * r2;
        const float fx = x * rad + 2.0 * d.z * x * y + d.w * (r2 + 2.0 * x * x) - xd.x;
        const float fy = y * rad + d.z * (r2 + 2.0 * y * y) + 2.0 * d.w * x * y - xd.y;
        const float j00 = rad + 2.0 * x * x * dRad + 2.0 * d.z * y + 6.0 * d.w * x;
        const float j01 = 2.0 * x * y * dRad + 2.0 * d.z * x + 2.0 * d.w * y;
        const float j11 = rad + 2.0 * y * y * dRad + 6.0 * d.z * y + 2.0 * d.w * x;
        const float det = j00 * j11 - j01 * j01;
        if (abs(det) < 1e-6) break;
        const float stepX = clamp((j11 * fx - j01 * fy) / det, -0.35, 0.35);
        const float stepY = clamp((-j01 * fx + j00 * fy) / det, -0.35, 0.35);
        xu.x -= stepX;
        xu.y -= stepY;
    }
    return xu;
}

struct TrackPriorGpu {
    vec4 posVel;   // egoX, egoY, vx_world, vz_world
    vec4 sizeMeta; // hx, hz, classId, sigmaPos
    vec4 yawValid; // yaw_world, confidence, trackId, activeFlag
};

struct WorldGhostGpu {
    vec4 worldPosScale; // wx, wy, wz, scale
    vec4 colorAlpha;    // r, g, b, alpha
    vec4 yawMeta;       // yaw, horizonSec, sigma, trackId
};

struct ActiveVoxelGpu {
    vec4 world; // wx, wy, wz, semantic
    vec4 ego;   // egoX, egoY, confidence, epistemicSigma
    vec4 flow;  // vx_world, vz_world, speed, iz
};

#endif
