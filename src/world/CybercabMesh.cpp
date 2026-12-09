#include "world/CybercabMesh.hpp"
#include "world/CybercabBodyLoft.hpp"
#include <cmath>

namespace cybercab {
using namespace mesh_detail;
namespace {

void emitAeroWheel(std::vector<SceneVertex>& verts, std::vector<uint32_t>& idx,
                   const Mat4& wm, float outerR, float sideSign) {
  struct RingPt {
    float rf, xOff, nxSign, nRad;
    Vec3 col;
  };
  const RingPt prof[] = {{1.000f, -0.114f, 0.00f, 1.00f, kTireDark},
                         {1.000f, 0.114f, 0.00f, 1.00f, kTireDark},
                         {0.925f, 0.125f, 0.65f, 0.76f, kTireDark},
                         {0.835f, 0.126f, 1.00f, 0.00f, kTireDark},
                         {0.825f, 0.132f, 0.85f, 0.53f, kTrimDark},
                         {0.810f, 0.134f, 1.00f, 0.00f, kGoldBase},
                         {0.685f, 0.126f, 0.93f, -0.36f, kGoldBright},
                         {0.115f, 0.121f, 0.99f, -0.12f, kGoldBright},
                         {0.055f, 0.115f, 0.92f, -0.38f, kGoldBase},
                         {0.000f, 0.115f, 1.00f, 0.00f, kGoldDark}};
  constexpr int kNR = static_cast<int>(sizeof(prof) / sizeof(prof[0]));
  const float semF = kCybercabSemTag;
  const float dTheta = (2.0f * kPi) / static_cast<float>(kWheelSegs);
  for (int p = 0; p + 1 < kNR; ++p) {
    const auto& a = prof[p];
    const auto& b = prof[p + 1];
    const uint32_t base = static_cast<uint32_t>(verts.size());
    for (int s = 0; s <= kWheelSegs; ++s) {
      const float th = static_cast<float>(s) * dTheta, cs = std::cos(th),
                  sn = std::sin(th);
      const Vec3 p0 = wm.transformPoint(
        {sideSign * a.xOff, cs * (a.rf * outerR), sn * (a.rf * outerR)});
      const Vec3 p1 = wm.transformPoint(
        {sideSign * b.xOff, cs * (b.rf * outerR), sn * (b.rf * outerR)});
      const Vec3 n0 =
        wm.transformVector({sideSign * a.nxSign, cs * a.nRad, sn * a.nRad})
          .normalized();
      const Vec3 n1 =
        wm.transformVector({sideSign * b.nxSign, cs * b.nRad, sn * b.nRad})
          .normalized();
      verts.push_back({p0.x, p0.y, p0.z, n0.x, n0.y, n0.z, b.col.x, b.col.y,
                       b.col.z, 1.0f, 0.0f, semF, 0, 0});
      verts.push_back({p1.x, p1.y, p1.z, n1.x, n1.y, n1.z, b.col.x, b.col.y,
                       b.col.z, 1.0f, 0.0f, semF, 0, 0});
    }
    for (int s = 0; s < kWheelSegs; ++s) {
      const uint32_t i0 = base + static_cast<uint32_t>(s * 2);
      if (sideSign > 0.0f) {
        idx.push_back(i0);
        idx.push_back(i0 + 3);
        idx.push_back(i0 + 1);
        idx.push_back(i0);
        idx.push_back(i0 + 2);
        idx.push_back(i0 + 3);
      } else {
        idx.push_back(i0);
        idx.push_back(i0 + 1);
        idx.push_back(i0 + 3);
        idx.push_back(i0);
        idx.push_back(i0 + 3);
        idx.push_back(i0 + 2);
      }
    }
  }
}

void emitWheelWellLiner(std::vector<SceneVertex>& verts,
                        std::vector<uint32_t>& idx, const Mat4& sprungMat,
                        float xCenter, float zCenter, float axleY,
                        float linerR) {
  constexpr int kArchSegs = 16;
  const float semF = kCybercabSemTag;
  const uint32_t base = static_cast<uint32_t>(verts.size());
  for (int i = 0; i <= kArchSegs; ++i) {
    const float a =
      lerpf(0.0f, kPi, static_cast<float>(i) / static_cast<float>(kArchSegs));
    const float ly = axleY + std::sin(a) * linerR,
                lz = zCenter - std::cos(a) * linerR;
    const Vec3 n =
      sprungMat.transformVector({0.0f, -std::sin(a), std::cos(a)}).normalized();
    const Vec3 pIn = sprungMat.transformPoint({xCenter - 0.19f, ly, lz});
    const Vec3 pOut = sprungMat.transformPoint({xCenter + 0.19f, ly, lz});
    verts.push_back({pIn.x, pIn.y, pIn.z, n.x, n.y, n.z, kTrimDark.x,
                     kTrimDark.y, kTrimDark.z, 1, 0, semF, 0, 0});
    verts.push_back({pOut.x, pOut.y, pOut.z, n.x, n.y, n.z, kTrimDark.x,
                     kTrimDark.y, kTrimDark.z, 1, 0, semF, 0, 0});
  }
  for (int i = 0; i < kArchSegs; ++i) {
    const uint32_t b = base + static_cast<uint32_t>(i * 2);
    idx.push_back(b);
    idx.push_back(b + 3);
    idx.push_back(b + 2);
    idx.push_back(b);
    idx.push_back(b + 1);
    idx.push_back(b + 3);
  }
}

struct CybercabWheelSpec {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float r = 0.0f;
  float lr = 0.0f;
  bool front = false;
};

constexpr float kFrontLinerR = 0.398f;
constexpr float kRearLinerR = 0.424f;
constexpr size_t kNumCybercabWheels = 4u;
constexpr std::array<CybercabWheelSpec, kNumCybercabWheels> kWheelSpecs = {{
  {kTrackHalfF, kWheelAxleYF, kFrontAxleZ, kTireOuterRF, kFrontLinerR, true},
  {-kTrackHalfF, kWheelAxleYF, kFrontAxleZ, kTireOuterRF, kFrontLinerR, true},
  {kTrackHalfR, kWheelAxleYR, kRearAxleZ, kTireOuterRR, kRearLinerR, false},
  {-kTrackHalfR, kWheelAxleYR, kRearAxleZ, kTireOuterRR, kRearLinerR, false},
}};

struct RigidMeshTemplate {
  std::vector<SceneVertex> verts;
  std::vector<uint32_t> indices;
};

void appendRigidTemplate(std::vector<SceneVertex>& outVerts,
                         std::vector<uint32_t>& outIdx,
                         const RigidMeshTemplate& tpl, const Mat4& xf) {
  const size_t nV = tpl.verts.size();
  const size_t nI = tpl.indices.size();
  const size_t oldV = outVerts.size();
  const size_t oldI = outIdx.size();
  const uint32_t base = static_cast<uint32_t>(oldV);
  outVerts.resize(oldV + nV);
  outIdx.resize(oldI + nI);

  const SceneVertex* srcV = tpl.verts.data();
  SceneVertex* dstV = outVerts.data() + oldV;
  for (size_t i = 0u; i < nV; ++i) {
    SceneVertex v = srcV[i];
    const Vec3 wp = xf.transformPoint({v.px, v.py, v.pz});
    // Strict rigid rotation+translation preserves prebaked unit normals without sqrt.
    const Vec3 wn = xf.transformVector({v.nx, v.ny, v.nz});
    v.px = wp.x;
    v.py = wp.y;
    v.pz = wp.z;
    v.nx = wn.x;
    v.ny = wn.y;
    v.nz = wn.z;
    dstV[i] = v;
  }

  const uint32_t* srcI = tpl.indices.data();
  uint32_t* dstI = outIdx.data() + oldI;
  for (size_t i = 0u; i < nI; ++i) {
    dstI[i] = base + srcI[i];
  }
}

const RigidMeshTemplate& cybercabWireTemplate() {
  static const RigidMeshTemplate kTpl = []() {
    constexpr float kRoofWireAlpha = 0.45f, kRoofWireEmis = 1.0f;
    constexpr float kSideWireAlpha = 0.40f, kSideWireEmis = 0.9f;
    const Mat4 kId = Mat4::translation({0.0f, 0.0f, 0.0f});
    Station st[kNumSt]{};
    for (int i = 0; i < kNumSt; ++i) st[i] = evalStation(kZStations[i]);
    Vec3 hRoof[kNumSt][3]{}, hSideR[kNumSt][2]{}, hSideL[kNumSt][2]{};
    for (int i = 0; i < kNumSt; ++i) {
      hRoof[i][0] = {-st[i].wCan, st[i].yCan, st[i].z};
      hRoof[i][1] = {0.0f, st[i].yRoof, st[i].z};
      hRoof[i][2] = {st[i].wCan, st[i].yCan, st[i].z};
      hSideR[i][0] = {st[i].wBot, st[i].yBot, st[i].z};
      hSideR[i][1] = {st[i].wCan, st[i].yCan, st[i].z};
      hSideL[i][0] = {-st[i].wCan, st[i].yCan, st[i].z};
      hSideL[i][1] = {-st[i].wBot, st[i].yBot, st[i].z};
    }
    RigidMeshTemplate t;
    emitGrid<kNumSt, 3>(t.verts, t.indices, kId, hRoof, kNumSt, 3, kHoloCyan,
                        kRoofWireAlpha, kRoofWireEmis, true);
    emitGrid<kNumSt, 2>(t.verts, t.indices, kId, hSideR, kNumSt, 2, kHoloCyan,
                        kSideWireAlpha, kSideWireEmis, false);
    emitGrid<kNumSt, 2>(t.verts, t.indices, kId, hSideL, kNumSt, 2, kHoloCyan,
                        kSideWireAlpha, kSideWireEmis, false);
    return t;
  }();
  return kTpl;
}

const RigidMeshTemplate& cybercabSprungPrefixTemplate() {
  static const RigidMeshTemplate kTpl = []() {
    const Mat4 kId = Mat4::translation({0.0f, 0.0f, 0.0f});
    Station st[kNumSt]{};
    for (int i = 0; i < kNumSt; ++i) st[i] = evalStation(kZStations[i]);

    Vec3 loR[kNumSt][3]{}, loL[kNumSt][3]{}, upR[kNumSt][3]{}, upL[kNumSt][3]{};
    Vec3 roofGrid[18][7]{}, hoodGrid[17][7]{};
    constexpr float kRoofCols[7] = {-1.0f, -0.68f, -0.36f, 0.0f,
                                    0.36f, 0.68f,  1.0f};
    constexpr float kRoofFadeZMin = -0.82f, kRoofFadeZMax = 1.02f;
    constexpr float kRoofFadeZSpan = 1.84f, kRoofCrownLiftM = 0.012f;
    constexpr float kSideSigns[2] = {-1.0f, 1.0f};
    constexpr float kMirrorRotAbsZ = 0.50f, kMarkerEmis = 0.35f, kNoseTrimRotY = 0.35f;

    for (int i = 0; i < kNumSt; ++i) {
      loR[i][0] = {st[i].wBot, st[i].yBot, st[i].z};
      loR[i][1] = {st[i].wBelly, st[i].yBelly, st[i].z};
      loR[i][2] = {st[i].wShld, st[i].yShld, st[i].z};
      loL[i][0] = {-st[i].wShld, st[i].yShld, st[i].z};
      loL[i][1] = {-st[i].wBelly, st[i].yBelly, st[i].z};
      loL[i][2] = {-st[i].wBot, st[i].yBot, st[i].z};
      upR[i][0] = {st[i].wShld, st[i].yShld, st[i].z};
      upR[i][1] = {st[i].wUpMid, st[i].yUpMid, st[i].z};
      upR[i][2] = {st[i].wCan, st[i].yCan, st[i].z};
      upL[i][0] = {-st[i].wCan, st[i].yCan, st[i].z};
      upL[i][1] = {-st[i].wUpMid, st[i].yUpMid, st[i].z};
      upL[i][2] = {-st[i].wShld, st[i].yShld, st[i].z};
      if (i < 18) {
        const float rFade =
          (st[i].z > kRoofFadeZMin && st[i].z < kRoofFadeZMax)
            ? std::sin(kPi * clampf((st[i].z - kRoofFadeZMin) / kRoofFadeZSpan, 0.0f, 1.0f))
            : 0.0f;
        for (int c = 0; c < 7; ++c) {
          roofGrid[i][c] = {
            kRoofCols[c] * st[i].wCan,
            lerpf(st[i].yRoof, st[i].yCan, kRoofCols[c] * kRoofCols[c]) +
              ((c == 2 || c == 4) ? kRoofCrownLiftM * rFade : 0.0f),
            st[i].z};
        }
      } else if (i >= 20) {
        for (int c = 0; c < 7; ++c) {
          hoodGrid[i - 20][c] = {
            kRoofCols[c] * st[i].wCan,
            lerpf(st[i].yRoof, st[i].yCan, kRoofCols[c] * kRoofCols[c]),
            st[i].z};
        }
      }
    }

    RigidMeshTemplate t;
    emitGrid<kNumSt, 3>(t.verts, t.indices, kId, loR, kNumSt, 3, kGoldBase,
                        1.0f, 0.0f, false);
    emitGrid<kNumSt, 3>(t.verts, t.indices, kId, loL, kNumSt, 3, kGoldBase,
                        1.0f, 0.0f, false);
    emitGrid<kNumSt, 3>(t.verts, t.indices, kId, upR, kNumSt, 3, kGoldBright,
                        1.0f, 0.0f, false);
    emitGrid<kNumSt, 3>(t.verts, t.indices, kId, upL, kNumSt, 3, kGoldBright,
                        1.0f, 0.0f, false);
    emitGrid<18, 7>(t.verts, t.indices, kId, roofGrid, 18, 7, kGoldBright, 1.0f,
                    0.0f, true);
    emitGrid<17, 7>(t.verts, t.indices, kId, hoodGrid, 17, 7, kGoldBright, 1.0f,
                    0.0f, true);
    emitWindshieldAndPillars(t.verts, t.indices, kId);
    emitSculptedEndCap(t.verts, t.indices, kId, st[0], false);
    emitSculptedEndCap(t.verts, t.indices, kId, st[kNumSt - 1], true);
    emitSideWindows(t.verts, t.indices, kId, st);
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.34f, 1.24f}),
              {1.12f, 0.34f, 3.60f}, kTrimDark);
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.305f, 1.38f}),
              {1.845f, 0.130f, 1.92f}, kCharcoalTrim);
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.290f, 3.280f}),
              {1.38f, 0.045f, 0.22f}, kCharcoalTrim);
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.335f, 3.295f}),
              {1.16f, 0.075f, 0.12f}, kTrimDark);
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.380f, -0.825f}),
              {1.52f, 0.165f, 0.13f}, kCharcoalTrim);
    for (const float sx : kSideSigns) {
      appendBox(t.verts, t.indices, Mat4::translation({sx * 0.76f, 0.380f, -0.60f}),
                {0.09f, 0.155f, 0.44f}, kCharcoalTrim);
      appendBox(t.verts, t.indices,
                Mat4::translation({sx * 0.818f, 1.13f, 0.78f}) *
                  Mat4::rotZ(sx * kMirrorRotAbsZ),
                {0.024f, 0.34f, 0.040f}, kTrimDark);
      appendBox(t.verts, t.indices, Mat4::translation({sx * 0.902f, 0.80f, 2.24f}),
                {0.046f, 0.042f, 0.13f}, kTrimDark);
      appendBox(t.verts, t.indices, Mat4::translation({sx * 0.835f, 0.435f, 3.09f}),
                {0.022f, 0.095f, 0.024f}, kAmberMarker, 1.0f, kMarkerEmis);
      appendBox(t.verts, t.indices,
                Mat4::translation({sx * 0.620f, 0.562f, 3.25f}) *
                  Mat4::rotY(sx > 0.0f ? -kNoseTrimRotY : kNoseTrimRotY),
                {0.26f, 0.045f, 0.07f}, kTrimDark);
    }
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.430f, 3.356f}),
              {0.28f, 0.13f, 0.014f}, kPlateWhite);
    appendBox(t.verts, t.indices, Mat4::translation({0.0f, 0.385f, -0.892f}),
              {0.28f, 0.13f, 0.012f}, kPlateWhite);
    return t;
  }();
  return kTpl;
}

const RigidMeshTemplate& wheelLinerTemplate(size_t wIdx) {
  static const std::array<RigidMeshTemplate, kNumCybercabWheels> kLiners = []() {
    constexpr float kLinerXScale = 0.90f;
    const Mat4 kId = Mat4::translation({0.0f, 0.0f, 0.0f});
    std::array<RigidMeshTemplate, kNumCybercabWheels> arr{};
    for (size_t i = 0u; i < kNumCybercabWheels; ++i) {
      const auto& w = kWheelSpecs[i];
      emitWheelWellLiner(arr[i].verts, arr[i].indices, kId,
                         w.x * kLinerXScale, w.z, w.y, w.lr);
    }
    return arr;
  }();
  return kLiners[wIdx];
}

const RigidMeshTemplate& aeroWheelTemplate(size_t wIdx) {
  static const std::array<RigidMeshTemplate, kNumCybercabWheels> kWheels = []() {
    constexpr float kPosSideSign = 1.0f;
    constexpr float kNegSideSign = -1.0f;
    const Mat4 kId = Mat4::translation({0.0f, 0.0f, 0.0f});
    std::array<RigidMeshTemplate, kNumCybercabWheels> arr{};
    for (size_t i = 0u; i < kNumCybercabWheels; ++i) {
      const auto& w = kWheelSpecs[i];
      emitAeroWheel(arr[i].verts, arr[i].indices, kId, w.r,
                    (w.x >= 0.0f) ? kPosSideSign : kNegSideSign);
    }
    return arr;
  }();
  return kWheels[wIdx];
}

}  // namespace

void appendCybercabVehicleMesh(std::vector<SceneVertex>& verts,
                               std::vector<uint32_t>& indices,
                               const EgoState& ego, const Mat4& egoMat,
                               const Mat4& sprungMat, bool fsdWireMode) {
  if (fsdWireMode) {
    appendRigidTemplate(verts, indices, cybercabWireTemplate(), sprungMat);
    return;
  }

  constexpr float kOpaqueAlpha = 1.0f;
  constexpr float kBrakeDecelThreshMs2 = -0.45f;
  constexpr float kBrakeSpeedThreshMs = 0.25f;
  constexpr float kRearPodXCoords[2] = {-0.58f, 0.58f};
  constexpr float kRearPodEmisBrake = 2.4f, kRearPodEmisIdle = 0.9f;
  constexpr float kDrlBarEmis = 2.9f, kDrlSideEmis = 2.6f, kDrlSideYaw = 0.46f;
  constexpr float kDrlSideXCoords[2] = {-0.72f, 0.72f};
  constexpr float kTailBarEmisBrake = 4.4f, kTailBarEmisIdle = 1.5f;
  constexpr float kRevLedEmis = 3.2f;

  appendRigidTemplate(verts, indices, cybercabSprungPrefixTemplate(), sprungMat);

  const bool isBraking =
    ego.accel < kBrakeDecelThreshMs2 || ego.speed < kBrakeSpeedThreshMs || ego.aebActive;
  for (const float rx : kRearPodXCoords) {
    appendBox(verts, indices,
              sprungMat * Mat4::translation({rx, 0.468f, -0.890f}),
              {0.28f, 0.020f, 0.018f}, kTailLed, kOpaqueAlpha,
              isBraking ? kRearPodEmisBrake : kRearPodEmisIdle);
  }
  appendBox(verts, indices,
            sprungMat * Mat4::translation({0.0f, 0.558f, 3.31f}),
            {1.40f, 0.048f, 0.05f}, kTrimDark);
  appendBox(verts, indices,
            sprungMat * Mat4::translation({0.0f, 0.558f, 3.332f}),
            {1.34f, 0.024f, 0.04f}, kDrlLed, kOpaqueAlpha, kDrlBarEmis);
  for (const float sx : kDrlSideXCoords) {
    appendBox(verts, indices,
              sprungMat * Mat4::translation({sx, 0.558f, 3.24f}) *
                Mat4::rotY(sx > 0.0f ? -kDrlSideYaw : kDrlSideYaw),
              {0.04f, 0.022f, 0.15f}, kDrlLed, kOpaqueAlpha, kDrlSideEmis);
  }
  appendBox(verts, indices,
            sprungMat * Mat4::translation({0.0f, 0.880f, -0.888f}),
            {1.50f, 0.032f, 0.055f}, kTrimDark);
  appendBox(verts, indices,
            sprungMat * Mat4::translation({0.0f, 0.848f, -0.884f}),
            {1.46f, 0.030f, 0.036f}, kTailLed, kOpaqueAlpha,
            isBraking ? kTailBarEmisBrake : kTailBarEmisIdle);
  if (ego.gear < 0) {
    appendBox(verts, indices,
              sprungMat * Mat4::translation({0.0f, 0.818f, -0.888f}),
              {0.48f, 0.024f, 0.03f}, kRevLed, kOpaqueAlpha, kRevLedEmis);
  }
  for (size_t wIdx = 0u; wIdx < kNumCybercabWheels; ++wIdx) {
    const auto& w = kWheelSpecs[wIdx];
    appendRigidTemplate(verts, indices, wheelLinerTemplate(wIdx), sprungMat);
    const Mat4 wm = egoMat * Mat4::translation({w.x, w.y, w.z}) *
                    Mat4::rotY(w.front ? ego.steerAngle : 0.0f) *
                    Mat4::rotX(ego.wheelSpin);
    appendRigidTemplate(verts, indices, aeroWheelTemplate(wIdx), wm);
  }
}

}  // namespace cybercab
