// What raiway_demo and the browser build share: the mixed course, the exported end-to-end policies and the controller
// that runs them on a RaiSim world as the training environment does.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "raisim/World.hpp"

namespace raiway {

constexpr double kGrid = 0.02;
constexpr double kWheelRadius = 0.254, kTireOffset = 0.09745, kWheelHalfWidth = 0.026, kBaseHeight = 0.814;
constexpr int kJoints = 6, kObHead = 28;
/// the body grid (SegwayController::updateHeightScan): per side 2 lines of points 0.1 m apart from 1 m behind to 4 m ahead of the base, along its yaw heading
constexpr double kLineBack = 1.0, kLineFront = 4.0, kScanClip = 2.0;
constexpr int kLinePointsPerMetre = 10, kLinePoints = int((kLineBack + kLineFront) * kLinePointsPerMetre) + 1;
constexpr int kGridLines = 2, kGridDim = 2 * kGridLines * kLinePoints;
/// the tire lines (SegwayController::updateLineScan): 16 points per tire along the arc its commanded velocity drives it on
constexpr int kTirePoints = 16, kTireAt = kObHead + kGridDim, kObDim = kTireAt + 2 * kTirePoints;
constexpr double kTireLookMin = 0.2, kTireLookMax = 1.0, kTireLookBack = 0.2, kTireLookTime = 0.8;
/// the estimator reads the first 16 proprioceptive entries and both scans of each history frame
constexpr int kEstHead = 16, kEstTail = kObDim - kObHead;
constexpr double kFallHoldTime = 1.0;
/// the command sliders: GAPS trains its goal speed up to track.max_speed 4.5 m/s, the goal law reverses up to 2 m/s and turns up to 2 rad/s
constexpr double kCommandVxMin = -2.0, kCommandVxMax = 4.5, kCommandWzMax = 2.0;
/// clipTorque's joint friction is Coulomb, smoothed over this speed
constexpr double kFrictionSmoothing = 0.1;
/// the stair terrains' steepest flight, and SLOPE's angle at level 1
constexpr double kStairMaxSlope = 35.0 * M_PI / 180.0;
/// STAIRS_DOWN treads are U(floor, floor + spread), the floor widening past 0.16 m where a riser would make the flight steeper than 35 deg
constexpr double kStairDownTreadSpread = 0.16;
inline double stairDownTreadFloor(double riser) { return std::max(riser / std::tan(kStairMaxSlope), 0.16); }

/// cfg.yaml's track block, which sizes GAPS and BOXES over the terrain level
struct Track {
  double gapMin = 0.0, gapMax = 0.0, boxMin = 0.0, boxMax = 0.0, pitDepthMin = 0.0, pitDepthMax = 0.0, pitDepthFullLevel = 1.0, pitFallDepth = 0.0;
};

/// An obstacle of the course whose size the page sets, over its terrain's training range from level 0 to level 1.
struct Obstacle {
  std::string name, quantity;
  double min, max;
};

/// BOXES and GAPS from the track block; the risers, curb and stones from RandomHeightMapGenerator's level -> size rules
std::vector<Obstacle> courseObstacles(const Track& t) {
  return {{"BOXES", "box height", t.boxMin, t.boxMax},
          {"GAPS", "gap width", t.gapMin, t.gapMax},
          {"STAIRS UP", "riser height", 0.02, 0.4},
          {"STAIRS DOWN", "riser height", 0.02, 0.4},
          {"TUK", "curb height", 0.02, 0.4},
          {"HOLES", "stone height", 0.05, 0.3}};
}

/// The mixed course along +x: BOXES, GAPS, stairs up and down, TUK curbs, HOLES stepping stones, a HEIGHT_MAP patch and a slope, with flat runs between.
struct Course {
  struct Box { double dx, dy, dz, x, y, z; };
  /// spawnX is where a robot that starts at this stretch stands, on the flat before it
  struct Stretch { std::string name, size; double x0, x1, spawnX; };
  int nx = 0, ny = 0;
  double x0 = 0.0, halfWidth = 0.0, pitX0 = 0.0, pitX1 = 0.0;
  /// row-major over y, then x, as raisim's height map takes it
  std::vector<double> h;
  std::vector<Box> boxes;
  std::vector<Stretch> stretches;

  double x1() const { return x0 + (nx - 1) * kGrid; }
  /// the stretch the robot is on, or the next one ahead of it on a flat run
  const Stretch& stretchAt(double x) const {
    for (const auto& s : stretches)
      if (x < s.x1) return s;
    return stretches.back();
  }
};

/// Each obstacle as its terrain builds it at the level that gives `sizes` (courseObstacles' order, metres); HEIGHT_MAP and SLOPE stay at level 1.
Course buildCourse(const std::vector<double>& sizes, const Track& track, unsigned seed = 0) {
  const auto obstacles = courseObstacles(track);
  RSFATAL_IF(sizes.size() != obstacles.size(), "the course takes " << obstacles.size() << " sizes, got " << sizes.size())
  for (size_t k = 0; k < sizes.size(); k++)
    RSFATAL_IF(!(sizes[k] >= obstacles[k].min - 1e-9 && sizes[k] <= obstacles[k].max + 1e-9), obstacles[k].name << ": a " << obstacles[k].quantity << " of "
                   << sizes[k] << " m is outside training's " << obstacles[k].min << " to " << obstacles[k].max << " m")
  constexpr double back = 3.0, halfWidth = 2.5, run = 3.0, wideRun = 8.0, endRun = 5.0, runUp = 3.0;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::normal_distribution<double> normal(0.0, 1.0);

  Course c;
  c.x0 = -back;
  c.halfWidth = halfWidth;
  struct Piece { double x0, x1, z0, slope; };
  struct Patch { double x0, x1; std::function<double(double, double)> z; };
  std::vector<Piece> profile;
  std::vector<Patch> patches;
  double x = run, lastFlat = 2.0 * run;
  const auto ramp = [&](double length, double z, double slope) {
    profile.push_back({x, x + length, z, slope});
    x += length;
  };
  /// a run between two obstacles; the next stretch's robot starts on it
  const auto flat = [&](double length, double z) {
    ramp(length, z, 0.0);
    lastFlat = length;
  };
  /// a thin plate buried in each vertical face, as the track and stair terrains do: the grid alone rounds the edge off
  const auto plate = [&](double at, double zFrom, double zTo) {
    const double rise = std::abs(zTo - zFrom), thickness = 0.03 + 0.02 * u(gen);
    c.boxes.push_back({thickness, 2.0 * halfWidth, rise, at, 0.0, std::max(zFrom, zTo) - rise / 2.0 + 1e-4});
  };
  char text[96];
  const auto stretch = [&](const char* name, double start) { c.stretches.push_back({name, text, start, x, start - std::min(runUp, lastFlat / 2.0)}); };

  /// BOXES: a 1.6 m top
  const double box = sizes[0];
  double start = x;
  plate(x, 0.0, box);
  ramp(1.6, box, 0.0);
  plate(x, box, 0.0);
  std::snprintf(text, sizeof(text), "box %.2f m", box);
  stretch("BOXES", start);
  flat(wideRun, 0.0);

  /// GAPS: the pit deepens with (level / pit_depth_full_level)^2
  const double gap = sizes[1], gapLevel = (gap - track.gapMin) / (track.gapMax - track.gapMin);
  const double deepening = std::min(1.0, gapLevel / track.pitDepthFullLevel);
  const double pitDepth = track.pitDepthMin + (track.pitDepthMax - track.pitDepthMin) * deepening * deepening;
  start = c.pitX0 = x;
  ramp(gap, -pitDepth, 0.0);
  c.pitX1 = x;
  std::snprintf(text, sizeof(text), "pit %.2f m wide, %.2f m deep", gap, pitDepth);
  stretch("GAPS", start);
  flat(wideRun, 0.0);

  /// stairs up: 5 RIGHT_STAIRS risers on treads from the middle of U(max(riser / tan 35 deg, 0.3), +0.2)
  const double riser = sizes[2], tread = std::max(riser / std::tan(kStairMaxSlope), 0.3) + 0.1;
  start = x;
  double z = 0.0;
  for (int k = 0; k < 5; k++) {
    plate(x, z, z + riser);
    z += riser;
    ramp(k < 4 ? tread : 0.0, z, 0.0);
  }
  std::snprintf(text, sizeof(text), "5 x riser %.1f cm, tread %.2f m", 100.0 * riser, tread);
  stretch("STAIRS UP", start);
  const double top = z;
  flat(run, top);

  /// stairs down: the drop split evenly into the fewest steps no higher than the asked riser, on the middle of STAIRS_DOWN's treads for that riser
  const int steps = std::max(1, int(std::ceil(top / sizes[3] - 1e-9)));
  const double downTread = stairDownTreadFloor(top / steps) + 0.5 * kStairDownTreadSpread;
  start = x;
  for (int k = 0; k < steps; k++) {
    plate(x, z, z - top / steps);
    z -= top / steps;
    ramp(k < steps - 1 ? downTread : 0.0, z, 0.0);
  }
  std::snprintf(text, sizeof(text), "%d x riser %.1f cm, tread %.2f m", steps, 100.0 * top / steps, downTread);
  stretch("STAIRS DOWN", start);
  flat(run, 0.0);

  /// TUK: three curbs 5-8 cm wide, 1.4-1.6 m apart, as boxes over a raised strip of the map
  const double curb = sizes[4];
  start = x;
  for (int k = 0; k < 3; k++) {
    const double width = 0.05 + 0.03 * u(gen), at = x + 0.5 + k * (1.4 + 0.2 * u(gen));
    patches.push_back({at - width / 2.0, at + width / 2.0, [curb](double, double) { return curb; }});
    c.boxes.push_back({width, 2.0 * halfWidth, curb, at, 0.0, curb / 2.0 + 1e-3});
  }
  ramp(0.5 + 2.0 * 1.6 + 0.5, 0.0, 0.0);
  std::snprintf(text, sizeof(text), "3 curbs %.1f cm", 100.0 * curb);
  stretch("TUK", start);
  flat(run, 0.0);

  /// HOLES: a stone lane per wheel, stones 0.3-0.6 m long across 0.4-0.7 m holes, each within the stone height of the ground and rolled up to 20 deg x level,
  /// over a floor 0.05 + 0.75 level^2 below the lowest stone
  const double stone = sizes[5], holeLevel = (stone - 0.05) / 0.25, holeDepth = 0.05 + 0.75 * holeLevel * holeLevel;
  const double rollMax = std::tan(20.0 * M_PI / 180.0 * holeLevel), holesLength = 5.0;
  struct Stone { double a, b, h, roll; };
  std::array<std::vector<Stone>, 2> lanes;
  /// a lane runs past the stretch, whose end cuts it as the spawn patch cuts the stones of HOLES
  for (auto& lane : lanes)
    for (double a = x + 0.4 + 0.3 * u(gen); a < x + holesLength;) {
      const double b = a + 0.3 + 0.3 * u(gen);
      lane.push_back({a, b, stone * (2.0 * u(gen) - 1.0), rollMax * (2.0 * u(gen) - 1.0)});
      a = b + 0.4 + 0.3 * u(gen);
    }
  patches.push_back({x, x + holesLength, [=](double px, double py) {
    const auto lane = [&](const std::vector<Stone>& stones) {
      for (const auto& s : stones)
        if (px >= s.a && px <= s.b) return s.h + s.roll * py;
      return -stone - holeDepth - rollMax * std::min(std::abs(py), 4.0);
    };
    /// the y > 0 lane is the first, as in the generator; the seam takes the lower side so no rail bridges a hole
    return py > kGrid / 2.0 ? lane(lanes[0]) : py < -kGrid / 2.0 ? lane(lanes[1]) : std::min(lane(lanes[0]), lane(lanes[1]));
  }});
  start = x;
  ramp(holesLength, 0.0, 0.0);
  std::snprintf(text, sizeof(text), "stones \xC2\xB1%.0f cm, holes %.2f m deep", 100.0 * stone, stone + holeDepth);
  stretch("HOLES", start);
  flat(run, 0.0);

  /// HEIGHT_MAP at level 1: 16 waves around 0.6 cycles/m eased in and out over 1 m, scaled to the 0.7 m peak to peak the training map spans
  const double bumpAmplitude = 0.5 * (0.2 + 1.2), bumpLength = 6.0, bumpX0 = x;
  struct Wave { double kx, ky, phase, weight; };
  std::vector<Wave> waves(16);
  for (auto& w : waves) {
    const double kx = normal(gen), ky = normal(gen), f = 0.6 * (0.5 + u(gen)) / std::hypot(kx, ky);
    w = {f * kx, f * ky, 2.0 * M_PI * u(gen), u(gen)};
  }
  const auto bumps = [=](double px, double py) {
    double field = 0.0;
    for (const auto& w : waves) field += w.weight * std::cos(2.0 * M_PI * (w.kx * (px - bumpX0) + w.ky * py) + w.phase);
    const double ease = std::clamp(std::min(px - bumpX0, bumpX0 + bumpLength - px), 0.0, 1.0), s = std::sin(0.5 * M_PI * ease);
    return field * s * s;
  };
  double low = 0.0, high = 0.0;
  for (int i = 0; i < 300; i++)
    for (int j = 0; j < 50; j++) {
      const double v = bumps(bumpX0 + bumpLength * i / 299.0, -1.0 + 2.0 * j / 49.0);
      low = std::min(low, v);
      high = std::max(high, v);
    }
  const double bumpScale = bumpAmplitude / (high - low);
  patches.push_back({bumpX0, bumpX0 + bumpLength, [=](double px, double py) { return bumpScale * bumps(px, py); }});
  start = x;
  ramp(bumpLength, 0.0, 0.0);
  std::snprintf(text, sizeof(text), "bumps %.2f m peak to peak (level 1)", bumpAmplitude);
  stretch("HEIGHT_MAP", start);
  flat(run, 0.0);

  /// SLOPE at level 1: up at 35 degrees to 1 m, a 2 m top, then down at the same angle
  const double slope = std::tan(kStairMaxSlope), rise = 1.0;
  start = x;
  ramp(rise / slope, 0.0, slope);
  ramp(2.0, rise, 0.0);
  ramp(rise / slope, rise, -slope);
  std::snprintf(text, sizeof(text), "%.0f deg to %.1f m (level 1)", kStairMaxSlope * 180.0 / M_PI, rise);
  stretch("SLOPE", start);
  flat(endRun, 0.0);

  c.nx = int(std::lround((x - c.x0) / kGrid)) + 1;
  c.ny = int(std::lround(2.0 * halfWidth / kGrid)) + 1;
  c.h.assign(size_t(c.nx) * c.ny, 0.0);
  std::vector<double> zx(c.nx, 0.0);
  for (int i = 0; i < c.nx; i++) {
    const double px = c.x0 + i * kGrid;
    for (const auto& p : profile)
      if (px >= p.x0 - 1e-9 && px < p.x1 - 1e-9) zx[i] = p.z0 + p.slope * (px - p.x0);
  }
  for (int j = 0; j < c.ny; j++) {
    const double py = -halfWidth + j * kGrid;
    for (int i = 0; i < c.nx; i++) {
      const double px = c.x0 + i * kGrid;
      double v = zx[i];
      for (const auto& p : patches)
        if (px >= p.x0 && px < p.x1) v += p.z(px, py);
      c.h[size_t(j) * c.nx + i] = v;
    }
  }
  return c;
}

/// LeakyReLU between the layers, or ELU for the scan encoder
struct Mlp {
  std::vector<Eigen::MatrixXd> W;
  std::vector<Eigen::VectorXd> b;
  bool elu = false;
  Eigen::VectorXd operator()(Eigen::VectorXd x) const {
    for (size_t i = 0; i < W.size(); i++) {
      x = W[i] * x + b[i];
      if (i + 1 == W.size()) break;
      if (elu) x = x.unaryExpr([](double v) { return v > 0.0 ? v : std::expm1(v); });
      else x = x.unaryExpr([](double v) { return v > 0.0 ? v : 0.01 * v; });
    }
    return x;
  }
};

/// One exported end-to-end checkpoint (policy file version 4): normalization, the frozen scan encoder, the actor that reads its latent, the estimator,
/// EM-MOR actuators at the URDF effort and training's bus band, the joint losses and the track block.
struct Policy {
  std::string name, label, checkpoint;
  double simDt = 0.0025, conDt = 0.01;
  int estDim = 0, estInputDim = 0, estFrames = 1, estStride = 1, latentDim = 0;
  Eigen::VectorXd obMean, obStd, bound, estInMean, estInStd, estOutMean, estOutStd;
  Mlp encoder, actor, estimator;
  double effort = 0.0, gearRatio = 0.0, torqueConstant = 0.0, terminalResistance = 0.0, busVoltageMin = 0.0, busVoltageMax = 0.0;
  double friction = 0.0, restitution = 0.0, restitutionThreshold = 0.0;
  /// per joint type (hip, knee, wheel): Coulomb friction [N m] and viscous damping [N m s/rad]
  std::array<double, 3> jointFriction{}, jointDamping{};
  Track track;

  int estDepth() const { return 1 + (estFrames - 1) * estStride; }
};

/// An actuator at a joint as training builds it (Environment::makeActuators): peak torque at the effort, on its bus band from busLow, where the demo runs, to busHigh
struct Motor {
  double torqueConstant, terminalResistance, peakTorque, gearRatio, busLow, busHigh;
  explicit Motor(const Policy& p)
      : torqueConstant(p.torqueConstant), terminalResistance(p.terminalResistance), peakTorque(p.effort / p.gearRatio), gearRatio(p.gearRatio),
        busLow(p.busVoltageMin), busHigh(p.busVoltageMax) {}
  /// field-oriented control reaches a line-to-line peak of the bus voltage, sqrt(3) x the (2/3) kt phase back-EMF
  double speedPerVolt() const { return 1.0 / (std::sqrt(3.0) * 2.0 / 3.0 * torqueConstant); }
  /// the line-to-line drop of the phase current over half the terminal resistance, per motor N·m
  double voltsPerTorque() const { return std::sqrt(3.0) * 0.5 * terminalResistance / torqueConstant; }
  double peakJointTorque() const { return peakTorque * gearRatio; }
  /// the EM-MOR at a joint: the bus voltage band of the motor equation cut by the peak torque
  bool inside(double jointSpeed, double jointTorque, double bus) const {
    const double torque = jointTorque / gearRatio, volts = jointSpeed * gearRatio / speedPerVolt() + torque * voltsPerTorque();
    return std::abs(torque) <= 1.01 * peakTorque && std::abs(volts) <= 1.01 * bus;
  }
  /// corners of the region in the joint's speed-torque plane
  std::array<std::pair<double, double>, 4> corners(double bus) const {
    const double k = speedPerVolt() / gearRatio, margin = peakTorque * voltsPerTorque(), t = peakJointTorque();
    return {{{k * (-bus - margin), t}, {k * (bus - margin), t}, {k * (bus + margin), -t}, {k * (-bus + margin), -t}}};
  }
};

Policy loadPolicy(const std::string& path) {
  std::ifstream in(path);
  RSFATAL_IF(!in, "cannot open " << path)
  auto expect = [&](const char* key) {
    std::string s;
    in >> s;
    RSFATAL_IF(s != key, path << ": expected " << key << ", got " << s)
  };
  auto readVec = [&](const char* key, int n) {
    expect(key);
    Eigen::VectorXd v(n);
    for (int i = 0; i < n; i++) in >> v[i];
    return v;
  };
  auto readMlp = [&]() {
    expect("layers");
    int layers;
    in >> layers;
    Mlp m;
    for (int l = 0; l < layers; l++) {
      expect("linear");
      int ni, no;
      in >> ni >> no;
      Eigen::MatrixXd W(no, ni);
      for (int r = 0; r < no; r++)
        for (int c = 0; c < ni; c++) in >> W(r, c);
      Eigen::VectorXd b(no);
      for (int r = 0; r < no; r++) in >> b[r];
      m.W.push_back(W);
      m.b.push_back(b);
    }
    return m;
  };
  Policy p;
  int version, obDim;
  expect("raiway_policy");
  in >> version;
  RSFATAL_IF(version != 4, path << ": policy file version " << version << ", not an end-to-end policy's version 4; export it with tools/export_e2e.py")
  expect("checkpoint");
  in >> p.checkpoint;
  expect("simulation_dt");
  in >> p.simDt;
  expect("control_dt");
  in >> p.conDt;
  expect("ob_dim");
  in >> obDim;
  RSFATAL_IF(obDim != kObDim, path << ": " << obDim << " observations, the body grid and tire lines make " << kObDim)
  expect("est_dim");
  in >> p.estDim;
  expect("effort");
  in >> p.effort;
  expect("actuator");
  in >> p.gearRatio >> p.torqueConstant >> p.terminalResistance >> p.busVoltageMin >> p.busVoltageMax;
  RSFATAL_IF(!(p.busVoltageMax >= p.busVoltageMin), path << ": bus_voltage_max " << p.busVoltageMax << " is below bus_voltage_min " << p.busVoltageMin)
  expect("material");
  in >> p.friction >> p.restitution >> p.restitutionThreshold;
  expect("joint_friction");
  for (double& f : p.jointFriction) in >> f;
  expect("joint_damping");
  for (double& d : p.jointDamping) in >> d;
  expect("track");
  Track& t = p.track;
  in >> t.gapMin >> t.gapMax >> t.boxMin >> t.boxMax >> t.pitDepthMin >> t.pitDepthMax >> t.pitDepthFullLevel >> t.pitFallDepth;
  p.obMean = readVec("ob_mean", kObDim);
  p.obStd = readVec("ob_std", kObDim);
  expect("action_bound");
  int bounds;
  in >> bounds;
  p.bound.resize(bounds);
  for (int i = 0; i < bounds; i++) in >> p.bound[i];
  expect("encoder");
  p.encoder = readMlp();
  p.encoder.elu = true;
  expect("actor");
  p.actor = readMlp();
  expect("estimator");
  in >> p.estInputDim;
  if (p.estInputDim) {
    expect("est_history");
    in >> p.estFrames >> p.estStride;
    RSFATAL_IF(p.estInputDim != p.estFrames * (kEstHead + kEstTail), path << ": the estimator reads " << p.estFrames << " frames of " << kEstHead + kEstTail)
    p.estInMean = readVec("est_in_mean", p.estInputDim);
    p.estInStd = readVec("est_in_std", p.estInputDim);
    p.estimator = readMlp();
    p.estOutMean = readVec("est_out_mean", p.estDim);
    p.estOutStd = readVec("est_out_std", p.estDim);
  }
  RSFATAL_IF(!in, path << ": truncated")
  RSFATAL_IF(p.encoder.W.front().cols() != kGridDim || p.encoder.W.back().rows() % 2,
             path << ": the encoder must read the " << kGridDim << "-point grid and end in a mean and a log variance")
  p.latentDim = int(p.encoder.W.back().rows()) / 2;
  RSFATAL_IF(p.actor.W.front().cols() != kObDim - kGridDim + p.latentDim + 2 + p.estDim, path << ": actor input width disagrees with the latent, the command and est_dim")
  return p;
}

/// Lines of policies.txt: "default<TAB>name" then "name<TAB>label" per exported policy.
std::vector<Policy> loadPolicies(const std::string& rsc) {
  std::ifstream in(rsc + "/policies.txt");
  RSFATAL_IF(!in, "cannot open " << rsc << "/policies.txt")
  std::vector<Policy> policies;
  std::string line, defaultName;
  while (std::getline(in, line)) {
    const auto tab = line.find('\t');
    if (tab == std::string::npos) continue;
    const std::string key = line.substr(0, tab), rest = line.substr(tab + 1);
    if (key == "default") { defaultName = rest; continue; }
    Policy p = loadPolicy(rsc + "/policies/" + key + "/policy.txt");
    p.name = key;
    p.label = rest;
    policies.push_back(std::move(p));
  }
  RSFATAL_IF(policies.empty(), "no policy listed in " << rsc << "/policies.txt")
  /// one course serves every policy, sized by the track block
  for (const Policy& p : policies) {
    const Track &a = policies.front().track, &b = p.track;
    RSFATAL_IF(a.gapMin != b.gapMin || a.gapMax != b.gapMax || a.boxMin != b.boxMin || a.boxMax != b.boxMax || a.pitDepthMin != b.pitDepthMin ||
                   a.pitDepthMax != b.pitDepthMax || a.pitDepthFullLevel != b.pitDepthFullLevel || a.pitFallDepth != b.pitFallDepth,
               p.name << " and " << policies.front().name << " trained on different track blocks, so they cannot share the course")
  }
  const auto it = std::find_if(policies.begin(), policies.end(), [&](const Policy& p) { return p.name == defaultName; });
  if (it != policies.end()) std::rotate(policies.begin(), it, it + 1);
  return policies;
}

/// why the last episode was reset
enum class EpisodeEnd { kFall, kLeftMap };

/// The robot, the course and the controller the training environment runs: observation, policy, PD torques, resets. The velocity command comes from outside.
class RaiwayDemo {
 public:
  /// lockWorld(true/false) brackets every change to the world's objects, for a server streaming it from another thread
  RaiwayDemo(const std::string& rsc, raisim::World& world, std::function<void(bool)> lockWorld = {})
      : world_(world), lockWorld_(std::move(lockWorld)), policies_(loadPolicies(rsc)) {
    /// raisim >= 2.17 sleeps quiet islands, which would freeze a robot standing still; training turns it off
    world_.setSleepingEnabled(false);
    /// the robot comes from raiway.rscene, so a server can send its meshes to a browser viewer
    robot_ = dynamic_cast<raisim::ArticulatedSystem*>(world_.getObject("/World/Raiway"));
    RSFATAL_IF(!robot_, "the world holds no /World/Raiway; build it from " << rsc << "/raiway.rscene")
    robot_->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);
    gcDim_ = int(robot_->getGeneralizedCoordinateDim());
    gvDim_ = int(robot_->getDOF());
    gc_.setZero(gcDim_);
    gv_.setZero(gvDim_);
    genForce_.setZero(gvDim_);
    lossForce_.setZero(gvDim_);
    urdfUpper_ = robot_->getActuationUpperLimits().e();
    urdfLower_ = robot_->getActuationLowerLimits().e();
    urdfVelocityLimits_ = robot_->getJointVelocityLimits();
    for (const char* name : {"Segway_L_WHEEL", "Segway_R_WHEEL", "Segway_L_SHANK", "Segway_R_SHANK"}) contactBodies_.push_back(robot_->getBodyIdx(name));
    footFrames_ = {robot_->getFrameIdxByName("L_WHEEL"), robot_->getFrameIdxByName("R_WHEEL")};
    nominalJoint_ << 0.8, -1.6, 0.0, 0.8, -1.6, 0.0;
    const double track = nominalTireTrack();
    RSFATAL_IF(!(track > 0.0), "the URDF's nominal tire track must be positive, got " << track)
    lineY_ = {0.5 * track, track / 6.0};
    actionStd_ << 0.4, 0.4, 4.0, 0.4, 0.4, 4.0;
    kp_ << 50.0, 50.0, 0.0, 50.0, 50.0, 0.0;
    kd_ << 0.5, 0.5, 4.0, 0.5, 0.5, 4.0;
    scanPoints_.assign(kGridDim + 2 * kTirePoints, Eigen::Vector3d::Zero());
    activate(policy());
    setRestitution(policy().restitution);
    setCourse(buildCourse(largestSizes(), policy().track));
  }

  const std::vector<Policy>& policies() const { return policies_; }
  const Policy& policy() const { return policies_[policyIndex_]; }
  /// every listed policy trained on one track block, so they share the course
  std::vector<Obstacle> obstacles() const { return courseObstacles(policy().track); }
  /// every obstacle at its terrain's level 1
  std::vector<double> largestSizes() const {
    std::vector<double> sizes;
    for (const auto& o : obstacles()) sizes.push_back(o.max);
    return sizes;
  }
  const Course& course() const { return course_; }
  const Eigen::Vector3d& command() const { return command_; }
  /// no material pair is defined, so every contact takes the default material, as training's does with its randomization off
  void setRestitution(double restitution) {
    world_.setDefaultMaterial(policy().friction, restitution, policy().restitutionThreshold);
    restitution_ = restitution;
  }
  double restitution() const { return restitution_; }
  raisim::ArticulatedSystem* robot() const { return robot_; }
  const raisim::HeightMap* heightMap() const { return heightMap_; }
  int substeps() const { return int(std::lround(policy().conDt / policy().simDt)); }
  const std::vector<Eigen::Vector3d>& scanPoints() const { return scanPoints_; }
  const Eigen::VectorXd& estimate() const { return estimate_; }
  /// the last control step's normalized observation, command and estimate, and its bounded action before the scaling to joint targets
  const Eigen::VectorXd& actorInput() const { return actorInput_; }
  const Eigen::VectorXd& action() const { return action_; }
  Eigen::Vector3d bodyLinVel() const { return baseRot_.transpose() * gv_.segment(0, 3); }
  Eigen::Vector3d bodyAngVel() const { return baseRot_.transpose() * gv_.segment(3, 3); }
  Eigen::VectorXd jointVelocity() const { return gv_.tail(kJoints); }
  /// the last substep's actuator torques as RaiSim applies them, clipped to the operating region
  Eigen::VectorXd jointTorque() const { return (robot_->getGeneralizedForce().e() - lossForce_).tail(kJoints); }
  /// the last substep's PD torques as the policy's targets ask for them, before the clip
  Eigen::VectorXd requestedJointTorque() const { return genForce_.tail(kJoints); }
  double torqueLimit() const { return robot_->getActuationUpperLimits().e().tail(kJoints).maxCoeff(); }
  /// the body grid's lines per side, outer first: under the nominal tire centre, then a third of the way in
  const std::array<double, kGridLines>& scanLineY() const { return lineY_; }

  void setPolicy(int index) {
    policyIndex_ = std::clamp(index, 0, int(policies_.size()) - 1);
    lock();
    activate(policy());
    unlock();
    setRestitution(restitution_);
    reset();
  }

  /// The height map with the plates of its vertical faces; the robot starts before stretch `first`.
  void setCourse(Course course, int first = 0) {
    lock();
    for (auto* obj : terrainObjects_) world_.removeObject(obj);
    terrainObjects_.clear();
    const double xSize = (course.nx - 1) * kGrid, ySize = (course.ny - 1) * kGrid;
    heightMap_ = world_.addHeightMap(course.nx, course.ny, xSize, ySize, course.x0 + xSize / 2.0, 0.0, course.h, "default", raisim::CollisionGroup(2),
                                     raisim::CollisionGroup(1));
    terrainObjects_.push_back(heightMap_);
    for (const auto& b : course.boxes) {
      auto* box = world_.addBox(b.dx, b.dy, b.dz, 1000.0, "default", raisim::CollisionGroup(3), raisim::CollisionGroup(1));
      box->setPosition(b.x, b.y, b.z);
      box->setBodyType(raisim::BodyType::STATIC);
      box->setAppearance("white");
      terrainObjects_.push_back(box);
    }
    course_ = std::move(course);
    unlock();
    setStart(first);
  }

  int start() const { return firstStretch_; }
  void setStart(int first) {
    firstStretch_ = std::clamp(first, 0, int(course_.stretches.size()) - 1);
    reset();
  }

  /// training's spawn: at rest in the nominal pose facing +x, the tires resting on the terrain
  void reset() {
    lock();
    Eigen::VectorXd gc = Eigen::VectorXd::Zero(gcDim_), gv = Eigen::VectorXd::Zero(gvDim_);
    gc[0] = course_.stretches[firstStretch_].spawnX;
    gc.segment(2, 5) << heightMap_->getHeight(gc[0], 0.0) + kBaseHeight, 1.0, 0.0, 0.0, 0.0;
    gc.tail(kJoints) = nominalJoint_;
    robot_->setState(gc, gv);
    gc[2] += rimClearanceShift();
    robot_->setState(gc, gv);
    robot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
    /// as Environment::reset does: the last episode's contact impulses must not seed this one's solver
    world_.resetContactSolverWarmStart();
    unlock();
    fallTime_ = -1.0;
    restart();
  }

  /// The controller starts afresh from the robot's state now, as SegwayController::reset does: its last actions are the joint state and its history is empty.
  void restart() {
    robot_->getState(gc_, gv_);
    const Eigen::VectorXd q = gc_.tail(kJoints), dq = gv_.tail(kJoints);
    prevAction_ << q[0], q[1], dq[2], q[3], q[4], dq[5];
    prevprevAction_ = prevAction_;
    posTarget_ << q[0], q[1], 0.0, q[3], q[4], 0.0;
    velTarget_ << 0.0, 0.0, dq[2], 0.0, 0.0, dq[5];
    historyInit_ = false;
    estimate_.setZero(policy().estDim);
    updateState();
  }

  /// One control step: observe, run the policy and set the PD targets the next substeps track. The command is held inside the sliders' range.
  void control(double vx, double wz) {
    const Policy& p = policy();
    vx = std::clamp(vx, kCommandVxMin, kCommandVxMax);
    wz = std::clamp(wz, -kCommandWzMax, kCommandWzMax);
    command_ << vx, 0.0, wz;
    updateState();
    const Eigen::VectorXd ob = observe();
    actorInput_.resize(kObDim + 2 + p.estDim);
    actorInput_.head(kObDim) = (ob - p.obMean).cwiseQuotient(p.obStd);
    actorInput_.segment(kObDim, 2) << vx, wz;
    if (p.estDim) {
      Eigen::VectorXd estInput(p.estInputDim);
      const int frame = kEstHead + kEstTail;
      for (int k = 0; k < p.estFrames; k++) {
        estInput.segment(k * frame, kEstHead) = history_.row(k * p.estStride).head(kEstHead);
        estInput.segment(k * frame + kEstHead, kEstTail) = history_.row(k * p.estStride).tail(kEstTail);
      }
      const Eigen::VectorXd est = p.estimator((estInput - p.estInMean).cwiseQuotient(p.estInStd));
      actorInput_.tail(p.estDim) = est;
      estimate_ = est.cwiseProduct(p.estOutStd) + p.estOutMean;
    }
    /// MLP_ActorScanVAE: the grid gives way to the posterior mean of the frozen encoder
    Eigen::VectorXd head(kObDim - kGridDim + p.latentDim + 2 + p.estDim);
    head << actorInput_.head(kObHead), p.encoder(actorInput_.segment(kObHead, kGridDim)).head(p.latentDim), actorInput_.tail(2 * kTirePoints + 2 + p.estDim);
    action_ = p.actor(head);
    if (p.bound.size()) action_ = p.bound.cwiseProduct((action_.cwiseQuotient(p.bound)).array().tanh().matrix());
    const Eigen::VectorXd scaled = action_.cwiseProduct(actionStd_) + nominalJoint_;
    posTarget_ << scaled[0], scaled[1], 0.0, scaled[3], scaled[4], 0.0;
    velTarget_ << 0.0, 0.0, scaled[2], 0.0, 0.0, scaled[5];
    prevprevAction_ = prevAction_;
    prevAction_ = scaled;
  }

  /// The PD torque goes to the actuators, which clip it to their operating region; the joint losses stay a generalized force, as in training.
  void applyPd() {
    const Policy& p = policy();
    robot_->getState(gc_, gv_);
    genForce_.tail(kJoints) = kp_.cwiseProduct(posTarget_ - gc_.tail(kJoints)) + kd_.cwiseProduct(velTarget_ - gv_.tail(kJoints));
    for (int j = 0; j < kJoints; j++) {
      const double speed = gv_[6 + j];
      lossForce_[6 + j] = -p.jointFriction[j % 3] * std::tanh(speed / kFrictionSmoothing) - p.jointDamping[j % 3] * speed;
    }
    robot_->setActuatorTorques(genForce_.tail(kJoints));
    robot_->setGeneralizedForce(lossForce_);
  }

  /// After a control step: resets a robot that fell (held a moment so the fall is visible) or left the map.
  bool checkEpisode() {
    updateState();
    const double t = world_.getWorldTime();
    if (fallTime_ < 0.0 && fallen()) {
      fallTime_ = t;
      std::cout << "fell at t " << t << " s, x " << gc_[0] << " m (" << course_.stretchAt(gc_[0]).name << "): " << fallReason() << std::endl;
    }
    const bool outside = gc_[0] < course_.x0 + 0.5 || gc_[0] > course_.x1() - 0.5 || std::abs(gc_[1]) > course_.halfWidth - 0.5;
    if (outside || (fallTime_ >= 0.0 && t - fallTime_ >= kFallHoldTime)) {
      lastEnd_ = fallTime_ >= 0.0 ? EpisodeEnd::kFall : EpisodeEnd::kLeftMap;
      if (lastEnd_ == EpisodeEnd::kLeftMap) std::cout << "left the map at t " << t << " s, x " << gc_[0] << " m, y " << gc_[1] << " m" << std::endl;
      reset();
      return true;
    }
    return false;
  }

  bool lastResetWasFall() const { return lastEnd_ == EpisodeEnd::kFall; }
  EpisodeEnd lastEpisodeEnd() const { return lastEnd_; }
  bool fallen() const { return !fallReason().empty(); }

  /// what training ends an episode on: a contact of a body other than the wheels and shanks, the tilt, or a wheel in the gap's pit; empty while the robot stands
  std::string fallReason() const {
    for (const auto& contact : robot_->getContacts()) {
      if (contact.skip()) continue;
      const size_t body = contact.getlocalBodyIndex();
      const bool allowed = std::find(contactBodies_.begin(), contactBodies_.end(), body) != contactBodies_.end();
      if (contact.isSelfCollision() || !allowed) return robot_->getBodyNames()[body] + (contact.isSelfCollision() ? " self-collision" : " contact");
    }
    if (robot_->getBaseOrientation().e()(2, 2) < 0.5) return "tilt";
    /// Environment::trackPitFall, with both edges of the pit at 0
    const double fallen = -policy().track.pitFallDepth;
    for (size_t frame : footFrames_) {
      raisim::Vec<3> axle;
      robot_->getFramePosition(frame, axle);
      const bool overPit = axle[0] >= course_.pitX0 && axle[0] < course_.pitX1;
      if (overPit && axle[2] - kWheelRadius < fallen && heightMap_->getHeight(axle[0], axle[1]) < fallen) return "wheel in the pit";
    }
    return "";
  }

 private:
  void lock() { if (lockWorld_) lockWorld_(true); }
  void unlock() { if (lockWorld_) lockWorld_(false); }

  Eigen::Vector3d tireCenter(int i) const {
    raisim::Vec<3> pos;
    raisim::Mat<3, 3> rot;
    robot_->getFramePosition(footFrames_[i], pos);
    robot_->getFrameOrientation(footFrames_[i], rot);
    return pos.e() + rot.e() * Eigen::Vector3d(0.0, i == 0 ? kTireOffset : -kTireOffset, 0.0);
  }

  /// Environment::nominalTireTrack: the tire centres' lateral distance in the URDF's standing pose
  double nominalTireTrack() {
    Eigen::VectorXd gc = Eigen::VectorXd::Zero(gcDim_);
    gc[3] = 1.0;
    gc.tail(kJoints) = nominalJoint_;
    lock();
    robot_->setState(gc, Eigen::VectorXd::Zero(gvDim_));
    unlock();
    return tireCenter(0)[1] - tireCenter(1)[1];
  }

  /// time step, history and EM-MOR actuators (Environment::makeActuators) at the effort of the policy about to run
  void activate(const Policy& p) {
    world_.setTimeStep(p.simDt);
    history_.setZero(p.estDepth(), kObDim);
    historyInit_ = false;
    Eigen::VectorXd upper = urdfUpper_, lower = urdfLower_;
    upper.tail(kJoints).setConstant(p.effort);
    lower.tail(kJoints).setConstant(-p.effort);
    robot_->setActuationLimits(upper, lower);
    /// FOC's line-to-line peak makes the DC-equivalent Kt 2/sqrt(3) times the phase-amplitude Kt
    raisim::DcMotorParameters motor;
    motor.torqueConstant = 2.0 / std::sqrt(3.0) * p.torqueConstant;
    motor.velocityConstant = 1.0 / motor.torqueConstant;
    motor.resistance = p.terminalResistance;
    /// training's test mode keeps the lowest bus voltage it draws episodes from
    motor.busVoltage = p.busVoltageMin;
    motor.peakTorque = p.effort / p.gearRatio;
    std::vector<raisim::ActuatorDefinition> actuators;
    const auto& joints = robot_->getMovableJointNames();
    for (size_t i = 1; i < joints.size(); i++) {
      raisim::ActuatorDefinition actuator;
      actuator.joint = joints[i];
      actuator.model = "ILM115x25";
      actuator.gearRatio = p.gearRatio;
      actuator.motor = motor;
      actuators.push_back(actuator);
    }
    robot_->setActuators(actuators);
    /// the region is where the motors' speed tops out, so the URDF's 25 rad/s limit would only clip it early
    raisim::VecDyn unlimited = urdfVelocityLimits_;
    unlimited.e().setConstant(std::numeric_limits<double>::infinity());
    robot_->setJointVelocityLimits(unlimited);
  }

  /// Walks the lower rim of both tires, as training does, so the robot starts resting on the terrain.
  double rimClearanceShift() const {
    double shift = -1e9;
    for (int i = 0; i < 2; i++) {
      const size_t body = contactBodies_[i];
      const double offset = i == 0 ? kTireOffset : -kTireOffset;
      raisim::Mat<3, 3> rot;
      raisim::Vec<3> pos;
      robot_->getBodyPose(body, rot, pos);
      const double phiDown = std::atan2(-rot[8], -rot[2]);
      for (int side = -1; side <= 1; side += 2) {
        for (int k = 0; k < 72; k++) {
          const double phi = phiDown + M_PI * (double(k) / 71 - 0.5);
          raisim::Vec<3> rimInBody{kWheelRadius * std::cos(phi), offset + side * kWheelHalfWidth, kWheelRadius * std::sin(phi)}, rimInWorld;
          robot_->getPosition(body, rimInBody, rimInWorld);
          shift = std::max(shift, heightMap_->getContactHeight(rimInWorld[0], rimInWorld[1]) - rimInWorld[2]);
        }
      }
    }
    return shift;
  }

  void updateState() {
    robot_->getState(gc_, gv_);
    baseRot_ = robot_->getBaseOrientation().e();
    controlX_ = Eigen::Vector3d(baseRot_(0, 0), baseRot_(1, 0), 0.0).normalized();
    controlY_ = Eigen::Vector3d::UnitZ().cross(controlX_);
  }

  Eigen::VectorXd observe() {
    Eigen::VectorXd ob(kObDim);
    ob.segment(0, 3) = baseRot_.row(2);
    ob.segment(3, 3) = bodyAngVel();
    ob.segment(6, 4) << gc_[7], gc_[8], gc_[10], gc_[11];
    ob.segment(10, kJoints) = gv_.tail(kJoints);
    ob.segment(16, kJoints) = prevAction_;
    ob.segment(22, kJoints) = prevprevAction_;
    gridScan(ob);
    tireLines(ob);
    if (!historyInit_) {
      history_.rowwise() = ob.transpose();
      historyInit_ = true;
    } else {
      for (int k = int(history_.rows()) - 1; k > 0; k--) history_.row(k) = history_.row(k - 1);
      history_.row(0) = ob.transpose();
    }
    return ob;
  }

  /// the horizontal heading square to the body's lateral axis, which stays put when the body pitches about the axle
  Eigen::Vector2d yawHeading() const { return Eigen::Vector2d(baseRot_(1, 1), -baseRot_(0, 1)).normalized(); }

  /// SegwayController::updateHeightScan without its noise: per point the base height over the terrain along gravity, clipped to ±2 m; the left side first, each side's outer line first.
  void gridScan(Eigen::VectorXd& ob) {
    const Eigen::Vector2d heading = yawHeading(), left(-heading[1], heading[0]);
    for (int side = 0; side < 2; side++)
      for (int line = 0; line < kGridLines; line++)
        for (int j = 0; j < kLinePoints; j++) {
          const double ahead = -kLineBack + (kLineBack + kLineFront) * j / (kLinePoints - 1);
          const Eigen::Vector2d at = gc_.head(2) + ahead * heading + (side == 0 ? 1.0 : -1.0) * lineY_[line] * left;
          const double z = heightMap_->getHeight(at[0], at[1]);
          const int cell = (side * kGridLines + line) * kLinePoints + j;
          ob[kObHead + cell] = std::clamp(gc_[2] - z, -kScanClip, kScanClip);
          scanPoints_[cell] = {at[0], at[1], z};
        }
  }

  /// SegwayController::updateLineScan without its noise: the terrain under each tire's arc as body-z offsets from the tire centre, clipped to ±2 m.
  void tireLines(Eigen::VectorXd& ob) {
    for (int i = 0; i < 2; i++) {
      const Eigen::Vector3d tire = tireCenter(i), lever = tire - gc_.head(3);
      const double rx = controlX_.dot(lever), ry = controlY_.dot(lever);
      /// the tire's commanded planar velocity v + w x r in the control frame
      const double vx = command_[0] - command_[2] * ry, vy = command_[1] + command_[2] * rx;
      const double speed = std::hypot(vx, vy), span = kTireLookMax - kTireLookMin;
      const double lookAhead = kTireLookMin + span * std::tanh(speed * kTireLookTime / span);
      Eigen::Vector2d along(1.0, 0.0), normal(0.0, 1.0);
      double curvature = 0.0;
      if (speed > 1e-4) {
        along << vx / speed, vy / speed;
        normal << -along[1], along[0];
        curvature = command_[2] / speed;
      }
      for (int j = 0; j < kTirePoints; j++) {
        const double s = -kTireLookBack + j * (kTireLookBack + lookAhead) / (kTirePoints - 1);
        const double a = std::abs(curvature) > 1e-4 ? std::sin(curvature * s) / curvature : s;
        const double w = std::abs(curvature) > 1e-4 ? (1.0 - std::cos(curvature * s)) / curvature : 0.0;
        const double ox = a * along[0] + w * normal[0], oy = a * along[1] + w * normal[1];
        Eigen::Vector3d point(tire[0] + ox * controlX_[0] + oy * controlY_[0], tire[1] + ox * controlX_[1] + oy * controlY_[1], 0.0);
        point[2] = heightMap_->getHeight(point[0], point[1]);
        scanPoints_[kGridDim + i * kTirePoints + j] = point;
        ob[kTireAt + i * kTirePoints + j] = std::clamp((baseRot_.transpose() * (tire - point))[2], -kScanClip, kScanClip);
      }
    }
  }

  raisim::World& world_;
  std::function<void(bool)> lockWorld_;
  std::vector<Policy> policies_;
  int policyIndex_ = 0, firstStretch_ = 0;
  raisim::ArticulatedSystem* robot_ = nullptr;
  raisim::HeightMap* heightMap_ = nullptr;
  Course course_;
  std::vector<raisim::Object*> terrainObjects_;
  int gcDim_ = 0, gvDim_ = 0;
  std::vector<size_t> contactBodies_;
  std::array<size_t, 2> footFrames_{};
  std::array<double, kGridLines> lineY_{};
  Eigen::VectorXd gc_, gv_, genForce_, lossForce_, urdfUpper_, urdfLower_, actorInput_, action_;
  raisim::VecDyn urdfVelocityLimits_;
  Eigen::Matrix<double, kJoints, 1> nominalJoint_, actionStd_, kp_, kd_, posTarget_, velTarget_, prevAction_, prevprevAction_;
  Eigen::Matrix3d baseRot_ = Eigen::Matrix3d::Identity();
  Eigen::Vector3d controlX_ = Eigen::Vector3d::UnitX(), controlY_ = Eigen::Vector3d::UnitY(), command_ = Eigen::Vector3d::Zero();
  std::vector<Eigen::Vector3d> scanPoints_;
  Eigen::MatrixXd history_;
  bool historyInit_ = false;
  Eigen::VectorXd estimate_;
  double fallTime_ = -1.0, restitution_ = 0.0;
  EpisodeEnd lastEnd_ = EpisodeEnd::kFall;
};

}  // namespace raiway
