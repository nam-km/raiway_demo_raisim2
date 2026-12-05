// What raiway_demo and the browser build share: the terrains, the exported policies and the controller
// that runs them on a RaiSim world as the training environment does.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "raisim/World.hpp"

namespace raiway {

constexpr double kGrid = 0.02, kX0 = -3.0, kX1 = 13.0, kY0 = -4.0, kY1 = 4.0;
constexpr int kNx = 801, kNy = 401;
constexpr double kStairMaxSlope = 35.0 * M_PI / 180.0, kSpawnHalfLength = 0.75, kHoleLaneWidth = 3.0;
constexpr double kWheelRadius = 0.254, kTireOffset = 0.09745, kWheelHalfWidth = 0.026, kBaseHeight = 0.814;
constexpr int kJoints = 6, kObHead = 28;
constexpr int kEstHead = 16, kEstTailStart = 28, kEstLen = 4, kEstStride = 2, kEstDepth = 1 + (kEstLen - 1) * kEstStride;
constexpr double kScanLookMin = 0.2, kScanFovMax = 1.0, kScanLookBack = 0.2, kScanLookTime = 0.8;
constexpr double kRingSpacingX = 0.2, kRingSpacingY = 0.1;
constexpr std::array<int, 4> kRings{1, 6, 11, 16};
constexpr double kFallHoldTime = 1.0;
/// cfg.yaml's restitution coeff_default, with its 0.1 m/s threshold
constexpr double kDefaultRestitution = 0.5;
const std::vector<std::string> kTerrainNames{"flat", "stairs", "steps", "holes", "hurdles"};
/// raiway_parkour_crawl's experts, one per obstacle kind, read from rsc/raiway/experts/<task>/policy.txt
const std::vector<std::string> kExpertTasks{"jumpup", "gap", "jumpdown", "crawl"};
/// the experts' scan (SegwayController.hpp): 4 lines x 53 points from 1 m behind to 3 m ahead of the base, along its yaw heading
constexpr int kLinePoints = 53, kScanLines = 4, kExpertScan = kLinePoints * kScanLines;
constexpr double kLineBack = 1.0, kLineFront = 3.0, kScanClip = 2.0;
/// a finished course restarts after this, and one whose goal is not reached in kCourseTimeout
constexpr double kCourseRestartTime = 2.0, kCourseTimeout = 10.0;
/// cfg.yaml's jump.pit_fall_depth: a wheel bottom this far below the lowest floor it may run on has fallen into a pit
constexpr double kPitFallDepth = 0.3;
/// the scenes start at training difficulty r = 0.4: a 0.4 m step up, a 0.69 m gap, a 0.4 m step down
constexpr double kSceneDifficulty = 0.4;

/// An expert's obstacle as its run's cfg.yaml course block sizes it at difficulty r, sizeAt0 + sizePerR r metres for r from 0 to ceiling_cap.
struct ObstacleKind {
  std::string task, quantity;
  double sizeAt0, sizePerR, ceilingCap;
  double size(double r) const { return sizeAt0 + sizePerR * r; }
  double minSize() const { return std::min(size(0.0), size(ceilingCap)); }
  double maxSize() const { return std::max(size(0.0), size(ceilingCap)); }
};
/// step_scale 1, width_min 0.05 + width_scale 1.6 r, clearance_max 1.3 - (1.3 - clearance_min 0.6) r; ceiling_cap 2 for the gap, 1 for the others
const std::vector<ObstacleKind> kObstacleKinds{{"jumpup", "box height", 0.0, 1.0, 1.0}, {"gap", "gap width", 0.05, 1.6, 2.0},
                                               {"jumpdown", "drop height", 0.0, 1.0, 1.0}, {"crawl", "slab clearance", 1.3, -0.7, 1.0}};
/// the experts a scene offers; crawl is left out for now
const std::vector<std::string> kSceneTasks{"jumpup", "gap", "jumpdown"};

const ObstacleKind& obstacleKind(const std::string& task) {
  const auto it = std::find_if(kObstacleKinds.begin(), kObstacleKinds.end(), [&](const ObstacleKind& k) { return k.task == task; });
  RSFATAL_IF(it == kObstacleKinds.end(), "no expert for a " << task << " obstacle")
  return *it;
}

double xAt(int i) { return kX0 + i * kGrid; }
double yAt(int j) { return kY0 + j * kGrid; }

/// Heights on the training grid plus the full-width boxes training buries in riser faces and hurdles.
struct Terrain {
  struct Box { double x, z, thickness, height; };
  std::vector<double> h = std::vector<double>(kNx * kNy, 0.0);
  std::vector<Box> boxes;
  double& at(int x, int y) { return h[y * kNx + x]; }
};

Terrain stairs(double level) {
  Terrain t;
  const double h = 0.02 + 0.28 * level;
  const double w = std::max(h / std::tan(kStairMaxSlope), 0.3) + 0.1;
  const int n = 8;
  const double downStart = kSpawnHalfLength + n * w + 2.0;
  for (int i = 0; i < kNx; i++) {
    const double x = xAt(i);
    double k = std::clamp(std::floor((x - kSpawnHalfLength) / w) + 1.0, 0.0, double(n));
    if (x >= downStart) k = std::clamp(n - std::floor((x - downStart) / w) - 1.0, 0.0, double(n));
    for (int j = 0; j < kNy; j++) t.at(i, j) = k * h;
  }
  for (int m = 0; m < n; m++) {
    t.boxes.push_back({kSpawnHalfLength + m * w, (m + 0.5) * h + 1e-4, 0.04, h});
    t.boxes.push_back({downStart + m * w, (n - m - 0.5) * h + 1e-4, 0.04, h});
  }
  return t;
}

Terrain steps(double level, unsigned seed) {
  Terrain t;
  const double maxHeight = 0.05 + 0.25 * level;
  const int cells = int(0.4 / kGrid) + 1;
  const int bx = (kNx + cells - 1) / cells, by = (kNy + cells - 1) / cells;
  std::mt19937 gen(seed + 11);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::vector<double> blocks(bx * by);
  for (auto& b : blocks) b = maxHeight * u(gen);
  for (int j = 0; j < kNy; j++)
    for (int i = 0; i < kNx; i++) t.at(i, j) = blocks[(j / cells) * bx + i / cells];
  return t;
}

Terrain holes(double level, unsigned seed) {
  Terrain t;
  const double depth = 0.05 + 0.75 * level * level;
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::array<std::vector<double>, 2> lanes;
  for (auto& lane : lanes) {
    lane.assign(kNx, -depth);
    double start = kX0 - 0.6 + 1.3 * u(gen);
    while (start < kX1) {
      const double end = start + 0.3 + 0.3 * u(gen);
      const double landing = -0.1 + 0.2 * u(gen);
      for (int i = 0; i < kNx; i++)
        if (xAt(i) >= start - 1e-9 && xAt(i) <= end + 1e-9) lane[i] = landing;
      start = end + 0.4 + 0.3 * u(gen);
    }
  }
  for (int j = 0; j < kNy; j++) {
    const double y = yAt(j);
    for (int i = 0; i < kNx; i++) {
      double v = y > 0 ? lanes[0][i] : lanes[1][i];
      if (std::abs(y) <= kGrid / 2 + 1e-9) v = std::min(lanes[0][i], lanes[1][i]);
      if (std::abs(y) > kHoleLaneWidth) v = -depth;
      if (std::abs(xAt(i)) <= kSpawnHalfLength && std::abs(y) <= kHoleLaneWidth) v = 0.0;
      t.at(i, j) = v;
    }
  }
  return t;
}

Terrain hurdles(double level) {
  Terrain t;
  const double height = 0.02 + 0.28 * level, thickness = 0.05, spacing = 1.5, start = 1.0;
  for (int i = 0; i < kNx; i++) {
    const double x = xAt(i);
    const double phase = std::fmod(x - start + thickness / 2, spacing);
    if (x >= start - thickness / 2 && phase < thickness)
      for (int j = 0; j < kNy; j++) t.at(i, j) = height;
  }
  for (double x = start; x < kX1; x += spacing) t.boxes.push_back({x, height / 2 + 0.001, thickness, height});
  return t;
}

Terrain makeTerrain(int type, double level) {
  switch (type) {
    case 1: return stairs(level);
    case 2: return steps(level, 0);
    case 3: return holes(level, 0);
    case 4: return hurdles(level);
    default: return Terrain();
  }
}

/// The experts' course: levels square to world x and as wide as the map, some with a slab above, read by the scan along x alone as in training.
struct Course {
  /// up to x1 from the previous level's x1; a slab hangs from slabBottom to slabTop when slabTop > slabBottom
  struct Level { double x1, top, slabBottom = 0.0, slabTop = 0.0; };
  /// a NaN goal is set ahead of farX by the expert's goal distance when the course is entered
  struct Obstacle { std::string task; double nearX, farX; Eigen::Vector2d goal{NAN, NAN}; };
  double x0 = kX0, startX = 0.0, halfWidth = kY1;
  std::vector<Level> levels;
  std::vector<Obstacle> obstacles;

  const Level& levelAt(double x) const {
    for (const auto& l : levels)
      if (x < l.x1) return l;
    return levels.back();
  }
  double topAt(double x) const { return levelAt(x).top; }
  double ceilingAt(double x) const {
    const Level& l = levelAt(x);
    return l.slabTop > l.slabBottom ? l.slabBottom : std::numeric_limits<double>::infinity();
  }
  double bottom() const {
    double z = levels.front().top;
    for (const auto& l : levels) z = std::min(z, l.top);
    return z;
  }
};

/// One expert's training course with no neighbouring level (Environment::placeCourse): near floor, the obstacle of `size` metres, far floor.
Course expertCourse(const std::string& task, double size) {
  const ObstacleKind& kind = obstacleKind(task);
  RSFATAL_IF(size < kind.minSize() - 1e-6 || size > kind.maxSize() + 1e-6, task << ": a " << kind.quantity << " of " << size << " m is outside training's "
                                                                               << kind.minSize() << " to " << kind.maxSize() << " m")
  /// the spawn distance is the middle of training's 0.5 to 2.5 m; the far floor holds the goal 1 m past the obstacle and the scan's 3 m beyond it
  const double spawnDistance = 1.5, behind = 3.0, farLength = 5.0, pitDepth = 1.5, slabTop = 3.0, slabLength = 1.25;
  Course c;
  c.x0 = c.startX - behind;
  const double nearX = c.startX + spawnDistance;
  double farX = nearX, farZ = 0.0;
  c.levels.push_back({nearX, 0.0});
  if (task == "jumpup") farZ = size;
  else if (task == "jumpdown") farZ = -size;
  else if (task == "gap") {
    farX += size;
    c.levels.push_back({farX, -pitDepth});
  } else {
    farX += slabLength;
    c.levels.push_back({farX, 0.0, size, slabTop});
  }
  c.levels.push_back({farX + farLength, farZ});
  c.obstacles.push_back({task, nearX, farX});
  return c;
}

struct Mlp {
  std::vector<Eigen::MatrixXd> W;
  std::vector<Eigen::VectorXd> b;
  Eigen::VectorXd operator()(Eigen::VectorXd x) const {
    for (size_t i = 0; i < W.size(); i++) {
      x = W[i] * x + b[i];
      if (i + 1 < W.size()) x = x.unaryExpr([](double v) { return v > 0.0 ? v : 0.01 * v; });
    }
    return x;
  }
};

/// One exported checkpoint: normalization, actor and the optional estimator, read from policy.txt.
struct Policy {
  std::string name, label, checkpoint;
  double simDt = 0.0025, conDt = 0.01;
  int obDim = 0, scanType = 0, scanN = 0, estDim = 0, estInputDim = 0;
  Eigen::VectorXd obMean, obStd, bound, estInMean, estInStd, estOutMean, estOutStd;
  Mlp actor, estimator;
  /// version 2, an expert: the goal command inside the observation, EM-MOR actuators at their own effort, and its task's limits
  int version = 1, estFrames = kEstLen, estStride = kEstStride;
  std::string task;
  double effort = 0.0, gearRatio = 0.0, torqueConstant = 0.0, terminalResistance = 0.0, busVoltage = 0.0;
  double friction = 0.8, restitution = kDefaultRestitution, restitutionThreshold = 0.1;
  double refHorizon = 1.0, yawGain = 1.0, maxYawRate = 1.0, arriveRadius = 0.2, arriveExitRadius = 0.35, goalAhead = 1.0, goalSpeed = 1.0;
  bool lieBack = false;
  double rollLimit = 0.0, uprightMin = 0.0;

  bool expert() const { return version == 2; }
  int estDepth() const { return 1 + (estFrames - 1) * estStride; }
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
  int version;
  expect("raiway_policy");
  in >> version;
  RSFATAL_IF(version != 1 && version != 2, path << ": unknown policy file version " << version)
  p.version = version;
  expect("checkpoint");
  in >> p.checkpoint;
  expect("simulation_dt");
  in >> p.simDt;
  expect("control_dt");
  in >> p.conDt;
  expect("ob_dim");
  in >> p.obDim;
  expect("scan_type");
  in >> p.scanType;
  expect("est_dim");
  in >> p.estDim;
  if (p.expert()) {
    RSFATAL_IF(p.scanType != 4 || p.obDim != kObHead + 2 * kExpertScan + 2, path << ": an expert reads the two-layer scan (type 4) and its goal command")
    expect("task");
    in >> p.task;
    expect("effort");
    in >> p.effort;
    expect("actuator");
    in >> p.gearRatio >> p.torqueConstant >> p.terminalResistance >> p.busVoltage;
    expect("material");
    in >> p.friction >> p.restitution >> p.restitutionThreshold;
    expect("goal");
    in >> p.refHorizon >> p.yawGain >> p.maxYawRate >> p.arriveRadius >> p.arriveExitRadius >> p.goalAhead >> p.goalSpeed;
    expect("lie_back");
    in >> p.lieBack >> p.rollLimit >> p.uprightMin;
  } else {
    p.scanN = (p.obDim - kObHead) / 2;
  }
  p.obMean = readVec("ob_mean", p.obDim);
  p.obStd = readVec("ob_std", p.obDim);
  expect("action_bound");
  int bounds;
  in >> bounds;
  p.bound.resize(bounds);
  for (int i = 0; i < bounds; i++) in >> p.bound[i];
  expect("actor");
  p.actor = readMlp();
  expect("estimator");
  in >> p.estInputDim;
  if (p.estInputDim && p.expert()) {
    expect("est_history");
    in >> p.estFrames >> p.estStride;
    RSFATAL_IF(p.estInputDim != p.estFrames * kObHead, path << ": an expert's estimator reads " << p.estFrames << " proprioceptive frames")
  }
  if (p.estInputDim) {
    p.estInMean = readVec("est_in_mean", p.estInputDim);
    p.estInStd = readVec("est_in_std", p.estInputDim);
    p.estimator = readMlp();
    p.estOutMean = readVec("est_out_mean", p.estDim);
    p.estOutStd = readVec("est_out_std", p.estDim);
  }
  RSFATAL_IF(!in, path << ": truncated")
  /// an expert's command is the observation's tail; the others take it after the observation
  RSFATAL_IF(p.actor.W.front().cols() != p.obDim + (p.expert() ? 0 : 2) + p.estDim, path << ": actor input width disagrees with ob_dim and est_dim")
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
  const auto it = std::find_if(policies.begin(), policies.end(), [&](const Policy& p) { return p.name == defaultName; });
  if (it != policies.end()) std::rotate(policies.begin(), it, it + 1);
  return policies;
}

std::vector<Policy> loadExperts(const std::string& rsc) {
  std::vector<Policy> experts;
  for (const auto& task : kExpertTasks) {
    Policy p = loadPolicy(rsc + "/experts/" + task + "/policy.txt");
    RSFATAL_IF(p.task != task || !p.expert(), rsc << "/experts/" << task << " holds no " << task << " expert")
    p.name = task;
    p.label = task + " expert, " + p.checkpoint;
    experts.push_back(std::move(p));
  }
  return experts;
}

/// why the last episode was reset
enum class EpisodeEnd { kFall, kLeftMap, kFinish, kTimeout };

/// The robot, its terrain and the controller the training environment runs: observation, policy, PD torques, resets.
/// On a terrain the chosen policy follows the velocity command; on the parkour course the expert of the obstacle ahead follows a goal past it.
class RaiwayDemo {
 public:
  /// lockWorld(true/false) brackets every change to the world's objects, for a server streaming it from another thread
  RaiwayDemo(const std::string& rsc, raisim::World& world, std::function<void(bool)> lockWorld = {})
      : world_(world), lockWorld_(std::move(lockWorld)), policies_(loadPolicies(rsc)), experts_(loadExperts(rsc)) {
    setRestitution(kDefaultRestitution);
    /// the robot comes from raiway.rscene, so a server can send its meshes to a browser viewer
    robot_ = dynamic_cast<raisim::ArticulatedSystem*>(world_.getObject("/World/Raiway"));
    RSFATAL_IF(!robot_, "the world holds no /World/Raiway; build it from " << rsc << "/raiway.rscene")
    robot_->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);
    gcDim_ = int(robot_->getGeneralizedCoordinateDim());
    gvDim_ = int(robot_->getDOF());
    gc_.setZero(gcDim_);
    gv_.setZero(gvDim_);
    genForce_.setZero(gvDim_);
    urdfUpper_ = robot_->getActuationUpperLimits().e();
    urdfLower_ = robot_->getActuationLowerLimits().e();
    urdfVelocityLimits_ = robot_->getJointVelocityLimits();
    sleeping_ = world_.isSleepingEnabled();
    for (const char* name : {"Segway_L_WHEEL", "Segway_R_WHEEL", "Segway_L_SHANK", "Segway_R_SHANK"})
      contactBodies_.push_back(robot_->getBodyIdx(name));
    footFrames_ = {robot_->getFrameIdxByName("L_WHEEL"), robot_->getFrameIdxByName("R_WHEEL")};
    nominalJoint_ << 0.8, -1.6, 0.0, 0.8, -1.6, 0.0;
    const double track = nominalTireTrack();
    RSFATAL_IF(!(track > 0.0), "the URDF's nominal tire track must be positive, got " << track)
    lineY_ = {0.5 * track, track / 6.0};
    actionStd_ << 0.4, 0.4, 4.0, 0.4, 0.4, 4.0;
    kp_ << 50.0, 50.0, 0.0, 50.0, 50.0, 0.0;
    kd_ << 0.5, 0.5, 4.0, 0.5, 0.5, 4.0;
    activate(policies_[0]);
    setTerrain(1, 1.0);
  }

  const std::vector<Policy>& policies() const { return policies_; }
  const Policy& policy() const { return course_ ? experts_[expertIndex_] : policies_[policyIndex_]; }
  bool onCourse() const { return course_.has_value(); }
  const Course& course() const { return *course_; }
  const Eigen::Vector2d& goal() const { return goal_; }
  const Eigen::Vector3d& command() const { return command_; }
  /// no material pair is defined, so every contact takes the default material, as training's does with its randomization off
  void setRestitution(double restitution) { world_.setDefaultMaterial(friction_, restitution, restitutionThreshold_); restitution_ = restitution; }
  double restitution() const { return restitution_; }
  raisim::ArticulatedSystem* robot() const { return robot_; }
  int substeps() const { return int(std::lround(policy().conDt / policy().simDt)); }
  const std::vector<Eigen::Vector3d>& scanPoints() const { return scanPoints_; }
  const Eigen::VectorXd& estimate() const { return estimate_; }
  /// the last control step's normalized actor input and its bounded action, before the scaling to joint targets
  const Eigen::VectorXd& actorInput() const { return actorInput_; }
  const Eigen::VectorXd& action() const { return action_; }
  Eigen::Vector3d bodyLinVel() const { return baseRot_.transpose() * gv_.segment(0, 3); }
  Eigen::Vector3d bodyAngVel() const { return baseRot_.transpose() * gv_.segment(3, 3); }
  Eigen::VectorXd jointVelocity() const { return gv_.tail(kJoints); }
  /// the last substep's torques as RaiSim applies them: clipped to the URDF effort limits, or for an expert to its actuators' region
  Eigen::VectorXd jointTorque() const {
    if (policy().expert()) return robot_->getGeneralizedForce().e().tail(kJoints);
    return genForce_.tail(kJoints).cwiseMax(robot_->getActuationLowerLimits().e().tail(kJoints))
        .cwiseMin(robot_->getActuationUpperLimits().e().tail(kJoints));
  }
  /// the last substep's PD torques as the policy's targets ask for them, before the effort clip
  Eigen::VectorXd requestedJointTorque() const { return genForce_.tail(kJoints); }
  double torqueLimit() const { return robot_->getActuationUpperLimits().e().tail(kJoints).maxCoeff(); }

  /// the wheel centres' midpoint, from which the experts' goal and progress are measured
  Eigen::Vector3d axleMidpoint() const { return 0.5 * (wheelCenter(0) + wheelCenter(1)); }

  /// the experts' scan lines per side, outer first: under the nominal tire centre, then a third of the way in
  const std::array<double, 2>& scanLineY() const { return lineY_; }

  /// the terrain's policy; on the course it applies once the course is left
  void setPolicy(int index) {
    policyIndex_ = std::clamp(index, 0, int(policies_.size()) - 1);
    if (course_) return;
    lock();
    activate(policy());
    unlock();
    if (heightMap_) reset();
  }

  void setTerrain(int type, double level) {
    terrainType_ = std::clamp(type, 0, int(kTerrainNames.size()) - 1);
    Terrain t = makeTerrain(terrainType_, level);
    lock();
    clearScene();
    const bool leavesCourse = course_.has_value();
    course_.reset();
    const bool plated = !t.boxes.empty();
    const double xSize = (kNx - 1) * kGrid, ySize = (kNy - 1) * kGrid;
    heightMap_ = plated ? world_.addHeightMap(kNx, kNy, xSize, ySize, kX0 + xSize / 2, kY0 + ySize / 2, t.h, "default",
                                              raisim::CollisionGroup(2), raisim::CollisionGroup(1))
                        : world_.addHeightMap(kNx, kNy, xSize, ySize, kX0 + xSize / 2, kY0 + ySize / 2, t.h);
    terrainObjects_.push_back(heightMap_);
    for (const auto& b : t.boxes) {
      auto* box = world_.addBox(b.thickness, ySize, b.height, 1000.0, "default", raisim::CollisionGroup(3), raisim::CollisionGroup(1));
      box->setPosition(b.x, kY0 + ySize / 2, b.z);
      box->setBodyType(raisim::BodyType::STATIC);
      box->setAppearance("white");
      terrainObjects_.push_back(box);
    }
    activate(policy());
    unlock();
    world_.setSleepingEnabled(sleeping_);
    if (leavesCourse) setMaterial(0.8, kDefaultRestitution, 0.1);
    reset();
  }

  /// Boxes as training's course is built from, a slab over the crawl's floor; the robot starts before obstacle `first`.
  void setCourse(Course course, int first = 0) {
    for (auto& o : course.obstacles) {
      RSFATAL_IF(std::find(kExpertTasks.begin(), kExpertTasks.end(), o.task) == kExpertTasks.end(), "no expert for a " << o.task << " obstacle")
      if (std::isnan(o.goal[0])) o.goal = {o.farX + expert(o.task).goalAhead, 0.0};
    }
    lock();
    clearScene();
    heightMap_ = nullptr;
    const double bottom = course.bottom(), width = 2.0 * course.halfWidth;
    terrainObjects_.push_back(world_.addGround(bottom));
    double x = course.x0;
    for (const auto& l : course.levels) {
      if (l.top > bottom + 1e-6) {
        auto* box = world_.addBox(l.x1 - x, width, l.top - bottom, 1.0);
        box->setPosition(0.5 * (x + l.x1), 0.0, 0.5 * (l.top + bottom));
        box->setBodyType(raisim::BodyType::STATIC);
        box->setAppearance(l.top > 1e-6 ? "0.62,0.48,0.32,1" : "0.6,0.6,0.6,1");
        terrainObjects_.push_back(box);
      }
      if (l.slabTop > l.slabBottom) {
        auto* slab = world_.addBox(l.x1 - x, width, l.slabTop - l.slabBottom, 1.0);
        slab->setPosition(0.5 * (x + l.x1), 0.0, 0.5 * (l.slabBottom + l.slabTop));
        slab->setBodyType(raisim::BodyType::STATIC);
        slab->setAppearance("0.55,0.45,0.35,1");
        terrainObjects_.push_back(slab);
        slabs_.push_back(slab->getIndexInWorld());
      }
      x = l.x1;
    }
    course_ = std::move(course);
    firstObstacle_ = std::clamp(first, 0, int(course_->obstacles.size()) - 1);
    unlock();
    /// raisim >= 2.17 sleeps quiet islands, which would freeze a robot standing at a goal; training turns it off
    world_.setSleepingEnabled(false);
    const Policy& e = experts_.front();
    setMaterial(e.friction, e.restitution, e.restitutionThreshold);
    reset();
  }

  void reset() {
    lock();
    Eigen::VectorXd gc = Eigen::VectorXd::Zero(gcDim_), gv = Eigen::VectorXd::Zero(gvDim_);
    if (course_) gc[0] = firstObstacle_ == 0 ? course_->startX : course_->obstacles[firstObstacle_ - 1].goal[0];
    gc.segment(2, 5) << groundHeight(gc[0], 0.0) + kBaseHeight, 1.0, 0.0, 0.0, 0.0;
    gc.tail(kJoints) = nominalJoint_;
    robot_->setState(gc, gv);
    gc[2] += rimClearanceShift();
    robot_->setState(gc, gv);
    robot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
    unlock();
    fallTime_ = finishTime_ = -1.0;
    episodeStart_ = world_.getWorldTime();
    if (course_) {
      startObstacle(firstObstacle_);
      return;
    }
    posTarget_ = nominalJoint_;
    velTarget_.setZero();
    prevAction_ << gc[7], gc[8], 0.0, gc[10], gc[11], 0.0;
    prevprevAction_ = prevAction_;
    historyInit_ = false;
    estimate_.setZero(policy().estDim);
    updateState();
  }

  /// An expert takes over obstacle k from the robot's state now, as training's relay spawns do: its last actions are the joint state and its history starts afresh.
  void startObstacle(int k) {
    obstacle_ = k;
    const auto& o = course_->obstacles[k];
    expertIndex_ = int(std::find(kExpertTasks.begin(), kExpertTasks.end(), o.task) - kExpertTasks.begin());
    lock();
    activate(policy());
    unlock();
    goal_ = o.goal;
    goalArrived_ = false;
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

  /// One control step: observe, run the policy and set the PD targets the next substeps track. An expert follows its goal and ignores vx and wz.
  void control(double vx, double wz) {
    const Policy& p = policy();
    updateState();
    if (p.expert()) updateGoalCommand();
    else command_ << vx, 0.0, wz;
    const Eigen::VectorXd ob = observe();
    const int commandDim = p.expert() ? 0 : 2;
    actorInput_.resize(p.obDim + commandDim + p.estDim);
    actorInput_.head(p.obDim) = (ob - p.obMean).cwiseQuotient(p.obStd);
    if (commandDim) actorInput_.segment(p.obDim, 2) << vx, wz;
    if (p.estDim) {
      Eigen::VectorXd estInput(p.estInputDim);
      const int head = p.expert() ? kObHead : kEstHead, tail = p.expert() ? 0 : p.obDim - kEstTailStart, frame = head + tail;
      for (int k = 0; k < p.estFrames; k++) {
        estInput.segment(k * frame, head) = history_.row(k * p.estStride).head(head);
        if (tail) estInput.segment(k * frame + head, tail) = history_.row(k * p.estStride).tail(tail);
      }
      const Eigen::VectorXd est = p.estimator((estInput - p.estInMean).cwiseQuotient(p.estInStd));
      actorInput_.tail(p.estDim) = est;
      estimate_ = est.cwiseProduct(p.estOutStd) + p.estOutMean;
    }
    action_ = p.actor(actorInput_);
    if (p.bound.size()) action_ = p.bound.cwiseProduct((action_.cwiseQuotient(p.bound)).array().tanh().matrix());
    const Eigen::VectorXd scaled = action_.cwiseProduct(actionStd_) + nominalJoint_;
    posTarget_ << scaled[0], scaled[1], 0.0, scaled[3], scaled[4], 0.0;
    velTarget_ << 0.0, 0.0, scaled[2], 0.0, 0.0, scaled[5];
    prevprevAction_ = prevAction_;
    prevAction_ = scaled;
  }

  /// An expert's PD torque goes to its actuators, which clip it to their operating region as training's do.
  void applyPd() {
    robot_->getState(gc_, gv_);
    genForce_.tail(kJoints) = kp_.cwiseProduct(posTarget_ - gc_.tail(kJoints)) + kd_.cwiseProduct(velTarget_ - gv_.tail(kJoints));
    if (policy().expert()) {
      robot_->setActuatorTorques(genForce_.tail(kJoints));
      robot_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
    } else {
      robot_->setGeneralizedForce(genForce_);
    }
  }

  /// After a control step: hands the course on to the next expert, and resets a robot that fell (held a moment so the fall is visible), left the map, finished the course or did not in kCourseTimeout.
  bool checkEpisode() {
    updateState();
    const double t = world_.getWorldTime();
    if (fallTime_ < 0.0 && fallen()) {
      fallTime_ = t;
      std::cout << "fell at t " << t << " s, x " << gc_[0] << " m: " << fallReason() << (course_ ? " (" + policy().task + " expert)" : "") << std::endl;
    }
    if (course_ && fallTime_ < 0.0) passObstacles(t);
    bool outside = gc_[0] < kX0 + 0.5 || gc_[0] > kX1 - 0.5 || std::abs(gc_[1]) > kY1 - 0.5;
    if (course_) outside = gc_[0] < course_->x0 + 0.5 || gc_[0] > course_->levels.back().x1 - 0.5 || std::abs(gc_[1]) > course_->halfWidth - 0.5;
    const bool finished = finishTime_ >= 0.0 && t - finishTime_ >= kCourseRestartTime;
    const bool timedOut = course_ && fallTime_ < 0.0 && finishTime_ < 0.0 && t - episodeStart_ >= kCourseTimeout;
    if (outside || finished || timedOut || (fallTime_ >= 0.0 && t - fallTime_ >= kFallHoldTime)) {
      lastEnd_ = fallTime_ >= 0.0 ? EpisodeEnd::kFall : finished ? EpisodeEnd::kFinish : outside ? EpisodeEnd::kLeftMap : EpisodeEnd::kTimeout;
      if (lastEnd_ == EpisodeEnd::kLeftMap) std::cout << "left the map at t " << t << " s, x " << gc_[0] << " m, y " << gc_[1] << " m" << std::endl;
      if (lastEnd_ == EpisodeEnd::kTimeout) std::cout << "no goal within " << kCourseTimeout << " s, at x " << axleMid_[0] << " m" << std::endl;
      reset();
      return true;
    }
    return false;
  }

  bool lastResetWasFall() const { return lastEnd_ == EpisodeEnd::kFall; }
  EpisodeEnd lastEpisodeEnd() const { return lastEnd_; }

  /// On the course a wheel is the only body that may touch the floor, and a slab may be grazed, as in training; elsewhere shanks may touch too.
  bool fallen() const { return !fallReason().empty(); }

  /// what ended the run: a body's contact, a wheel in a pit, or the tilt; empty while the robot stands
  std::string fallReason() const {
    for (const auto& contact : robot_->getContacts()) {
      if (course_ && contact.skip()) continue;
      const size_t body = contact.getlocalBodyIndex();
      const auto allowedEnd = course_ ? contactBodies_.begin() + 2 : contactBodies_.end();
      const bool allowed = std::find(contactBodies_.begin(), allowedEnd, body) != allowedEnd;
      const bool slab = std::find(slabs_.begin(), slabs_.end(), contact.getPairObjectIndex()) != slabs_.end();
      if (contact.isSelfCollision() || (!allowed && !(course_ && slab))) return robot_->getBodyNames()[body] + (contact.isSelfCollision() ? " self-collision" : " contact");
    }
    if (course_) {
      /// SegwayController's pit fall: past the obstacle the floor is the landing, before it the lower of the landing and the near floor
      const auto& o = course_->obstacles[obstacle_];
      const double nearZ = course_->topAt(o.nearX - 1e-6), farZ = course_->topAt(o.farX + 1e-6);
      for (int i = 0; i < 2; i++) {
        const Eigen::Vector3d bottom = wheelBottom(i);
        if (bottom[2] < (bottom[0] >= o.farX ? farZ : std::min(nearZ, farZ)) - kPitFallDepth) return "wheel in the pit";
      }
    }
    if (course_ && policy().lieBack) return std::abs(baseRot_(2, 1)) > std::sin(policy().rollLimit) ? "roll" : "";
    return baseRot_(2, 2) < 0.5 ? "tilt" : "";
  }

 private:
  Eigen::Vector3d wheelCenter(int i) const {
    raisim::Mat<3, 3> rot;
    raisim::Vec<3> pos;
    robot_->getBodyPose(contactBodies_[i], rot, pos);
    return pos.e() + rot.e().col(1) * (i == 0 ? kTireOffset : -kTireOffset);
  }

  /// SegwayController's wheel bottom: the tire's lowest point, the rim below the centre in the wheel plane less the half width a camber lowers
  Eigen::Vector3d wheelBottom(int i) const {
    raisim::Mat<3, 3> rot;
    raisim::Vec<3> pos;
    robot_->getBodyPose(contactBodies_[i], rot, pos);
    const Eigen::Vector3d axle = rot.e().col(1);
    Eigen::Vector3d bottom = wheelCenter(i) + kWheelRadius * (-Eigen::Vector3d::UnitZ() + axle * axle[2]).normalized();
    bottom[2] -= kWheelHalfWidth * std::abs(axle[2]);
    return bottom;
  }

  /// Environment::nominalTireTrack: the tire centres' lateral distance in the URDF's standing pose
  double nominalTireTrack() {
    Eigen::VectorXd gc = Eigen::VectorXd::Zero(gcDim_);
    gc[3] = 1.0;
    gc.tail(kJoints) = nominalJoint_;
    lock();
    robot_->setState(gc, Eigen::VectorXd::Zero(gvDim_));
    unlock();
    return wheelCenter(0)[1] - wheelCenter(1)[1];
  }

  void lock() { if (lockWorld_) lockWorld_(true); }
  void unlock() { if (lockWorld_) lockWorld_(false); }

  const Policy& expert(const std::string& task) const {
    return experts_[std::find(kExpertTasks.begin(), kExpertTasks.end(), task) - kExpertTasks.begin()];
  }

  void setMaterial(double friction, double restitution, double threshold) {
    friction_ = friction;
    restitutionThreshold_ = threshold;
    setRestitution(restitution);
  }

  void clearScene() {
    for (auto* obj : terrainObjects_) world_.removeObject(obj);
    terrainObjects_.clear();
    slabs_.clear();
  }

  /// time step, buffers and actuators of the policy about to run; an expert drives EM-MOR actuators at its effort, the others the URDF's clip
  void activate(const Policy& p) {
    world_.setTimeStep(p.simDt);
    scan_.assign(2, std::vector<double>(p.scanN, 0.0));
    scanPoints_.assign(p.expert() ? 2 * kExpertScan : 2 * p.scanN, Eigen::Vector3d::Zero());
    history_.setZero(p.estDepth(), p.obDim);
    historyInit_ = false;
    if (!p.expert()) {
      robot_->setActuators({});
      robot_->setActuationLimits(urdfUpper_, urdfLower_);
      robot_->setJointVelocityLimits(urdfVelocityLimits_);
      return;
    }
    Eigen::VectorXd upper = urdfUpper_, lower = urdfLower_;
    upper.tail(kJoints).setConstant(p.effort);
    lower.tail(kJoints).setConstant(-p.effort);
    robot_->setActuationLimits(upper, lower);
    /// Environment::makeActuators: FOC's line-to-line peak makes the DC-equivalent Kt 2/sqrt(3) times the phase-amplitude Kt
    raisim::DcMotorParameters motor;
    motor.torqueConstant = 2.0 / std::sqrt(3.0) * p.torqueConstant;
    motor.velocityConstant = 1.0 / motor.torqueConstant;
    motor.resistance = p.terminalResistance;
    motor.busVoltage = p.busVoltage;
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

  double groundHeight(double x, double y) const { return course_ ? course_->topAt(x) : heightMap_->getContactHeight(x, y); }

  /// raiway_parkour_e2e's goal law (SegwayController::updateCommand): speed toward the goal, slowing over the reference horizon to a stop inside the arrive radius, and a yaw rate that turns the nearer end of the body to it
  void updateGoalCommand() {
    const Policy& p = policy();
    const Eigen::Vector2d local = goalInYawFrame();
    const double dist = local.norm();
    goalArrived_ = goalArrived_ ? dist <= p.arriveExitRadius : dist < p.arriveRadius;
    if (goalArrived_) {
      command_.setZero();
      return;
    }
    const double speed = std::min(p.goalSpeed, dist / p.refHorizon);
    double bearing = std::atan2(local[1], local[0]);
    if (std::abs(bearing) > 0.5 * M_PI) bearing -= std::copysign(M_PI, bearing);
    command_ << speed * local[0] / dist, 0.0, std::clamp(p.yawGain * bearing, -p.maxYawRate, p.maxYawRate);
  }

  /// the horizontal heading square to the body's lateral axis, which stays level when the base lies back past 90 degrees
  Eigen::Vector2d yawHeading() const { return Eigen::Vector2d(baseRot_(1, 1), -baseRot_(0, 1)).normalized(); }

  Eigen::Vector2d goalInYawFrame() const {
    const Eigen::Vector2d heading = yawHeading(), toGoal = goal_ - axleMid_.head(2);
    return {heading.dot(toGoal), heading[0] * toGoal[1] - heading[1] * toGoal[0]};
  }

  bool wheelsOnGround() const {
    std::array<bool, 2> touching{false, false};
    for (const auto& contact : robot_->getContacts())
      for (int i = 0; i < 2; i++) touching[i] = touching[i] || (!contact.isSelfCollision() && contact.getlocalBodyIndex() == contactBodies_[i]);
    return touching[0] && touching[1];
  }

  /// The expert hands over once its goal is reached with both wheels down and the robot standing (a lying-back expert must be upright again); the last goal finishes the course.
  void passObstacles(double t) {
    const Policy& p = policy();
    const bool upright = !p.lieBack || baseRot_(2, 2) > p.uprightMin;
    if (finishTime_ >= 0.0 || axleMid_[0] < goal_[0] - p.arriveRadius || !upright || !wheelsOnGround()) return;
    std::cout << "passed the " << p.task << " obstacle at t " << t << " s, axle at x " << axleMid_[0] << " m, z " << axleMid_[2] << " m" << std::endl;
    if (obstacle_ + 1 < int(course_->obstacles.size())) startObstacle(obstacle_ + 1);
    else {
      finishTime_ = t;
      std::cout << "course finished at t " << t << " s" << std::endl;
    }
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
          shift = std::max(shift, groundHeight(rimInWorld[0], rimInWorld[1]) - rimInWorld[2]);
        }
      }
    }
    return shift;
  }

  void updateState() {
    robot_->getState(gc_, gv_);
    baseRot_ = robot_->getBaseOrientation().e();
    for (int i = 0; i < 2; i++) {
      raisim::Vec<3> pos;
      raisim::Mat<3, 3> rot;
      robot_->getFramePosition(footFrames_[i], pos);
      robot_->getFrameOrientation(footFrames_[i], rot);
      tireCenter_[i] = pos.e() + rot.e() * Eigen::Vector3d(0.0, i == 0 ? kTireOffset : -kTireOffset, 0.0);
    }
    controlX_ = Eigen::Vector3d(baseRot_(0, 0), baseRot_(1, 0), 0.0).normalized();
    controlY_ = Eigen::Vector3d::UnitZ().cross(controlX_);
    axleMid_ = axleMidpoint();
  }

  Eigen::VectorXd observe() {
    const Policy& p = policy();
    Eigen::VectorXd ob(p.obDim);
    ob.segment(0, 3) = baseRot_.row(2);
    ob.segment(3, 3) = bodyAngVel();
    ob.segment(6, 4) << gc_[7], gc_[8], gc_[10], gc_[11];
    ob.segment(10, kJoints) = gv_.tail(kJoints);
    ob.segment(16, kJoints) = prevAction_;
    ob.segment(22, kJoints) = prevprevAction_;
    if (p.expert()) {
      voxelScan(ob);
      ob.tail(2) << command_[0], command_[2];
    } else {
      heightScan();
      for (int i = 0; i < 2; i++)
        for (int j = 0; j < p.scanN; j++) ob[kObHead + i * p.scanN + j] = scan_[i][j];
    }
    if (!historyInit_) {
      history_.rowwise() = ob.transpose();
      historyInit_ = true;
    } else {
      for (int k = int(history_.rows()) - 1; k > 0; k--) history_.row(k) = history_.row(k - 1);
      history_.row(0) = ob.transpose();
    }
    return ob;
  }

  /// SegwayController::updateHeightScan without its noise: per point the base height over the floor along gravity, clipped to ±2 m, and the clearance to a ceiling above it, 2 m where open; the left side first, each side's outer line first.
  void voxelScan(Eigen::VectorXd& ob) {
    const Eigen::Vector2d heading = yawHeading(), left(-heading[1], heading[0]);
    for (int side = 0; side < 2; side++)
      for (size_t line = 0; line < lineY_.size(); line++)
        for (int j = 0; j < kLinePoints; j++) {
          const double ahead = -kLineBack + (kLineBack + kLineFront) * j / (kLinePoints - 1);
          const Eigen::Vector2d at = gc_.head(2) + ahead * heading + (side == 0 ? 1.0 : -1.0) * lineY_[line] * left;
          const double floor = course_->topAt(at[0]), clearance = std::min(course_->ceilingAt(at[0]) - floor, kScanClip);
          const int cell = side * kLinePoints * int(lineY_.size()) + int(line) * kLinePoints + j;
          ob[kObHead + cell] = std::clamp(gc_[2] - floor, -kScanClip, kScanClip);
          ob[kObHead + kExpertScan + cell] = clearance;
          scanPoints_[cell] = {at[0], at[1], floor};
          scanPoints_[kExpertScan + cell] = {at[0], at[1], clearance < kScanClip ? floor + clearance : floor};
        }
  }

  /// Terrain height under each tire's scan points, as body-z offsets from the tire center, clamped to ±2 m.
  void heightScan() {
    const Policy& p = policy();
    for (int i = 0; i < 2; i++) {
      const Eigen::Vector3d& tire = tireCenter_[i];
      std::vector<std::pair<double, double>> offsets;
      if (p.scanType == 3) {
        for (size_t k = 0; k < kRings.size(); k++)
          for (int j = 0; j < kRings[k]; j++) {
            const double a = 2.0 * M_PI * j / kRings[k];
            offsets.emplace_back(kRingSpacingX * k * std::cos(a), kRingSpacingY * k * std::sin(a));
          }
      } else {
        const Eigen::Vector3d r = tire - gc_.head(3);
        const double rx = controlX_.dot(r), ry = controlY_.dot(r);
        const double vix = command_[0] - command_[2] * ry, viy = command_[1] + command_[2] * rx;
        const double speed = std::hypot(vix, viy), span = kScanFovMax - kScanLookMin;
        const double L = kScanLookMin + span * std::tanh(speed * kScanLookTime / span);
        Eigen::Vector2d t(1.0, 0.0), n(0.0, 1.0);
        double kappa = 0.0;
        if (speed > 1e-4) {
          t << vix / speed, viy / speed;
          n << -t[1], t[0];
          kappa = command_[2] / speed;
        }
        for (int j = 0; j < p.scanN; j++) {
          const double s = p.scanN > 1 ? -kScanLookBack + j * (kScanLookBack + L) / (p.scanN - 1) : 0.0;
          double u = s, w = 0.0;
          if (std::abs(kappa) > 1e-4) {
            u = std::sin(kappa * s) / kappa;
            w = (1.0 - std::cos(kappa * s)) / kappa;
          }
          offsets.emplace_back(u * t[0] + w * n[0], u * t[1] + w * n[1]);
        }
      }
      for (int j = 0; j < p.scanN; j++) {
        const auto [ox, oy] = offsets[j];
        Eigen::Vector3d point(tire[0] + ox * controlX_[0] + oy * controlY_[0], tire[1] + ox * controlX_[1] + oy * controlY_[1], 0.0);
        point[2] = heightMap_->getHeight(point[0], point[1]);
        scanPoints_[i * p.scanN + j] = point;
        scan_[i][j] = std::clamp((baseRot_.transpose() * (tire - point))[2], -2.0, 2.0);
      }
    }
  }

  raisim::World& world_;
  std::function<void(bool)> lockWorld_;
  std::vector<Policy> policies_, experts_;
  int policyIndex_ = 0, terrainType_ = 1, expertIndex_ = 0, obstacle_ = 0, firstObstacle_ = 0;
  raisim::ArticulatedSystem* robot_ = nullptr;
  raisim::HeightMap* heightMap_ = nullptr;
  std::optional<Course> course_;
  std::vector<raisim::Object*> terrainObjects_;
  std::vector<size_t> slabs_;
  int gcDim_ = 0, gvDim_ = 0;
  std::vector<size_t> contactBodies_;
  std::array<size_t, 2> footFrames_{};
  std::array<double, 2> lineY_{};
  Eigen::VectorXd gc_, gv_, genForce_, urdfUpper_, urdfLower_, actorInput_, action_;
  raisim::VecDyn urdfVelocityLimits_;
  bool sleeping_ = true;
  Eigen::Matrix<double, kJoints, 1> nominalJoint_, actionStd_, kp_, kd_, posTarget_, velTarget_, prevAction_, prevprevAction_;
  Eigen::Matrix3d baseRot_ = Eigen::Matrix3d::Identity();
  std::array<Eigen::Vector3d, 2> tireCenter_{};
  Eigen::Vector3d controlX_ = Eigen::Vector3d::UnitX(), controlY_ = Eigen::Vector3d::UnitY(), command_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d axleMid_ = Eigen::Vector3d::Zero();
  Eigen::Vector2d goal_ = Eigen::Vector2d::Zero();
  bool goalArrived_ = false;
  std::vector<std::vector<double>> scan_;
  std::vector<Eigen::Vector3d> scanPoints_;
  Eigen::MatrixXd history_;
  bool historyInit_ = false;
  Eigen::VectorXd estimate_;
  double fallTime_ = -1.0, finishTime_ = -1.0;
  double friction_ = 0.8, restitution_ = kDefaultRestitution, restitutionThreshold_ = 0.1;
  double episodeStart_ = 0.0;
  EpisodeEnd lastEnd_ = EpisodeEnd::kFall;
};

}  // namespace raiway
