// What raiway_demo, the browser page and the checks share: the exported UMV policy and the training environment it races in.
// The environment is raisimGymForSegway's own raiway_umv code (src/training, copied from the policy's run folder) in its test mode.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "training/envs/raiway_controller/Environment.hpp"

namespace raiway {

using Env = raisim::ENVIRONMENT;
using Terrain = raisim::RandomHeightMapGenerator;
using Controller = raisim::RaiboController;

constexpr int kJoints = Controller::nJoints_;
/// VectorizedEnvironment's normalizer: (ob - mean) / sqrt(var + epsilon)
constexpr double kObEpsilon = 1e-8;

/// ppo.py's mlp(): ELU between the linear layers
struct Mlp {
  std::vector<Eigen::MatrixXd> W;
  std::vector<Eigen::VectorXd> b;
  Eigen::VectorXd operator()(Eigen::VectorXd x) const {
    for (size_t i = 0; i < W.size(); i++) {
      x = W[i] * x + b[i];
      if (i + 1 < W.size()) x = x.unaryExpr([](double v) { return v > 0.0 ? v : std::expm1(v); });
    }
    return x;
  }
};

/// A checkpoint as tools/export_umv.py writes it (version 6): the observation normalizer, the actor and the unit its output is scaled by before tanh.
struct Policy {
  std::string checkpoint, label;
  Eigen::VectorXd obMean, obVar, actionUnit;
  Mlp actor;
  /// ppo.py's act_inference(): the mean action, squashed into [-1, 1]
  Eigen::VectorXd act(const Eigen::VectorXd& normalizedOb) const { return actor(normalizedOb).cwiseProduct(actionUnit).array().tanh(); }
};

Policy loadPolicy(const std::string& dir) {
  const std::string path = dir + "/policy.txt";
  std::ifstream in(path);
  RSFATAL_IF(!in, "cannot open " << path)
  const auto expect = [&](const char* key) {
    std::string s;
    in >> s;
    RSFATAL_IF(s != key, path << ": expected " << key << ", got " << s)
  };
  Policy p;
  int version, layers;
  expect("raiway_policy");
  in >> version;
  RSFATAL_IF(version != 6, path << ": policy file version " << version << ", not a tanh-squashed UMV policy's version 6; export it with tools/export_umv.py")
  expect("checkpoint");
  in >> p.checkpoint;
  expect("label");
  in >> std::ws;
  std::getline(in, p.label);
  expect("layers");
  in >> layers;
  std::vector<int> widths(layers + 1);
  for (int& w : widths) in >> w;
  RSFATAL_IF(!in || layers < 1, path << ": truncated")
  RSFATAL_IF(widths.front() != Env::getObDim() || widths.back() != Env::getActionDim(),
             path << ": the actor maps " << widths.front() << " to " << widths.back() << ", the environment observes " << Env::getObDim() << " and acts on "
                  << Env::getActionDim())

  std::ifstream bin(dir + "/policy.bin", std::ios::binary);
  RSFATAL_IF(!bin, "cannot open " << dir << "/policy.bin")
  const auto read = [&](Eigen::Index n) {
    std::vector<float> f(size_t(n), 0.0f);
    bin.read(reinterpret_cast<char*>(f.data()), std::streamsize(n * sizeof(float)));
    RSFATAL_IF(!bin, dir << "/policy.bin: truncated")
    return Eigen::Map<const Eigen::VectorXf>(f.data(), n).cast<double>().eval();
  };
  p.obMean = read(widths.front());
  p.obVar = read(widths.front());
  for (int l = 0; l < layers; l++) {
    const Eigen::VectorXd w = read(Eigen::Index(widths[l + 1]) * widths[l]);
    p.actor.W.push_back(Eigen::Map<const Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>(w.data(), widths[l + 1], widths[l]));
    p.actor.b.push_back(read(widths[l + 1]));
  }
  p.actionUnit = read(widths.back());
  RSFATAL_IF(bin.peek() != std::char_traits<char>::eof(), dir << "/policy.bin is longer than policy.txt's layers and action unit")
  return p;
}

/// An actuator at a joint as Environment::makeActuators builds it: peak torque at the URDF effort, on its bus band from busLow, where test mode runs, to busHigh
struct Motor {
  double torqueConstant, terminalResistance, peakTorque, gearRatio, busLow, busHigh;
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

/// The patch the panel picks: a track, its level and, for a random patch, the seed the generator draws from.
struct Patch {
  int track = 0, level = 0;
  bool random = false;
  unsigned seed = 1;
  bool operator==(const Patch&) const = default;
};

/// why an episode ended, as Environment and VectorizedEnvironment end it
enum class End { kRunning, kFailed, kTimeOut };

/// The training environment in test mode, driven by the exported policy's mean action, one control step at a time.
class UmvDemo {
 public:
  /// starts on the regular patch of a track at a level; a server opens the environment's own RaisimServer on cfg.yaml's visualize.port, as the training tester's does
  UmvDemo(const std::string& rsc, bool server = false, Terrain::GroundType track = Terrain::GroundType::PARKOUR_SLALOM, int level = 0)
      : policy_(loadPolicy(rsc + "/policy")) {
    Yaml::Node root;
    Yaml::Parse(root, (rsc + "/policy/cfg.yaml").c_str());
    Yaml::Node& cfg = root["environment"];
    RSFATAL_IF(cfg.IsNone(), rsc << "/policy/cfg.yaml has no environment block")
    /// test mode: no curriculum, no randomization, no observation noise
    cfg["test_mode"] = "true";
    cfg["visualize"]["scan"] = "false";
    /// the panel picks every patch, so the environment never draws a new one by itself
    cfg["curriculum"]["episodes_per_patch"] = std::to_string(std::numeric_limits<int>::max());
    READ_YAML(double, parkourPace_, cfg["episode"]["parkour_pace"])
    READ_YAML(double, standTime_, cfg["episode"]["stand_time"])
    READ_YAML(int, levels_, cfg["curriculum"]["levels"])
    const Yaml::Node& types = cfg["terrain"]["types"];
    for (auto it = types.Begin(); it != types.End(); it++)
      if ((*it).second.As<double>() > 0.0) tracks_.push_back(Terrain::fromName((*it).first));
    RSFATAL_IF(tracks_.empty(), "cfg.yaml's terrain.types trains on no terrain")
    for (auto type : tracks_) RSFATAL_IF(!Terrain::isParkour(type), Terrain::name(type) << " is a trail patch; the demo races the parkour tracks the policy trained on")
    const Yaml::Node& actuator = cfg["actuator"];
    RSFATAL_IF(!actuator["em_mor"].As<bool>(), "cfg.yaml's actuator.em_mor is off; the demo's operating-region plot assumes the EM-MOR actuators")
    motor_ = {actuator["torque_constant"].As<double>(), actuator["terminal_resistance"].As<double>(), 0.0, actuator["gear_ratio"].As<double>(),
              actuator["bus_voltage_min"].As<double>(), actuator["bus_voltage_max"].As<double>()};

    env_ = std::make_unique<Env>(rsc, cfg, server, 0);
    env_->setSimulationTimeStep(cfg["simulation_dt"].As<double>());
    env_->setControlTimeStep(cfg["control_dt"].As<double>());
    conDt_ = cfg["control_dt"].As<double>();
    motor_.peakTorque = env_->robot()->getActuationUpperLimits()[6] / motor_.gearRatio;
    ob_.setZero(Env::getObDim());
    valueOb_.setZero(Env::getValueObDim());
    action_.setZero(Env::getActionDim());
    const auto it = std::find(tracks_.begin(), tracks_.end(), track);
    RSFATAL_IF(it == tracks_.end(), Terrain::name(track) << " is not among the policy's tracks")
    setPatch({int(it - tracks_.begin()), level, false, 1});
  }

  const Policy& policy() const { return policy_; }
  Env& env() { return *env_; }
  const Env& env() const { return *env_; }
  raisim::World& world() { return env_->world(); }
  raisim::ArticulatedSystem* robot() const { return env_->robot(); }
  const Terrain& terrain() const { return env_->terrain(); }
  /// the patch's heightmap, the world's only one
  raisim::HeightMap& heightMap() {
    for (auto* object : world().getObjList())
      if (object->getObjectType() == raisim::ObjectType::HEIGHTMAP) return *static_cast<raisim::HeightMap*>(object);
    RSFATAL("the world has no heightmap")
  }
  const Controller& controller() const { return env_->controller(); }
  const Motor& motor() const { return motor_; }
  double controlDt() const { return conDt_; }
  int levels() const { return levels_; }

  /// the tracks cfg.yaml trains on, in its order, and their names without PARKOUR_
  const std::vector<Terrain::GroundType>& tracks() const { return tracks_; }
  static std::string trackName(Terrain::GroundType type) {
    const std::string name = Terrain::name(type), prefix = "PARKOUR_";
    return name.rfind(prefix, 0) == 0 ? name.substr(prefix.size()) : name;
  }

  const Patch& patch() const { return patch_; }
  /// builds the patch as the training tester does (setSeed, then setTestTerrain) and starts an episode on it
  void setPatch(const Patch& patch) {
    RSFATAL_IF(patch.track < 0 || patch.track >= int(tracks_.size()) || patch.level < 0 || patch.level >= levels_,
               "a patch needs one of the " << tracks_.size() << " tracks and a level in [0, " << levels_ << ")")
    patch_ = patch;
    env_->setSeed(int(patch.seed));
    env_->setTestTerrain(int(tracks_[patch.track]), double(patch.level) / (levels_ - 1), patch.random);
    reset();
  }

  void reset() {
    env_->reset();
    end_ = End::kRunning;
    reached_ = false;
    timeToFinal_ = endTime_ = 0.0;
    holdLeft_ = 0.0;
  }

  /// the policy's action for the observation now: the environment's observation normalized as VectorizedEnvironment::observe does, the actor's mean
  const Eigen::VectorXf& act() {
    env_->observe(ob_, valueOb_);
    normalizedOb_ = ((ob_.cast<double>() - policy_.obMean).cwiseQuotient((policy_.obVar.array() + kObEpsilon).sqrt().matrix())).cast<float>();
    action_ = policy_.act(normalizedOb_.cast<double>()).cast<float>();
    return action_;
  }

  /// One control step as VectorizedEnvironment::step runs it, short of its reset: the environment steps the action and says whether the episode ended.
  End stepEpisode(Eigen::VectorXf action) {
    env_->step(action, false);
    if (!reached_ && controller().inFinalZone()) {
      reached_ = true;
      timeToFinal_ = env_->episodeTime();
    }
    float terminalReward;
    const bool failed = env_->isTerminalState(terminalReward);
    end_ = failed ? End::kFailed : env_->isTimeout() ? End::kTimeOut : End::kRunning;
    if (end_ != End::kRunning) endTime_ = env_->episodeTime();
    return end_;
  }

  /// One control step of the page: the policy drives the episode; once it ends the policy drives on, outside it, for `hold` seconds and a new episode starts.
  void tick(double hold) {
    act();
    if (end_ == End::kRunning) {
      if (stepEpisode(action_) != End::kRunning) holdLeft_ = hold;
    } else {
      env_->controller().advance(action_);
      for (int k = 0, n = int(std::lround(conDt_ / world().getTimeStep())); k < n; k++) env_->subStep();
      holdLeft_ -= conDt_;
    }
    if (end_ != End::kRunning && holdLeft_ <= 1e-9) reset();
  }

  End end() const { return end_; }
  /// the episode's time, frozen at its end
  double episodeTime() const { return end_ == End::kRunning ? env_->episodeTime() : endTime_; }
  bool reachedFinal() const { return reached_; }
  double timeToFinal() const { return timeToFinal_; }
  /// Environment::buildTerrain's length of a parkour episode: the path to the final zone at the parkour pace
  double pathLength() const { return terrain().pathLength; }
  double parkourPace() const { return parkourPace_; }
  /// Environment::isTimeout's other cut: an episode ends this long after the final zone is reached
  double standTime() const { return standTime_; }
  double episodeLength() const { return terrain().pathLength / parkourPace_; }
  static const char* failName(Controller::FailCause cause) {
    switch (cause) {
      case Controller::FAIL_CONTACT: return "upper-body contact";
      case Controller::FAIL_JOINT: return "joint limit";
      case Controller::FAIL_ILLEGAL: return "illegal zone";
      default: return "";
    }
  }

  const Eigen::VectorXf& normalizedObservation() const { return normalizedOb_; }
  const Eigen::VectorXf& action() const { return action_; }
  Eigen::Vector3d bodyLinVel() const { return controller().bodyLinVel_; }
  Eigen::VectorXd jointVelocity() const { return controller().gv_.tail(kJoints); }
  /// the last substep's joint torques as the EM-MOR clipped them, and as the PD law asked for them
  Eigen::VectorXd jointTorque() const { return controller().jointTorque_; }
  Eigen::VectorXd requestedJointTorque() const {
    Eigen::VectorXd tau(kJoints);
    for (int j = 0; j < kJoints; j++) tau[j] = motor_.gearRatio * robot()->getActuatorStates()[j].commandedMotorTorque;
    return tau;
  }

 private:
  Policy policy_;
  std::unique_ptr<Env> env_;
  std::vector<Terrain::GroundType> tracks_;
  Motor motor_{};
  Patch patch_;
  int levels_ = 37;
  double parkourPace_ = 1.5, standTime_ = 2.0, conDt_ = 0.01;
  Eigen::VectorXf ob_, valueOb_, normalizedOb_, action_;
  End end_ = End::kRunning;
  bool reached_ = false;
  double timeToFinal_ = 0.0, endTime_ = 0.0, holdLeft_ = 0.0;
};

}  // namespace raiway
