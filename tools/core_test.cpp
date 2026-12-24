// raiway_core_test: checks of the demo's patches, episodes and panel that need no training env.

#include <set>

#include "example_resources.hpp"
#include "raiway_core.hpp"

using namespace raiway;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok    " : "FAIL  ") << what << std::endl;
  failures += !ok;
}

/// Requests 0.5 % inside the bounds the sim's actuator clips to lie in the panel's region (which allows 1 %), and 1.5 % past them do not.
bool regionMatchesActuator(const Motor& region, const raisim::ActuatorDefinition& actuator) {
  const raisim::DcMotorParameters& m = actuator.motor;
  const double gear = actuator.gearRatio;
  bool ok = true;
  for (double sign : {-1.0, 1.0}) {
    const double peak = sign * m.peakTorque * gear;
    ok &= region.inside(0.0, 0.995 * peak, region.busLow) && !region.inside(0.0, 1.015 * peak, region.busLow);
    for (double fraction : {-0.5, 0.0, 0.5}) {
      const double torque = fraction * m.peakTorque, edgeSpeed = sign * (m.stallTorque() - sign * torque) / m.backEmfDamping() / gear;
      ok &= region.inside(0.995 * edgeSpeed, torque * gear, region.busLow) && !region.inside(1.015 * edgeSpeed, torque * gear, region.busLow);
    }
  }
  return ok;
}

}  // namespace

int main(int, char* argv[]) {
  UmvDemo demo(exampleRscPath(argv[0], "raiway"));
  const auto& tracks = demo.tracks();
  check(tracks.size() == 17 && demo.levels() == 37, "the policy's cfg.yaml trains 17 parkour tracks on 37 levels");

  /// every track's patch, at its easiest and hardest level, starts the robot on its start zone and paints a final zone a path's length away
  bool spawnOnStart = true, finalPainted = true, lengths = true;
  for (int k = 0; k < int(tracks.size()); k++)
    for (int level : {0, demo.levels() - 1}) {
      demo.setPatch({k, level, false, 1});
      const Terrain& t = demo.terrain();
      const Eigen::VectorXd& gc = demo.controller().gc_;
      spawnOnStart &= t.labelAt(gc[0], gc[1]) == Terrain::START;
      finalPainted &= t.labelAt(t.finalCentre[0], t.finalCentre[1]) == Terrain::FINAL;
      lengths &= t.pathLength > 5.0 && std::abs(demo.episodeLength() - t.pathLength / demo.parkourPace()) < 1e-12;
    }
  check(spawnOnStart, "every track at its lowest and highest level spawns the robot on its START zone");
  check(finalPainted, "every track at its lowest and highest level paints FINAL at the final zone's centre");
  check(lengths, "an episode lasts the path to the final zone at the parkour pace");

  /// the panel's seed is the patch: the same seed draws the same random patch, another seed another, and resets keep it
  const int stones = int(std::find(tracks.begin(), tracks.end(), Terrain::GroundType::PARKOUR_STONES) - tracks.begin());
  demo.setPatch({stones, 5, true, 7});
  const std::vector<double> seven = demo.terrain().heights;
  for (int k = 0; k < 7; k++) demo.reset();
  const bool kept = demo.terrain().heights == seven;
  demo.setPatch({stones, 5, true, 8});
  const bool differs = demo.terrain().heights != seven;
  demo.setPatch({stones, 5, true, 7});
  check(kept && differs && demo.terrain().heights == seven, "a random patch is its seed's, and resets keep it");
  demo.setPatch({stones, 5, false, 7});
  const std::vector<double> regular = demo.terrain().heights;
  demo.setPatch({stones, 5, false, 8});
  check(demo.terrain().heights == regular && regular != seven, "the regular patch ignores the seed");

  /// the labels the scan reads: all five on a fenced track
  demo.setPatch({stones, 5, false, 1});
  const std::set<uint8_t> labels(demo.terrain().labels.begin(), demo.terrain().labels.end());
  check(labels == std::set<uint8_t>{Terrain::OFF_TRAIL, Terrain::TRAIL, Terrain::START, Terrain::FINAL, Terrain::ILLEGAL}, "a fenced track paints all five labels");

  /// the robot spawns at rest on its wheels and the first steps fail nothing
  demo.setPatch({0, 0, false, 1});
  bool standing = true;
  for (int k = 0; k < 20; k++) standing &= demo.stepEpisode(demo.act()) == End::kRunning;
  check(standing, "the robot spawns standing and its first 0.2 s end nothing");

  /// an episode the robot survives times out its stand time after reaching the final zone; the page then holds the end, its time frozen, and starts the next
  demo.setPatch({0, 0, false, 1});
  const int length = int(std::ceil(demo.episodeLength() / demo.controlDt() - 1e-9));
  int steps = 0;
  while (demo.end() == End::kRunning && steps < length + 10) {
    demo.tick(0.5);
    steps++;
  }
  const int stood = int(std::ceil((demo.timeToFinal() + demo.standTime()) / demo.controlDt() - 1e-9));
  const bool timedOut = demo.end() == End::kTimeOut && demo.reachedFinal() && steps == stood && stood < length;
  check(timedOut, "SLALOM level 0 times out its stand time after reaching the final zone, at step " + std::to_string(stood) + " of " + std::to_string(length));
  const double frozen = demo.episodeTime();
  bool held = true;
  for (int k = 0; k < 49; k++) {
    demo.tick(0.5);
    held &= demo.end() == End::kTimeOut && demo.episodeTime() == frozen;
  }
  demo.tick(0.5);
  check(held && demo.end() == End::kRunning && demo.episodeTime() == 0.0 && !demo.reachedFinal(), "the page holds an ended episode for its hold and then resets");

  /// the operating region the panel draws is the one Environment::makeActuators gives the drives, at the bus voltage test mode runs
  const auto& actuators = demo.robot()->getActuators();
  bool matches = actuators.size() == size_t(kJoints);
  for (const auto& actuator : actuators) matches &= regionMatchesActuator(demo.motor(), actuator) && demo.motor().busLow == actuator.motor.busVoltage;
  check(matches, "the panel's operating region is the one the sim's actuators clip to");

  std::cout << (failures ? std::to_string(failures) + " checks failed" : "all checks passed") << std::endl;
  return failures ? 1 : 0;
}
