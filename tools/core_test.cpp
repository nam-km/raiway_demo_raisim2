// raiway_core_test: checks of the demo's controller that need no training env.

#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>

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

/// the bus_voltage_min and bus_voltage_max fields of a policy file's actuator line
std::pair<double, double> fileBusBand(const std::string& path) {
  std::ifstream in(path);
  std::string line, key;
  double gear = 0.0, kt = 0.0, resistance = 0.0, busMin = 0.0, busMax = 0.0;
  while (std::getline(in, line))
    if (line.rfind("actuator ", 0) == 0) std::istringstream(line) >> key >> gear >> kt >> resistance >> busMin >> busMax;
  return {busMin, busMax};
}

/// the expert's file as format 2 wrote it: version 2 and an actuator line that ends at bus_voltage_min
std::string writeAsFormat2(const std::string& path) {
  std::ifstream in(path);
  std::stringstream text;
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("raiway_policy ", 0) == 0) line = "raiway_policy 2";
    if (line.rfind("actuator ", 0) == 0) {
      std::istringstream fields(line);
      std::string key, gear, kt, resistance, busMin;
      fields >> key >> gear >> kt >> resistance >> busMin;
      line = "actuator " + gear + " " + kt + " " + resistance + " " + busMin;
    }
    text << line << '\n';
  }
  const std::string out = (std::filesystem::temp_directory_path() / ("raiway_core_test_format2_" + std::to_string(std::random_device{}()) + ".txt")).string();
  std::ofstream(out) << text.str();
  return out;
}

}  // namespace

int main(int, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);
  check(demo.policy().task == kSceneTasks.front(), "the demo starts on the jumpup expert");

  /// Environment::setObstacle's slab bottom, clearance_max 2.1 - r (clearance_max - clearance_min 0.6), on ceiling_cap 1
  const ObstacleKind& crawl = obstacleKind("crawl");
  bool clearances = crawl.ceilingCap == 1.0;
  for (double r : {0.0, 0.25, 0.5, 0.75, 1.0}) clearances &= std::abs(crawl.size(r) - (2.1 - r * (2.1 - 0.6))) < 1e-12;
  check(clearances, "crawl: the slab clearance at difficulty r is training's 2.1 - 1.5 r m, 2.1 m at r 0 and 0.6 m at r 1");

  demo.setCourse(expertCourse("jumpup", 0.4));
  demo.setRestitution(0.3);
  demo.setCourse(expertCourse("jumpup", 0.6));
  check(demo.restitution() == 0.3, "a new obstacle keeps the chosen restitution");

  for (const auto& task : kSceneTasks) {
    demo.setCourse(expertCourse(task, obstacleKind(task).size(kSceneDifficulty)));
    const Motor region(demo.policy());
    const auto& actuators = demo.robot()->getActuators();
    bool matches = !actuators.empty();
    for (const auto& actuator : actuators)
      matches &= regionMatchesActuator(region, actuator) && region.busLow == actuator.motor.busVoltage;
    check(matches, task + ": the panel's operating region is the one the sim's actuators clip to");
    check(std::abs(region.peakJointTorque() - demo.torqueLimit()) < 1e-9, task + ": the panel's peak torque is the expert's effort");
    const auto [busMin, busMax] = fileBusBand(rsc + "/experts/" + task + "/policy.txt");
    check(busMax > busMin && region.busLow == busMin && region.busHigh == busMax, task + ": the panel's bus band is the policy file's bus_voltage_min to bus_voltage_max");
  }

  /// SegwayController's limitBreached_: a hip or knee within joint_limit_terminate_margin of its URDF limit is a fall
  demo.setCourse(expertCourse("crawl", 0.9));
  const Eigen::VectorXd standing = demo.robot()->getGeneralizedCoordinate().e();
  const double kneeUpper = demo.robot()->getJointLimits()[6 + 1][1];
  Eigen::VectorXd gc = standing;
  gc[7 + 1] = kneeUpper - 0.04;
  demo.robot()->setGeneralizedCoordinate(gc);
  const std::string atLimit = demo.fallReason();
  gc[7 + 1] = kneeUpper - 0.06;
  demo.robot()->setGeneralizedCoordinate(gc);
  const std::string clearOfLimit = demo.fallReason();
  demo.robot()->setGeneralizedCoordinate(standing);
  check(atLimit.find("limit") != std::string::npos && clearOfLimit.empty(), "a knee 0.04 rad from its limit is a fall, 0.06 rad is not (" + atLimit + ")");

  const std::string format2 = writeAsFormat2(rsc + "/experts/jumpup/policy.txt");
  bool refused = false;
  {
    raisim::ScopedRaiSimFatalCallback throwing([] { throw std::runtime_error("fatal"); });
    try {
      loadPolicy(format2);
    } catch (const std::runtime_error&) {
      refused = true;
    }
  }
  std::filesystem::remove(format2);
  check(refused, "a policy file without bus_voltage_max (format 2) is refused");

  std::cout << (failures ? "FAIL" : "PASS") << std::endl;
  return failures ? 1 : 0;
}
