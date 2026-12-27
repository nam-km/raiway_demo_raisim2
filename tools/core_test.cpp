// raiway_core_test: checks of the demo's course and controller that need no training env.

#include <filesystem>
#include <sstream>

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

bool refuses(const std::function<void()>& build) {
  raisim::ScopedRaiSimFatalCallback throwing([] { throw std::runtime_error("fatal"); });
  try {
    build();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}

}  // namespace

int main(int, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);
  const Track& track = demo.policy().track;
  const auto obstacles = demo.obstacles();
  const auto* map = demo.heightMap();
  const auto mid = [](const Course::Stretch& s) { return 0.5 * (s.x0 + s.x1); };

  /// the page starts at every obstacle's level 1
  const Course& top = demo.course();
  const double climb = 5.0 * obstacles[2].max;
  check(top.stretches.size() == 8 && top.stretches[0].spawnX == 0.0, "the course has 8 stretches and the robot starts at x 0, 3 m before the box");
  check(std::abs(map->getHeight(mid(top.stretches[0]), 0.3) - track.boxMax) < 1e-9, "the default box is box_height_max high");
  check(std::abs(top.stretches[1].x1 - top.stretches[1].x0 - track.gapMax) < 1e-9 && std::abs(map->getHeight(mid(top.stretches[1]), 0.3) + track.pitDepthMax) < 1e-9,
        "the default pit is gap_width_max wide and pit_depth_max deep");
  check(std::abs(map->getHeight(top.stretches[2].x1 + 1.0, 0.3) - climb) < 1e-9 && std::abs(map->getHeight(top.stretches[3].x1 + 1.0, 0.3)) < 1e-9,
        "five risers of 0.4 m climb 2 m and the stairs down return to 0");
  double curb = 0.0, bumpLow = 0.0, bumpHigh = 0.0, summit = 0.0;
  for (double x = top.stretches[4].x0; x < top.stretches[4].x1; x += kGrid) curb = std::max(curb, map->getHeight(x, 0.3));
  for (double x = top.stretches[6].x0; x < top.stretches[6].x1; x += kGrid)
    for (double y = -1.0; y <= 1.0; y += 0.1) {
      bumpLow = std::min(bumpLow, map->getHeight(x, y));
      bumpHigh = std::max(bumpHigh, map->getHeight(x, y));
    }
  for (double x = top.stretches[7].x0; x < top.stretches[7].x1; x += kGrid) summit = std::max(summit, map->getHeight(x, 0.0));
  check(std::abs(curb - obstacles[4].max) < 1e-9, "the default curbs are 0.4 m high");
  check(bumpHigh - bumpLow > 0.6 && bumpHigh - bumpLow < 0.75, "the HEIGHT_MAP patch spans level 1's 0.7 m peak to peak");
  const double ramp = 0.5 * (top.stretches[7].x1 - top.stretches[7].x0 - 2.0);
  check(std::abs(summit - 1.0) < 1e-6 && std::abs(std::atan(1.0 / ramp) - kStairMaxSlope) < 1e-9, "the slope climbs 1 m at level 1's 35 degrees");

  /// sizes inside training's ranges build what they ask for; sizes outside are refused
  std::vector<double> sizes{0.3, 1.2, 0.15, 0.1, 0.1, 0.1};
  demo.setCourse(buildCourse(sizes, track), 2);
  const Course& small = demo.course();
  check(std::abs(demo.heightMap()->getHeight(mid(small.stretches[0]), 0.0) - 0.3) < 1e-9, "a 0.3 m box is 0.3 m high");
  check(std::abs(small.stretches[1].x1 - small.stretches[1].x0 - 1.2) < 1e-9, "a 1.2 m gap is 1.2 m wide");
  check(std::abs(demo.heightMap()->getHeight(small.stretches[2].x1 + 1.0, 0.0) - 0.75) < 1e-9, "five 0.15 m risers climb 0.75 m");
  check(small.stretches[3].size == "8 x riser 9.4 cm, tread 0.24 m", "0.75 m down in risers no higher than 0.1 m is 8 risers of 9.4 cm on 0.24 m treads (" + small.stretches[3].size + ")");
  const double spawn = demo.robot()->getGeneralizedCoordinate()[0];
  check(demo.start() == 2 && std::abs(spawn - (small.stretches[2].x0 - 3.0)) < 1e-9 && !demo.fallen(), "starting at STAIRS UP puts the robot 3 m before them, standing");
  for (size_t k = 0; k < obstacles.size(); k++) {
    std::vector<double> past = sizes;
    past[k] = obstacles[k].max + 0.01;
    check(refuses([&] { buildCourse(past, track); }), obstacles[k].name + ": a " + obstacles[k].quantity + " past training's largest is refused");
  }
  check(refuses([&] { buildCourse({0.3, 1.2}, track); }), "a course without a size for every obstacle is refused");

  demo.setRestitution(0.3);
  demo.setCourse(buildCourse(sizes, track));
  check(demo.restitution() == 0.3, "a new course keeps the chosen restitution");

  const Motor region(demo.policy());
  const auto& actuators = demo.robot()->getActuators();
  bool matches = !actuators.empty();
  for (const auto& actuator : actuators) matches &= regionMatchesActuator(region, actuator) && region.busLow == actuator.motor.busVoltage;
  check(matches, "the panel's operating region is the one the sim's actuators clip to");
  check(std::abs(region.peakJointTorque() - demo.torqueLimit()) < 1e-9, "the panel's peak torque is the policy's effort");

  /// a wheel deep in the gap's pit is a fall, as Environment::trackPitFall has it
  Eigen::VectorXd gc = demo.robot()->getGeneralizedCoordinate().e();
  gc[0] = mid(small.stretches[1]);
  gc[2] -= 0.5;
  demo.robot()->setGeneralizedCoordinate(gc);
  check(demo.fallReason() == "wheel in the pit", "a wheel 0.5 m down in the pit is a fall (" + demo.fallReason() + ")");

  /// the drop is split into the fewest risers no higher than the asked one, so a flight cannot end in one riser past training's range;
  /// a riser past 0.16 m tan 35 deg widens the tread so that the flight stays at STAIRS_DOWN's 35 degrees or under
  const Course tallFlight = buildCourse({0.3, 1.2, 0.15, obstacles[3].max, 0.1, 0.1}, track);
  check(obstacles[3].max == 0.4 && tallFlight.stretches[3].size == "2 x riser 37.5 cm, tread 0.62 m",
        "0.75 m down under a 40 cm riser is 2 risers of 37.5 cm on 0.62 m treads (" + tallFlight.stretches[3].size + ")");
  const double tallTread = tallFlight.stretches[3].x1 - tallFlight.stretches[3].x0;
  check(std::abs(tallTread - (0.375 / std::tan(kStairMaxSlope) + 0.5 * kStairDownTreadSpread)) < 1e-9, "that tread is the 35 degree floor plus half the spread");

  /// SegwayController::updateHeightScan: 4 lines of 51 points 0.1 m apart, from 1 m behind the base to 4 m ahead of it
  demo.setCourse(buildCourse(sizes, track));
  demo.control(0.0, 0.0);
  const auto& scan = demo.scanPoints();
  const double baseX = demo.robot()->getGeneralizedCoordinate()[0];
  bool gridReach = kLinePoints == 51 && kGridDim == 204 && kObDim == 264;
  for (int line = 0; line < 2 * kGridLines; line++) {
    gridReach &= std::abs(scan[line * kLinePoints][0] - (baseX - 1.0)) < 1e-9 && std::abs(scan[(line + 1) * kLinePoints - 1][0] - (baseX + 4.0)) < 1e-9;
    for (int j = 1; j < kLinePoints; j++) gridReach &= std::abs(scan[line * kLinePoints + j][0] - scan[line * kLinePoints + j - 1][0] - 0.1) < 1e-9;
  }
  check(gridReach, "the body grid is 4 lines of 51 points 0.1 m apart, from 1 m behind the base to 4 m ahead");

  /// Environment::terrainRandomization draws the ground friction from U(0.4, 1.2), on the 35 degree slope from U(1.3 tan 35 deg, 2); setRestitutionCoeff
  /// draws the coefficient in [0.2, 0.5) and its threshold from U(0.1, 0.8)
  const Policy& p = demo.policy();
  check(p.friction > 1.3 * std::tan(kStairMaxSlope) && p.friction < 1.2, "the exported ground friction lies inside every stretch's training range (" + std::to_string(p.friction) + ")");
  check(p.restitution > 0.2 && p.restitution < 0.5 && p.restitutionThreshold > 0.1 && p.restitutionThreshold < 0.8,
        "the exported restitution and its threshold lie inside training's ranges (" + std::to_string(p.restitution) + ", " + std::to_string(p.restitutionThreshold) + ")");

  /// a held key at the largest key speed must not command past the sliders' range
  demo.control(-kCommandVxMax, 2.0 * kCommandWzMax);
  check(demo.command()[0] == kCommandVxMin && demo.command()[2] == kCommandWzMax, "a command past the sliders' range is held at its ends");

  /// one course serves every listed policy, so their track blocks must agree
  const std::string name = p.name, other = name + "_other_track";
  const auto twin = std::filesystem::temp_directory_path() / ("raiway_core_test_" + std::to_string(std::random_device{}()));
  std::filesystem::create_directories(twin / "policies" / name);
  std::filesystem::create_directories(twin / "policies" / other);
  std::filesystem::copy_file(rsc + "/policies/" + name + "/policy.txt", twin / "policies" / name / "policy.txt");
  std::ofstream(twin / "policies.txt") << "default\t" << name << '\n' << name << "\ta\n" << other << "\tb\n";
  /// the twin is the policy itself with its track's field k scaled, k = -1 leaving it as it is
  const auto twinRefused = [&](int k) {
    std::ifstream in(rsc + "/policies/" + name + "/policy.txt");
    std::ofstream out(twin / "policies" / other / "policy.txt");
    for (std::string line; std::getline(in, line);) {
      if (line.rfind("track ", 0) == 0 && k >= 0) {
        std::istringstream fields(line.substr(6));
        line = "track";
        double value;
        for (int i = 0; fields >> value; i++) line += " " + std::to_string(i == k ? 0.9 * value : value);
      }
      out << line << '\n';
    }
    out.close();
    return refuses([&] { loadPolicies(twin.string()); });
  };
  check(!twinRefused(-1), "two policies of one track block load together");
  bool everyField = true;
  for (int k = 0; k < 8; k++) everyField &= twinRefused(k);
  std::filesystem::remove_all(twin);
  check(everyField, "policies whose track blocks differ in any one field are refused");

  /// the ground past the stones ends a lane's last hole as a stone would: on the wheels' lines no hole is longer than the 0.7 m training builds
  std::string longHole;
  for (unsigned seed = 0; seed < 300 && longHole.empty(); seed++) {
    const double stone = 0.175, rollMax = std::tan(20.0 * M_PI / 180.0 * (stone - 0.05) / 0.25);
    const Course layout = buildCourse({0.3, 1.2, 0.15, 0.1, 0.1, stone}, track, seed);
    const Course::Stretch& holes = layout.stretches[5];
    for (double y : {-0.3, 0.3}) {
      const size_t row = size_t(std::lround((y + layout.halfWidth) / kGrid));
      int run = 0;
      for (int i = 0; i < layout.nx; i++) {
        const double x = layout.x0 + i * kGrid;
        if (x < holes.x0 - kGrid || x > holes.x1 + kGrid) continue;
        /// the floor lies at least 0.05 m under the lowest stone its place allows
        if (layout.h[row * layout.nx + i] < -stone - rollMax * std::abs(y) - 0.025) {
          run++;
          continue;
        }
        /// a 0.7 m hole holds at most 35 nodes, and the reading is one cell more than it holds
        if ((run + 1) * kGrid > 0.7 + kGrid + 1e-9 && longHole.empty())
          longHole = "layout seed " + std::to_string(seed) + ", y " + std::to_string(y) + ": a hole of " + std::to_string((run + 1) * kGrid) + " m ends at x " +
                     std::to_string(x - holes.x0) + " m of the stretch";
        run = 0;
      }
    }
  }
  check(top.stretches[5].name == "HOLES" && longHole.empty(), "over 300 stone layouts no hole is longer than training's 0.7 m (" + longHole + ")");

  std::cout << (failures ? "FAIL" : "PASS") << std::endl;
  return failures ? 1 : 0;
}
