// raiway_core_test: checks of the demo's controller that need no training env.

#include "example_resources.hpp"
#include "raiway_core.hpp"

using namespace raiway;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  std::cout << (ok ? "ok    " : "FAIL  ") << what << std::endl;
  failures += !ok;
}

}  // namespace

int main(int, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);

  for (const Policy& p : demo.policies()) {
    const Motor& region = p.trained;
    if (p.name == "2026-11-13-13-56-19-5444-MLP") {
      // perceptive_mixed_1/2026-11-13-13-56-19-5444-MLP/cfg.yaml's actuator block
      check(region.emMor && region.torqueConstant == 0.281 && region.terminalResistance == 0.14 && region.peakTorque == 12.7 && region.gearRatio == 7.15 &&
                region.busLow == 62.0 && region.busHigh == 66.0 && std::isinf(region.speedLimit),
            p.name + ": the panel's region is the EM-MOR it trained with, 12.7 N·m x 7.15 on 62-66 V, no speed limit");
      continue;
    }
    bool clipOnly = !region.emMor && region.speedLimit == demo.robot()->getJointVelocityLimits().e().tail(kJoints).maxCoeff();
    for (double speed : {0.0, 30.0, -30.0})
      for (double sign : {-1.0, 1.0})
        clipOnly &= region.inside(speed, 0.975 * sign * demo.torqueLimit(), region.busLow) && !region.inside(speed, 1.025 * sign * demo.torqueLimit(), region.busLow);
    check(clipOnly, p.name + ": the panel's region is the effort clip and speed limit it trained with and the demo applies");
  }

  std::cout << (failures ? "FAIL" : "PASS") << std::endl;
  return failures ? 1 : 0;
}
