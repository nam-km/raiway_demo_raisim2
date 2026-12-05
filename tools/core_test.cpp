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
  check(demo.policy().task == kSceneTasks.front(), "the demo starts on the jumpup expert");

  demo.setCourse(expertCourse("jumpup", 0.4));
  demo.setRestitution(0.3);
  demo.setCourse(expertCourse("jumpup", 0.6));
  check(demo.restitution() == 0.3, "a new obstacle keeps the chosen restitution");

  std::cout << (failures ? "FAIL" : "PASS") << std::endl;
  return failures ? 1 : 0;
}
