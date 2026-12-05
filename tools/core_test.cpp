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

/// one control step and its substeps; true when the episode was reset
bool step(raisim::World& world, RaiwayDemo& demo, double vx, double wz) {
  demo.control(vx, wz);
  for (int k = 0, n = demo.substeps(); k < n; k++) {
    demo.applyPd();
    world.integrate();
  }
  return demo.checkEpisode();
}

}  // namespace

int main(int, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);
  check(demo.commandMode() == CommandMode::kGoal && demo.policy().task == kSceneTasks.front(), "the demo starts on the jumpup expert in goal mode");

  demo.setCourse(expertCourse("jumpup", 0.4));
  demo.setRestitution(0.3);
  demo.setCourse(expertCourse("jumpup", 0.6));
  check(demo.restitution() == 0.3, "a new obstacle keeps the chosen restitution");

  demo.control(1.7, -0.6);
  check(demo.command()[0] != 1.7 && demo.command()[2] != -0.6, "goal mode ignores the user's command");

  demo.setCommandMode(CommandMode::kVelocity);
  demo.control(1.7, -0.6);
  check(demo.command() == Eigen::Vector3d(1.7, 0.0, -0.6), "velocity mode commands the user's (vx, wz)");
  const Policy& p = demo.policy();
  const Eigen::Vector2d observed = demo.actorInput().segment(p.obDim - 2, 2).cwiseProduct(p.obStd.tail(2)) + p.obMean.tail(2);
  check((observed - Eigen::Vector2d(1.7, -0.6)).norm() < 1e-9, "the actor reads that command");

  /// a zero command past the goal law's timeout (the expert still crosses on its own): no goal and no timeout ends the episode
  demo.reset();
  bool stoppedByGoal = false;
  for (int k = 0, n = int(std::lround((kCourseTimeout + 2.0) / p.conDt)); k < n; k++)
    if (step(world, demo, 0.0, 0.0)) stoppedByGoal |= demo.lastEpisodeEnd() == EpisodeEnd::kFinish || demo.lastEpisodeEnd() == EpisodeEnd::kTimeout;
  check(!stoppedByGoal, "velocity mode neither finishes nor times out");

  for (int k = 0; k < 50; k++) step(world, demo, 1.0, 0.0);
  demo.setCommandMode(CommandMode::kGoal);
  check(std::abs(demo.robot()->getGeneralizedCoordinate()[0] - demo.course().startX) < 1e-9, "a mode change restarts the run");

  std::cout << (failures ? "FAIL" : "PASS") << std::endl;
  return failures ? 1 : 0;
}
