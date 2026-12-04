// raiway_parity <dump.txt> [tolerance]: replays a training rollout (tools/parity_dump.py) through the demo's controller.
// Open loop, every control step's state is set from the dump and the demo's normalized observation, estimate and action
// must match training's within the tolerance. Closed loop, the demo then simulates from the dump's first state and
// prints how far its base drifts from training's, which tells the physics apart (contacts make it grow).

#include <fstream>
#include <sstream>

#include "example_resources.hpp"
#include "raiway_core.hpp"

using namespace raiway;

namespace {

struct Dump {
  std::string task;
  double xNear = 0.0, width = 0.0, height = 0.0, farZ = 0.0, slabBottom = 0.0, slabTop = 0.0, pitZ = 0.0;
  Eigen::Vector2d fromGoal = Eigen::Vector2d::Zero();
  double goalSpeed = 0.0;
  std::vector<Eigen::VectorXd> rows;
};

Dump readDump(const std::string& path) {
  std::ifstream in(path);
  RSFATAL_IF(!in, "cannot open " << path)
  Dump d;
  std::string key;
  int steps = 0, cols = 0;
  in >> key >> d.task;
  in >> key >> d.xNear >> d.width >> d.height >> d.farZ >> d.slabBottom >> d.slabTop >> d.pitZ;
  in >> key >> d.fromGoal[0] >> d.fromGoal[1] >> d.goalSpeed;
  in >> key >> steps >> cols;
  RSFATAL_IF(!in || key != "steps", path << ": not a parity dump")
  for (int k = 0; k < steps; k++) {
    Eigen::VectorXd row(cols);
    for (int c = 0; c < cols; c++) in >> row[c];
    d.rows.push_back(row);
  }
  RSFATAL_IF(!in, path << ": truncated")
  return d;
}

/// training's test course: the near floor at 0 up to the edge, the obstacle, and the far floor, with no neighbouring level
Course trainingCourse(const Dump& d, const Eigen::Vector3d& axle) {
  Course c;
  const double nearX = axle[0] - d.xNear, farX = nearX + d.width;
  c.x0 = nearX - 8.0;
  c.halfWidth = 14.0;
  c.levels.push_back({nearX, 0.0});
  if (d.width > 0.0) c.levels.push_back({farX, d.height > 0.0 ? d.height : d.slabTop > 0.0 ? 0.0 : d.pitZ, d.slabBottom, d.slabTop});
  c.levels.push_back({farX + 20.0, d.farZ});
  c.obstacles.push_back({d.task, nearX, farX, axle.head(2) - d.fromGoal});
  return c;
}

}  // namespace

int main(int argc, char* argv[]) {
  RSFATAL_IF(argc < 2, "usage: raiway_parity <dump.txt> [tolerance]")
  const double tolerance = argc > 2 ? std::stod(argv[2]) : 1e-3;
  const Dump d = readDump(argv[1]);
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);
  auto* robot = demo.robot();
  const int gcDim = int(robot->getGeneralizedCoordinateDim()), gvDim = int(robot->getDOF());
  const auto state = [&](int k) { robot->setState(d.rows[k].head(gcDim), d.rows[k].segment(gcDim, gvDim)); };

  state(0);
  const Course course = trainingCourse(d, demo.axleMidpoint());
  demo.setCourse(course);
  const Policy& p = demo.policy();
  RSFATAL_IF(p.task != d.task, "the demo's first expert is " << p.task << ", the dump's " << d.task)
  RSFATAL_IF(std::abs(p.goalSpeed - d.goalSpeed) > 1e-9, "the exported goal speed " << p.goalSpeed << " is not the dump's " << d.goalSpeed)
  const int obDim = p.obDim, estDim = p.estDim, base = gcDim + gvDim;
  RSFATAL_IF(int(d.rows[0].size()) != base + obDim + estDim + 6, "the dump's columns disagree with the expert's dimensions")

  /// [0:28] proprioception, the floor and ceiling layers, the goal command; then the estimate and the action
  const std::vector<std::pair<std::string, std::pair<int, int>>> blocks{
      {"proprio", {0, kObHead}}, {"floor", {kObHead, kExpertScan}}, {"ceiling", {kObHead + kExpertScan, kExpertScan}},
      {"command", {obDim - 2, 2}}, {"estimate", {obDim, estDim}}, {"action", {obDim + estDim, 6}}};
  std::vector<double> worst(blocks.size(), 0.0);
  std::vector<int> worstStep(blocks.size(), 0), worstIndex(blocks.size(), 0);
  state(0);
  demo.startObstacle(0);
  for (size_t k = 0; k < d.rows.size(); k++) {
    state(int(k));
    demo.control(0.0, 0.0);
    Eigen::VectorXd mine(obDim + estDim + 6);
    mine << demo.actorInput(), demo.action();
    const Eigen::VectorXd diff = (mine - d.rows[k].tail(obDim + estDim + 6)).cwiseAbs();
    for (size_t b = 0; b < blocks.size(); b++) {
      if (blocks[b].second.second == 0) continue;
      Eigen::Index at;
      const double m = diff.segment(blocks[b].second.first, blocks[b].second.second).maxCoeff(&at);
      if (m > worst[b]) { worst[b] = m; worstStep[b] = int(k); worstIndex[b] = int(at); }
    }
  }
  bool pass = true;
  std::cout << d.task << " (" << p.label << ", " << d.rows.size() << " steps, " << (estDim ? "with" : "no") << " estimator, scan lines at ±"
            << demo.scanLineY()[0] << " and ±" << demo.scanLineY()[1] << " m), max |demo - training| of the normalized actor input and the action:" << std::endl;
  for (size_t b = 0; b < blocks.size(); b++) {
    if (blocks[b].second.second == 0) continue;
    pass = pass && worst[b] <= tolerance;
    std::cout << "  " << blocks[b].first << ": " << worst[b] << " (step " << worstStep[b] << ", entry " << worstIndex[b] << ")" << std::endl;
  }

  state(0);
  demo.startObstacle(0);
  const int substeps = demo.substeps();
  double drift1 = 0.0, driftAll = 0.0;
  for (size_t k = 1; k < d.rows.size(); k++) {
    demo.control(0.0, 0.0);
    for (int s = 0; s < substeps; s++) {
      demo.applyPd();
      world.integrate();
    }
    const double drift = (robot->getGeneralizedCoordinate().e().head(3) - d.rows[k].head(3)).norm();
    if (k * p.conDt <= 1.0) drift1 = std::max(drift1, drift);
    driftAll = std::max(driftAll, drift);
  }
  const double farX = course.obstacles[0].farX;
  std::cout << "  closed loop: base drift from training " << drift1 << " m within 1 s, " << driftAll << " m over " << d.rows.size() * p.conDt
            << " s; the base ends " << robot->getGeneralizedCoordinate()[0] - farX << " m past the far edge, training's " << d.rows.back()[0] - farX << " m" << std::endl;
  std::cout << (pass ? "PASS" : "FAIL") << " at tolerance " << tolerance << std::endl;
  return pass ? 0 : 1;
}
