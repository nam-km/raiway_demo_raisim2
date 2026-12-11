// raiway_parity <dump.txt> [tolerance]: replays a training rollout (tools/parity_dump.py) through the demo's controller.
// Open loop, every control step's state is set from the dump and the demo's normalized actor input and action must match
// training's within the tolerance. Closed loop, the demo then simulates from the dump's first state over the dump's
// heights (without the plates training buries in vertical faces) and prints how far its base drifts from training's.

#include <fstream>

#include "example_resources.hpp"
#include "raiway_core.hpp"

using namespace raiway;

int main(int argc, char* argv[]) {
  RSFATAL_IF(argc < 2, "usage: raiway_parity <dump.txt> [tolerance]")
  const double tolerance = argc > 2 ? std::stod(argv[2]) : 1e-3;
  std::ifstream in(argv[1]);
  RSFATAL_IF(!in, "cannot open " << argv[1])
  std::string key, terrain;
  double level, vx = 0.0, wz = 0.0;
  Course map;
  int steps = 0, cols = 0;
  double y0;
  in >> key >> terrain >> level >> key >> map.nx >> map.ny >> map.x0 >> y0;
  map.halfWidth = 0.5 * (map.ny - 1) * kGrid;
  map.h.resize(size_t(map.nx) * map.ny);
  for (double& h : map.h) in >> h;
  int probeCount = 0;
  in >> key >> probeCount;
  std::vector<Eigen::Vector3d> probes(probeCount);
  for (auto& probe : probes) in >> probe[0] >> probe[1] >> probe[2];
  in >> key >> steps >> cols;
  RSFATAL_IF(!in || key != "steps", argv[1] << ": not a parity dump")
  std::vector<Eigen::VectorXd> rows(steps, Eigen::VectorXd(cols));
  for (auto& row : rows)
    for (int c = 0; c < cols; c++) in >> row[c];
  RSFATAL_IF(!in, argv[1] << ": truncated")

  const std::string rsc = exampleRscPath(argv[0], "raiway");
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);
  auto* robot = demo.robot();
  const Policy& p = demo.policy();
  const int gcDim = int(robot->getGeneralizedCoordinateDim()), gvDim = int(robot->getDOF()), base = gcDim + gvDim, inputDim = kObDim + 2 + p.estDim;
  RSFATAL_IF(cols != base + inputDim + kJoints, "the dump's " << cols << " columns disagree with the policy's dimensions")
  /// the demo centres its map on y = 0: shift the dump's states by the map's own centre
  const double yShift = -(y0 + map.halfWidth);
  for (auto& row : rows) row[1] += yShift;
  map.stretches.push_back({terrain, "", map.x0, map.x1(), rows[0][0]});
  demo.setCourse(map);
  /// a map resampled off the env's own nodes would misplace every vertical face, and the scans with it
  double mapError = 0.0;
  for (const auto& probe : probes) mapError = std::max(mapError, std::abs(demo.heightMap()->getHeight(probe[0], probe[1] + yShift) - probe[2]));
  RSFATAL_IF(mapError > 1e-5, terrain << ": the dump's 0.02 m nodes are not the env map's own (heights between them differ by up to " << mapError
                                      << " m), so the replay cannot be compared; dump a terrain built on 0.02 m nodes, such as HOLES")
  const auto state = [&](int k) { robot->setState(rows[k].head(gcDim), rows[k].segment(gcDim, gvDim)); };
  vx = rows[0][base + kObDim];
  wz = rows[0][base + kObDim + 1];

  const std::vector<std::pair<std::string, std::pair<int, int>>> blocks{
      {"proprio", {0, kObHead}}, {"grid", {kObHead, kGridDim}}, {"tire lines", {kTireAt, 2 * kTirePoints}}, {"command", {kObDim, 2}},
      {"estimate", {kObDim + 2, p.estDim}}, {"action", {inputDim, kJoints}}};
  std::vector<double> worst(blocks.size(), 0.0);
  std::vector<int> worstStep(blocks.size(), 0), worstIndex(blocks.size(), 0);
  state(0);
  demo.restart();
  for (int k = 0; k < steps; k++) {
    state(k);
    demo.control(vx, wz);
    Eigen::VectorXd mine(inputDim + kJoints);
    mine << demo.actorInput(), demo.action();
    const Eigen::VectorXd diff = (mine - rows[k].tail(inputDim + kJoints)).cwiseAbs();
    for (size_t b = 0; b < blocks.size(); b++) {
      if (blocks[b].second.second == 0) continue;
      Eigen::Index at;
      const double m = diff.segment(blocks[b].second.first, blocks[b].second.second).maxCoeff(&at);
      if (m > worst[b]) { worst[b] = m; worstStep[b] = k; worstIndex[b] = int(at); }
    }
  }
  bool pass = true;
  std::cout << terrain << " level " << level << ", command " << vx << " m/s " << wz << " rad/s (" << p.label << ", " << steps
            << " steps), max |demo - training| of the normalized actor input and the action:" << std::endl;
  for (size_t b = 0; b < blocks.size(); b++) {
    if (blocks[b].second.second == 0) continue;
    pass = pass && worst[b] <= tolerance;
    std::cout << "  " << blocks[b].first << ": " << worst[b] << " (step " << worstStep[b] << ", entry " << worstIndex[b] << ")" << std::endl;
  }

  state(0);
  demo.restart();
  double drift1 = 0.0, driftAll = 0.0;
  for (int k = 1; k < steps; k++) {
    demo.control(vx, wz);
    for (int s = 0, n = demo.substeps(); s < n; s++) {
      demo.applyPd();
      world.integrate();
    }
    const double drift = (robot->getGeneralizedCoordinate().e().head(3) - rows[k].head(3)).norm();
    if (k * p.conDt <= 1.0) drift1 = std::max(drift1, drift);
    driftAll = std::max(driftAll, drift);
  }
  std::cout << "  closed loop: base drift from training " << drift1 << " m within 1 s, " << driftAll << " m over " << steps * p.conDt << " s; the base ends at x "
            << robot->getGeneralizedCoordinate()[0] << " m, training's at " << rows.back()[0] << " m" << (demo.fallen() ? " (fallen)" : "") << std::endl;
  std::cout << (pass ? "PASS" : "FAIL") << " at tolerance " << tolerance << std::endl;
  return pass ? 0 : 1;
}
