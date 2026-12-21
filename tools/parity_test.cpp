// raiway_parity <dump.txt> [tolerance]: runs the episode of a training rollout (tools/parity_dump.py) again in the demo.
// The demo builds the dump's patch, then steps it twice: replaying the dump's actions, which isolates the environment
// and physics, and closed loop on its own policy's actions, as the page runs. Each prints the largest difference of the
// normalized observation by block, the action and the base pose from the dump's, and when each reaches the final zone and
// ends; it passes when the observation and action stay within the tolerance and the episode ends alike, in the replay
// and, for a dump of a float64 actor, in the closed loop.

#include <fstream>
#include <iomanip>

#include "example_resources.hpp"
#include "raiway_core.hpp"

using namespace raiway;

namespace {

struct Dump {
  std::string track, cause, precision;
  int level = 0, random = 0, seed = 0, steps = 0, failed = 0, timeout = 0, success = 0;
  Eigen::VectorXd extent{6};
  std::vector<Eigen::VectorXd> rows;
};

Dump readDump(const char* file) {
  std::ifstream in(file);
  RSFATAL_IF(!in, "cannot open " << file)
  Dump d;
  std::string key;
  int cols = 0;
  in >> key >> d.track >> d.level >> d.random >> d.seed >> d.precision >> key;
  for (int k = 0; k < 6; k++) in >> d.extent[k];
  in >> key >> d.steps >> d.failed >> d.timeout >> d.success >> d.cause >> key >> d.steps >> cols;
  RSFATAL_IF(!in || key != "steps", file << ": not a parity dump")
  d.rows.assign(d.steps, Eigen::VectorXd(cols));
  for (auto& row : d.rows)
    for (int c = 0; c < cols; c++) in >> row[c];
  RSFATAL_IF(!in, file << ": truncated")
  return d;
}

constexpr int kGc = Controller::gcDim_, kGv = Controller::gvDim_, kOb = Env::getObDim(), kAct = Env::getActionDim(), kInfo = Env::episodeInfoDim_;

struct Worst {
  double value = 0.0, tolerance = 0.0;
  int step = 0, entry = 0, firstOver = -1;
  void update(const Eigen::VectorXd& diff, int k) {
    Eigen::Index at;
    const double m = diff.size() ? diff.maxCoeff(&at) : 0.0;
    if (m > value) { value = m; step = k; entry = int(at); }
    if (m > tolerance && firstOver < 0) firstOver = k;
  }
};

struct Run {
  std::vector<std::pair<std::string, Worst>> blocks;
  int steps = 0;
  End end = End::kRunning;
  Controller::FailCause cause = Controller::FAIL_NONE;
  double reachedAt = -1.0;
};

/// one episode on the dump's patch, stepping the dump's actions when replaying and the demo's own otherwise
Run runEpisode(UmvDemo& demo, const Dump& d, int track, bool replay, double tolerance) {
  demo.setPatch({track, d.level, d.random != 0, unsigned(d.seed)});
  Run run;
  const std::vector<std::pair<std::string, std::pair<int, int>>> spans{
      {"joint state", {0, Controller::standAt_ - 6}}, {"base twist and gravity", {Controller::standAt_ - 6, 6}}, {"stand flag", {Controller::standAt_, 1}},
      {"scan heights", {Controller::scanHeightAt_, Controller::scanN_}}, {"scan labels", {Controller::scanSemanticAt_, Controller::scanN_}},
      {"last action", {Controller::lastActionAt_, kAct}}};
  for (const auto& s : spans) run.blocks.push_back({"observation, " + s.first, {}});
  run.blocks.push_back({"action", {}});
  run.blocks.push_back({"base position [m]", {}});
  run.blocks.push_back({"base quaternion", {}});
  for (auto& block : run.blocks) block.second.tolerance = tolerance;
  const int steps = int(d.rows.size());
  for (int k = 0; k < steps; k++) {
    const Eigen::VectorXd& row = d.rows[k];
    demo.act();
    const Eigen::VectorXd ob = demo.normalizedObservation().cast<double>();
    const Eigen::VectorXd diff = (ob - row.segment(kGc + kGv, kOb)).cwiseAbs();
    for (size_t b = 0; b < spans.size(); b++) run.blocks[b].second.update(diff.segment(spans[b].second.first, spans[b].second.second), k);
    run.blocks[spans.size()].second.update((demo.action().cast<double>() - row.segment(kGc + kGv + kOb, kAct)).cwiseAbs(), k);
    const Eigen::VectorXd& gc = demo.controller().gc_;
    run.blocks[spans.size() + 1].second.update((gc.head(3) - row.head(3)).cwiseAbs(), k);
    run.blocks[spans.size() + 2].second.update((gc.segment(3, 4) - row.segment(3, 4)).cwiseAbs(), k);
    const Eigen::VectorXf action = replay ? Eigen::VectorXf(row.segment(kGc + kGv + kOb, kAct).cast<float>()) : demo.action();
    const End end = demo.stepEpisode(action);
    run.steps = k + 1;
    if (end != End::kRunning) {
      run.end = end;
      run.cause = demo.controller().failCause();
      break;
    }
  }
  run.reachedAt = demo.reachedFinal() ? demo.timeToFinal() : -1.0;
  return run;
}

std::string endName(End end, Controller::FailCause cause) {
  return end == End::kFailed ? std::string("failed (") + UmvDemo::failName(cause) + ")" : end == End::kTimeOut ? "timed out" : "still running";
}

}  // namespace

int main(int argc, char* argv[]) {
  RSFATAL_IF(argc < 2, "usage: raiway_parity <dump.txt> [tolerance]")
  const double tolerance = argc > 2 ? std::stod(argv[2]) : 1e-4;
  const Dump d = readDump(argv[1]);
  RSFATAL_IF(d.rows.empty() || d.rows[0].size() != kGc + kGv + kOb + kAct + kInfo, argv[1] << ": the dump's columns disagree with the environment's dimensions")

  UmvDemo demo(exampleRscPath(argv[0], "raiway"));
  const auto& tracks = demo.tracks();
  const auto it = std::find(tracks.begin(), tracks.end(), Terrain::fromName(d.track));
  RSFATAL_IF(it == tracks.end(), d.track << " is not among the policy's tracks")
  const int track = int(it - tracks.begin());

  std::cout << std::setprecision(3) << d.track << " level " << d.level << (d.random ? ", random seed " + std::to_string(d.seed) : ", regular") << ", "
            << d.rows.size() << " steps in training, its actor in " << d.precision << std::endl;
  demo.setPatch({track, d.level, d.random != 0, unsigned(d.seed)});
  const Terrain& t = demo.terrain();
  const auto [low, high] = std::minmax_element(t.heights.begin(), t.heights.end());
  Eigen::VectorXd extent(6);
  extent << t.xAt(0), t.xAt(t.nx - 1), t.yAt(0), t.yAt(t.ny - 1), *low, *high;
  const double extentError = (extent - d.extent).cwiseAbs().maxCoeff();
  std::cout << "  patch extent and height range differ by " << extentError << " m" << std::endl;

  double trainingReached = -1.0;
  for (const auto& row : d.rows)
    if (row[row.size() - 2] > 0.0) { trainingReached = row[row.size() - 5]; break; }
  const End trainingEnd = d.failed ? End::kFailed : d.timeout ? End::kTimeOut : End::kRunning;
  const std::string trainingEndName = d.failed ? "failed (" + d.cause + ")" : d.timeout ? "timed out" : "still running";
  bool pass = extentError <= 1e-9;
  /// a float32 actor rounds otherwise than the demo's float64 one, and the policy's episodes amplify that past any tolerance
  const bool closedLoopComparable = d.precision == "float64";
  for (bool replay : {true, false}) {
    const Run run = runEpisode(demo, d, track, replay, tolerance);
    std::cout << "  " << (replay ? "replaying training's actions" : "closed loop on the demo's policy") << ": max |demo - training| over " << run.steps << " steps"
              << (replay || closedLoopComparable ? "" : " (for information: the dump's actor is float32; dump with --float64 to compare a closed loop)") << std::endl;
    for (const auto& [name, worst] : run.blocks)
      std::cout << "    " << std::left << std::setw(38) << name << std::right << std::scientific << worst.value << std::defaultfloat << "  (step " << worst.step
                << ", entry " << worst.entry << ")"
                << (worst.firstOver >= 0 ? ", past the tolerance from step " + std::to_string(worst.firstOver) : "") << std::endl;
    std::cout << "    final zone reached at " << run.reachedAt << " s (training " << trainingReached << " s); ended after " << run.steps << " steps, "
              << endName(run.end, run.cause) << " (training " << d.rows.size() << ", " << trainingEndName << ")" << std::endl;
    double observation = 0.0;
    for (size_t b = 0; b + 3 < run.blocks.size(); b++) observation = std::max(observation, run.blocks[b].second.value);
    const double action = run.blocks[run.blocks.size() - 3].second.value;
    const bool sameEnd = run.end == trainingEnd && run.steps == int(d.rows.size()) && std::abs(run.reachedAt - trainingReached) < 1e-6;
    if (replay || closedLoopComparable) pass = pass && observation <= tolerance && action <= tolerance && sameEnd;
  }
  std::cout << (pass ? "PASS" : "FAIL") << " at tolerance " << tolerance << std::endl;
  return pass ? 0 : 1;
}
