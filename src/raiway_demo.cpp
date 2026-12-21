// Raiway races a UMV parkour track to its final zone with no command, as the training tester runs it: the environment's own
// RaisimServer shows it to rayrai_tcp_viewer, whose Controls window picks the track, its level and a random patch's seed.

#include <chrono>

#include "example_resources.hpp"
#include "raiway_core.hpp"

namespace {

using namespace raiway;

/// an ended episode stays in view this long before the next starts
constexpr double kHold = 1.5;

std::string describe(const UmvDemo& demo) {
  const Patch& p = demo.patch();
  char text[160];
  std::snprintf(text, sizeof(text), "%s level %d, %s: path %.1f m, episode %.1f s", UmvDemo::trackName(demo.tracks()[p.track]).c_str(), p.level,
                p.random ? ("random seed " + std::to_string(p.seed)).c_str() : "regular", demo.pathLength(), demo.episodeLength());
  return text;
}

std::string outcome(const UmvDemo& demo) {
  char text[160], reached[48] = "not reached";
  if (demo.reachedFinal()) std::snprintf(reached, sizeof(reached), "reached at %.2f s", demo.timeToFinal());
  std::snprintf(text, sizeof(text), "%s at %.2f s, final zone %s", demo.end() == End::kFailed ? UmvDemo::failName(demo.controller().failCause()) : "timed out",
                demo.episodeTime(), reached);
  return text;
}

/// --headless <track> <level> [seed]: one episode on the regular patch, or on the seed's random one, and how it ended
int runHeadless(UmvDemo& demo, int argc, char* argv[]) {
  RSFATAL_IF(argc < 4 || argc > 5, "usage: raiway_demo --headless <track, e.g. STAIRS> <level 0-9> [seed of a random patch]")
  const auto& tracks = demo.tracks();
  const auto it = std::find_if(tracks.begin(), tracks.end(), [&](auto type) { return UmvDemo::trackName(type) == argv[2]; });
  RSFATAL_IF(it == tracks.end(), argv[2] << " is not one of the policy's tracks")
  demo.setPatch({int(it - tracks.begin()), std::stoi(argv[3]), argc == 5, argc == 5 ? unsigned(std::stoul(argv[4])) : 1u});
  while (demo.stepEpisode(demo.act()) == End::kRunning) {}
  std::cout << describe(demo) << ": " << outcome(demo) << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  if (argc > 1 && std::string(argv[1]) == "--headless") {
    UmvDemo demo(rsc);
    return runHeadless(demo, argc, argv);
  }
  UmvDemo demo(rsc, true);
  Env& env = demo.env();
  std::string trackList;
  for (size_t k = 0; k < demo.tracks().size(); k++) trackList += (k ? " " : "") + std::to_string(k) + " " + UmvDemo::trackName(demo.tracks()[k]);
  std::cout << "tracks: " << trackList << std::endl;
  const size_t trackSlider = env.addSlider("Track (see the terminal)", 0.0, double(demo.tracks().size() - 1), 0.0);
  const size_t levelSlider = env.addSlider("Level", 0.0, double(demo.levels() - 1), 0.0);
  const size_t randomSlider = env.addSlider("Random patch (0 regular, 1 random)", 0.0, 1.0, 0.0);
  const size_t seedSlider = env.addSlider("Seed of the random patch", 1.0, 1000.0, 1.0);
  const size_t resetSlider = env.addSlider("Reset (move to reset)", 0.0, 1.0, 0.0);
  std::cout << describe(demo) << std::endl;

  using Clock = std::chrono::steady_clock;
  Patch pending = demo.patch();
  Clock::time_point changed = Clock::now();
  double lastReset = env.getSlider(resetSlider);
  for (;;) {
    RS_TIMED_LOOP(int(1e6 * demo.controlDt()))
    const Patch wanted{int(std::lround(env.getSlider(trackSlider))), int(std::lround(env.getSlider(levelSlider))), env.getSlider(randomSlider) > 0.5,
                       unsigned(std::lround(env.getSlider(seedSlider)))};
    /// a dragged slider settles for half a second before the patch is rebuilt
    if (!(wanted == pending)) {
      pending = wanted;
      changed = Clock::now();
    }
    if (!(pending == demo.patch()) && Clock::now() - changed > std::chrono::milliseconds(500)) {
      demo.setPatch(pending);
      std::cout << describe(demo) << std::endl;
    }
    if (env.getSlider(resetSlider) != lastReset) {
      lastReset = env.getSlider(resetSlider);
      demo.reset();
    }
    const bool running = demo.end() == End::kRunning;
    demo.tick(kHold);
    if (running && demo.end() != End::kRunning) std::cout << "  " << outcome(demo) << std::endl;
  }
}
