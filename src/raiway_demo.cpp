// Raiway, a wheel-legged biped, crosses one obstacle with the parkour expert trained for it. The viewer's Controls window
// chooses the obstacle, its size and the command: a goal past the obstacle, or in velocity mode the window's sliders and
// the arrow keys, held on this display or sent by web/keys.py from another computer.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>

#include "example_resources.hpp"
#include "raisim/RaisimServer.hpp"
#include "raiway_core.hpp"
#include "rayrai_tcp_viewer_hint.hpp"

/// after Eigen, whose enumerators X.h's macros would rename
#ifdef RAIWAY_X11
#include <X11/Xlib.h>
#include <X11/keysym.h>
#undef Success
#undef None
#undef Status
#undef Bool
#undef Always
#endif

namespace {

using namespace raiway;

/// Arrow or WASD keys held anywhere on this X display drive the robot like a joystick; R resets.
class HeldKeys {
 public:
  struct State {
    double forward = 0.0, turn = 0.0;
    bool reset = false;
  };

  HeldKeys() {
#ifdef RAIWAY_X11
    display_ = XOpenDisplay(nullptr);
    if (!display_) {
      std::cout << "no X display: the sliders alone give the command" << std::endl;
      return;
    }
    for (auto& [sym, code] : keys_) code = XKeysymToKeycode(display_, sym);
    std::cout << "hold up/down or W/S to drive, left/right or A/D to turn, anywhere on this display; R resets" << std::endl;
#else
    std::cout << "built without X11: the sliders alone give the command" << std::endl;
#endif
  }

  State poll() {
    State state;
#ifdef RAIWAY_X11
    if (!display_) return state;
    char map[32];
    XQueryKeymap(display_, map);
    auto down = [&](size_t i) { return (map[keys_[i].second / 8] >> (keys_[i].second % 8)) & 1; };
    state.forward = double(down(0) || down(4)) - double(down(1) || down(5));
    state.turn = double(down(2) || down(6)) - double(down(3) || down(7));
    const bool resetDown = down(8);
    state.reset = resetDown && !resetWasDown_;
    resetWasDown_ = resetDown;
#endif
    return state;
  }

 private:
#ifdef RAIWAY_X11
  Display* display_ = nullptr;
  std::array<std::pair<KeySym, KeyCode>, 9> keys_{{{XK_Up, 0}, {XK_Down, 0}, {XK_Left, 0}, {XK_Right, 0},
                                                   {XK_w, 0}, {XK_s, 0}, {XK_a, 0}, {XK_d, 0}, {XK_r, 0}}};
#endif
  bool resetWasDown_ = false;
};

/// Held keys sent by web/keys.py over UDP as "forward turn reset" lines, for a viewer on another computer.
class KeyLink {
 public:
  explicit KeyLink(int port) {
    if (port <= 0) return;
    socket_ = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    address.sin_port = htons(uint16_t(port));
    if (socket_ < 0 || bind(socket_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
      std::cout << "UDP port " << port << " is taken: no remote keys" << std::endl;
      if (socket_ >= 0) close(socket_);
      socket_ = -1;
      return;
    }
    fcntl(socket_, F_SETFL, O_NONBLOCK);
    std::cout << "remote keys: run web/keys.py <this host> " << port << " on the viewer's computer" << std::endl;
  }
  ~KeyLink() { if (socket_ >= 0) close(socket_); }

  HeldKeys::State poll() {
    HeldKeys::State state;
    if (socket_ < 0) return state;
    char buffer[64];
    sockaddr_in from{};
    socklen_t fromLength = sizeof(from);
    ssize_t length;
    while ((length = recvfrom(socket_, buffer, sizeof(buffer) - 1, 0, reinterpret_cast<sockaddr*>(&from), &fromLength)) > 0) {
      buffer[length] = 0;
      int reset = 0;
      if (std::sscanf(buffer, "%lf %lf %d", &forward_, &turn_, &reset) == 3) {
        resetHeld_ = reset != 0;
        received_ = std::chrono::steady_clock::now();
        if (!announced_) {
          std::cout << "keys from " << inet_ntoa(from.sin_addr) << std::endl;
          announced_ = true;
        }
      }
    }
    /// a client that stopped sending, or lost its network, releases its keys after half a second
    if (std::chrono::steady_clock::now() - received_ > std::chrono::milliseconds(500)) return state;
    state.forward = std::clamp(forward_, -1.0, 1.0);
    state.turn = std::clamp(turn_, -1.0, 1.0);
    state.reset = resetHeld_ && !resetWasHeld_;
    resetWasHeld_ = resetHeld_;
    return state;
  }

 private:
  int socket_ = -1;
  double forward_ = 0.0, turn_ = 0.0;
  bool resetHeld_ = false, resetWasHeld_ = false, announced_ = false;
  std::chrono::steady_clock::time_point received_{};
};

/// --headless <task> <seconds> [size m] follows the goal; --headless-velocity <task> <seconds> [size m] [vx m/s] drives straight at vx. Prints how each episode ended.
int runHeadless(raisim::World& world, RaiwayDemo& demo, CommandMode mode, int argc, char* argv[]) {
  RSFATAL_IF(argc < 4 || argc > (mode == CommandMode::kGoal ? 5 : 6),
             "usage: raiway_demo --headless <jumpup|gap|jumpdown> <seconds> [size m], or --headless-velocity <jumpup|gap|jumpdown> <seconds> [size m] [vx m/s]")
  const std::string task = argv[2];
  const ObstacleKind& kind = obstacleKind(task);
  const double seconds = std::stod(argv[3]);
  const double size = argc > 4 ? std::stod(argv[4]) : kind.size(kSceneDifficulty);
  const double vx = mode == CommandMode::kVelocity && argc > 5 ? std::stod(argv[5]) : kTrainedSpeedMin;
  demo.setCommandMode(mode);
  demo.setCourse(expertCourse(task, size));
  const int steps = int(std::lround(seconds / demo.policy().conDt));
  std::array<int, 4> ends{};
  int passes = 0, fellAfterPass = 0;
  bool passed = false;
  for (int step = 0; step < steps; step++) {
    demo.control(vx, 0.0);
    for (int k = 0, n = demo.substeps(); k < n; k++) {
      demo.applyPd();
      world.integrate();
    }
    const bool ended = demo.checkEpisode();
    if (ended) {
      ends[int(demo.lastEpisodeEnd())]++;
      fellAfterPass += passed && demo.lastEpisodeEnd() == EpisodeEnd::kFall;
    } else {
      passes += demo.passed() && !passed;
    }
    passed = !ended && demo.passed();
  }
  std::cout << task << " expert, " << kind.quantity << " " << size << " m, ";
  if (mode == CommandMode::kGoal)
    std::cout << "goal: " << ends[int(EpisodeEnd::kFinish)] << " reached the goal, " << ends[int(EpisodeEnd::kFall)] << " fell, " << ends[int(EpisodeEnd::kTimeout)]
              << " timed out, " << ends[int(EpisodeEnd::kLeftMap)] << " left the map in " << seconds << " s" << std::endl;
  else
    std::cout << "velocity (" << vx << ", 0): " << passes << " passed, " << ends[int(EpisodeEnd::kFall)] << " fell (" << fellAfterPass << " after passing), "
              << ends[int(EpisodeEnd::kLeftMap)] << " left the map in " << seconds << " s" << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  const std::string first = argc > 1 ? argv[1] : "";
  const bool headless = first == "--headless" || first == "--headless-velocity";
  bool lan = false;
  int port = 8080, keyPort = 8081;
  for (int i = 1; i < argc; i++) {
    if (std::string(argv[i]) == "--lan") lan = true;
    else if (std::string(argv[i]) == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (std::string(argv[i]) == "--key-port" && i + 1 < argc) keyPort = std::stoi(argv[++i]);
  }
  raisim::World world(rsc + "/raiway.rscene");
  if (headless) {
    RaiwayDemo demo(rsc, world);
    return runHeadless(world, demo, first == "--headless" ? CommandMode::kGoal : CommandMode::kVelocity, argc, argv);
  }

  raisim::RaisimServer server(&world);
  RaiwayDemo demo(rsc, world, [&server](bool locked) {
    if (locked) server.lockVisualizationServerMutex();
    else server.unlockVisualizationServerMutex();
  });
  /// velocity mode's sliders span training's command range
  const double yawRate = demo.policy().maxYawRate;
  const size_t vxSlider = server.addSlider("Velocity mode: forward speed vx [m/s]", -kTrainedSpeedMax, kTrainedSpeedMax, 0.0);
  const size_t wzSlider = server.addSlider("Velocity mode: yaw rate wz [rad/s]", -yawRate, yawRate, 0.0);
  const size_t keyVxSlider = server.addSlider("Key forward speed [m/s]", 0.0, kTrainedSpeedMax, kTrainedSpeedMin);
  const size_t keyWzSlider = server.addSlider("Key yaw rate [rad/s]", 0.0, yawRate, yawRate);
  const size_t resetSlider = server.addSlider("Reset (move to reset)", 0.0, 1.0, 0.0);
  const size_t sceneSlider = server.addSlider("Scene (0 jumpup, 1 gap, 2 jumpdown)", 0.0, double(kSceneTasks.size() - 1), 0.0);
  const size_t modeSlider = server.addSlider("Command (0 goal, 1 velocity)", 0.0, 1.0, 0.0);
  /// one size slider per expert, over its training range, in centimetres once settled
  std::vector<size_t> sizeSliders;
  std::vector<int> applied{0, int(CommandMode::kGoal)};
  for (const auto& task : kSceneTasks) {
    const ObstacleKind& kind = obstacleKind(task);
    std::string label = kind.quantity + ", " + task + " [m]";
    label[0] = char(std::toupper(label[0]));
    sizeSliders.push_back(server.addSlider(label, kind.minSize(), kind.maxSize(), kind.size(kSceneDifficulty)));
    applied.push_back(int(std::lround(100.0 * kind.size(kSceneDifficulty))));
  }
  server.setBindLoopbackOnly(!lan);
  server.launchServer(port);
  server.focusOn(demo.robot());
  raisim_examples::warnIfNoClientConnected(server);
  auto* scanVisual = server.addInstancedVisuals("scan points", raisim::Shape::Sphere, {0.03, 0.03, 0.03}, {1.0, 0.4, 0.1, 1.0}, {1.0, 0.4, 0.1, 1.0});
  scanVisual->resize(demo.scanPoints().size());
  auto* goalVisual = server.addVisualSphere("goal", 0.08, 0.1, 0.85, 0.3, 0.9);

  using Clock = std::chrono::steady_clock;
  std::vector<int> pending = applied;
  Clock::time_point changed = Clock::now();
  double lastReset = server.getSlider(resetSlider);
  HeldKeys keys;
  KeyLink keyLink(keyPort);
  int tick = 0;
  bool controlDue = true;
  for (;;) {
    RS_TIMED_LOOP(int(1e6 * world.getTimeStep()))
    /// a held key, local or remote, overrides the vx/wz sliders; released, the sliders' command returns
    HeldKeys::State held = keys.poll();
    const HeldKeys::State remote = keyLink.poll();
    if (remote.forward != 0.0 || remote.turn != 0.0) held = remote;
    double vx = server.getSlider(vxSlider), wz = server.getSlider(wzSlider);
    if (held.forward != 0.0 || held.turn != 0.0) {
      vx = held.forward * server.getSlider(keyVxSlider);
      wz = held.turn * server.getSlider(keyWzSlider);
    }
    if (held.reset || remote.reset) demo.reset();
    /// a dragged slider settles for half a second before its scene, command mode or obstacle is rebuilt
    std::vector<int> wanted{int(std::lround(server.getSlider(sceneSlider))), int(std::lround(server.getSlider(modeSlider)))};
    for (size_t slider : sizeSliders) wanted.push_back(int(std::lround(100.0 * server.getSlider(slider))));
    if (wanted != pending) { pending = wanted; changed = Clock::now(); }
    if (Clock::now() - changed > std::chrono::milliseconds(500)) {
      const int expert = pending[0];
      const bool modeChanged = pending[1] != applied[1];
      const bool courseChanged = pending[0] != applied[0] || pending[2 + expert] != applied[2 + expert];
      if (modeChanged || courseChanged) {
        applied = pending;
        if (modeChanged) {
          demo.setCommandMode(CommandMode(applied[1]));
          std::cout << kCommandModes[applied[1]] << " command" << std::endl;
        }
        if (courseChanged) {
          const ObstacleKind& kind = obstacleKind(kSceneTasks[expert]);
          const double size = applied[2 + expert] / 100.0;
          demo.setCourse(expertCourse(kind.task, size));
          std::cout << kind.task << " expert, " << kind.quantity << " " << size << " m" << std::endl;
        }
        controlDue = true;
        tick = 0;
      }
    }
    const double resetValue = server.getSlider(resetSlider);
    if (resetValue != lastReset) {
      lastReset = resetValue;
      demo.reset();
    }
    if (controlDue) {
      demo.control(vx, wz);
      for (size_t i = 0; i < demo.scanPoints().size(); i++) scanVisual->setPosition(i, demo.scanPoints()[i]);
      /// the goal floats at the axle height of a robot standing on its floor; in velocity mode it is parked under the map
      const bool goalMode = demo.commandMode() == CommandMode::kGoal;
      const Eigen::Vector2d goal = demo.goal();
      goalVisual->setPosition(goal[0], goal[1], goalMode ? demo.course().topAt(goal[0]) + kWheelRadius : -10.0);
      controlDue = false;
    }
    demo.applyPd();
    const double before = world.getWorldTime();
    server.integrateWorldThreadSafe();
    if (world.getWorldTime() == before) continue;
    if (++tick % demo.substeps() == 0) {
      demo.checkEpisode();
      controlDue = true;
    }
  }
}
