// Raiway, a wheel-legged biped, crosses one obstacle with the parkour expert trained for it, following a goal past it.
// The viewer's Controls window chooses the obstacle and its size; R, held on this display or sent by web/keys.py from
// another computer, resets.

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

/// --headless <task> <seconds> [size m]: runs one expert's obstacle and prints how each episode ended.
int runHeadless(raisim::World& world, RaiwayDemo& demo, int argc, char* argv[]) {
  RSFATAL_IF(argc < 4 || argc > 5, "usage: raiway_demo --headless <jumpup|gap|jumpdown|crawl> <seconds> [size m]")
  const std::string task = argv[2];
  const ObstacleKind& kind = obstacleKind(task);
  const double seconds = std::stod(argv[3]);
  const double size = argc > 4 ? std::stod(argv[4]) : kind.size(kSceneDifficulty);
  demo.setCourse(expertCourse(task, size));
  const int steps = int(std::lround(seconds / demo.policy().conDt));
  std::array<int, 4> ends{};
  for (int step = 0; step < steps; step++) {
    demo.control(0.0, 0.0);
    for (int k = 0, n = demo.substeps(); k < n; k++) {
      demo.applyPd();
      world.integrate();
    }
    if (demo.checkEpisode()) ends[int(demo.lastEpisodeEnd())]++;
  }
  std::cout << task << " expert, " << kind.quantity << " " << size << " m: " << ends[int(EpisodeEnd::kFinish)] << " reached the goal, "
            << ends[int(EpisodeEnd::kFall)] << " fell, " << ends[int(EpisodeEnd::kTimeout)] << " timed out, " << ends[int(EpisodeEnd::kLeftMap)]
            << " left the map in " << seconds << " s" << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
  const std::string rsc = exampleRscPath(argv[0], "raiway");
  const bool headless = argc > 1 && std::string(argv[1]) == "--headless";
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
    return runHeadless(world, demo, argc, argv);
  }

  raisim::RaisimServer server(&world);
  RaiwayDemo demo(rsc, world, [&server](bool locked) {
    if (locked) server.lockVisualizationServerMutex();
    else server.unlockVisualizationServerMutex();
  });
  const size_t resetSlider = server.addSlider("Reset (move to reset)", 0.0, 1.0, 0.0);
  const size_t sceneSlider = server.addSlider("Scene (0 jumpup, 1 gap, 2 jumpdown, 3 crawl)", 0.0, double(kSceneTasks.size() - 1), 0.0);
  /// one size slider per expert, over its training range, in centimetres once settled
  std::vector<size_t> sizeSliders;
  std::vector<int> applied{0};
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
    if (keys.poll().reset || keyLink.poll().reset) demo.reset();
    /// a dragged slider settles for half a second before its scene or obstacle is rebuilt
    std::vector<int> wanted{int(std::lround(server.getSlider(sceneSlider)))};
    for (size_t slider : sizeSliders) wanted.push_back(int(std::lround(100.0 * server.getSlider(slider))));
    if (wanted != pending) { pending = wanted; changed = Clock::now(); }
    if (Clock::now() - changed > std::chrono::milliseconds(500)) {
      const int expert = pending[0];
      if (pending[0] != applied[0] || pending[1 + expert] != applied[1 + expert]) {
        applied = pending;
        const ObstacleKind& kind = obstacleKind(kSceneTasks[expert]);
        const double size = applied[1 + expert] / 100.0;
        demo.setCourse(expertCourse(kind.task, size));
        std::cout << kind.task << " expert, " << kind.quantity << " " << size << " m" << std::endl;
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
      demo.control(0.0, 0.0);
      for (size_t i = 0; i < demo.scanPoints().size(); i++) scanVisual->setPosition(i, demo.scanPoints()[i]);
      /// the goal floats at the axle height of a robot standing on its floor
      goalVisual->setPosition(demo.goal()[0], demo.goal()[1], demo.course().topAt(demo.goal()[0]) + kWheelRadius);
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
