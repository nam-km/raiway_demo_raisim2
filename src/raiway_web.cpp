// Raiway in the browser: RaiSim and the policy run in WebAssembly on the page and Rayrai draws them on its canvas.
// The panel and held arrow/WASD keys give the velocity command; the panel also chooses terrain, level and policy,
// or one parkour expert's obstacle and its size, where the expert follows a goal past it.

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "raiway_core.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif
#include "rayrai/example_common.hpp"

using namespace raiway;

namespace {

/// a stalled tab or a slow frame costs simulated time instead of making the next frame catch up
constexpr double kMaxStepPerFrame = 0.1;
constexpr double kPlotSeconds = 5.0, kRegionSeconds = 2.0;
constexpr float kPlotWidth = 190.0f, kPlotHeight = 44.0f, kRegionHeight = 100.0f;
/// in CSS pixels
constexpr float kFontSize = 20.0f;
const std::array<std::pair<const char*, ImU32>, 3> kJointGroups{
    {{"hip", IM_COL32(70, 130, 245, 255)}, {"knee", IM_COL32(235, 95, 65, 255)}, {"wheel", IM_COL32(60, 190, 110, 255)}}};

/// the restitution choices; the terrain starts at 0.5, an expert's scene at the experts' 0.65 (cfg.yaml coeff_default)
constexpr std::array<double, 7> kRestitutions{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65};
constexpr int kTerrainRestitution = 5, kCourseRestitution = 6;

/// scene 0 is the terrain, scene k the obstacle of kSceneTasks[k - 1], sized in metres
struct Controls {
  float vx = 0.0f, wz = 0.0f, keyVx = 1.5f, keyWz = 1.0f, levelSlider = 1.0f, level = 1.0f;
  std::vector<float> sizeSlider, size;
  int scene = 0, terrain = 1, policy = 0, restitution = kTerrainRestitution;
  bool paused = false, showScan = false;
};

struct Readout {
  double vx = 0.0, wz = 0.0, realTime = 1.0;
};

/// The last kPlotSeconds of joint velocities, applied and requested torques (rows of 6 each), one sample per control step.
struct JointHistory {
  int length = 2, head = 0, count = 0;
  std::vector<std::array<float, 3 * kJoints>> samples;

  void clear(double controlDt) {
    length = std::max(2, int(std::lround(kPlotSeconds / controlDt)));
    samples.assign(length, {});
    head = count = 0;
  }
  void record(const Eigen::VectorXd& velocity, const Eigen::VectorXd& torque, const Eigen::VectorXd& requested) {
    for (int j = 0; j < kJoints; j++) {
      samples[head][j] = float(velocity[j]);
      samples[head][kJoints + j] = float(torque[j]);
      samples[head][2 * kJoints + j] = float(requested[j]);
    }
    head = (head + 1) % length;
    count = std::min(count + 1, length);
  }
  float at(int row, int k) const { return samples[(head - count + k + length) % length][row]; }
};

/// a light tint of the joint colour for the left leg and a dark shade for the right, so the pair differs in lightness
ImU32 legColor(ImU32 color, int side) {
  ImVec4 c = ImGui::ColorConvertU32ToFloat4(color);
  for (float* v : {&c.x, &c.y, &c.z}) *v = side == 0 ? *v + 0.5f * (1.0f - *v) : 0.62f * *v;
  return ImGui::ColorConvertFloat4ToU32(c);
}

/// The left joint light and the right one dark (legColor); a zero range scales to the data.
void plotJoint(const char* title, const JointHistory& h, int row, ImU32 color, const char* unit, double range) {
  ImGui::BeginGroup();
  ImGui::TextUnformatted(title);
  const ImVec2 p = ImGui::GetCursorScreenPos();
  ImGui::Dummy(ImVec2(kPlotWidth, kPlotHeight));
  if (range <= 0.0) {
    range = 1.0;
    for (int k = 0; k < h.count; k++) range = std::max({range, std::abs(double(h.at(row, k))), std::abs(double(h.at(row + 3, k)))});
    range = std::ceil(range);
  }
  ImDrawList* draw = ImGui::GetWindowDrawList();
  const float mid = p.y + 0.5f * kPlotHeight;
  draw->AddRectFilled(p, ImVec2(p.x + kPlotWidth, p.y + kPlotHeight), IM_COL32(255, 255, 255, 14), 3.0f);
  draw->AddLine(ImVec2(p.x, mid), ImVec2(p.x + kPlotWidth, mid), IM_COL32(255, 255, 255, 40));
  std::vector<ImVec2> line(h.count);
  for (int side = 0; side < 2; side++) {
    for (int k = 0; k < h.count; k++) {
      const double value = std::clamp(h.at(row + 3 * side, k) / range, -1.0, 1.0);
      line[k] = ImVec2(p.x + kPlotWidth * float(h.length - h.count + k) / float(h.length - 1), mid - 0.5f * kPlotHeight * float(value));
    }
    draw->AddPolyline(line.data(), h.count, legColor(color, side), ImDrawFlags_None, 1.5f);
  }
  char scale[32];
  std::snprintf(scale, sizeof(scale), "\xC2\xB1%.0f %s", range, unit);
  draw->AddText(ImGui::GetFont(), 0.85f * ImGui::GetFontSize(), ImVec2(p.x + 3.0f, p.y + 1.0f), IM_COL32(255, 255, 255, 120), scale);
  ImGui::EndGroup();
}

/// TQ RoboDrive ILM 115x25 (star-serial) behind Raiway's 7.15:1 reducer, on the 16s pack's 57-65 V bus
struct Motor {
  double torqueConstant = 0.281, terminalResistance = 0.14, peakTorque = 12.7, gearRatio = 7.15, busLow = 57.0, busHigh = 65.0;
  /// field-oriented control reaches a line-to-line peak of the bus voltage, sqrt(3) x the (2/3) kt phase back-EMF
  double speedPerVolt() const { return 1.0 / (std::sqrt(3.0) * 2.0 / 3.0 * torqueConstant); }
  /// the line-to-line drop of the phase current over half the terminal resistance, per motor N·m
  double voltsPerTorque() const { return std::sqrt(3.0) * 0.5 * terminalResistance / torqueConstant; }
  double peakJointTorque() const { return peakTorque * gearRatio; }
  /// the EM-MOR at a joint: the bus voltage band of the motor equation cut by the peak torque
  bool inside(double jointSpeed, double jointTorque, double bus) const {
    const double torque = jointTorque / gearRatio, volts = jointSpeed * gearRatio / speedPerVolt() + torque * voltsPerTorque();
    return std::abs(torque) <= 1.01 * peakTorque && std::abs(volts) <= 1.01 * bus;
  }
  /// corners of the region in the joint's speed-torque plane
  std::array<std::pair<double, double>, 4> corners(double bus) const {
    const double k = speedPerVolt() / gearRatio, margin = peakTorque * voltsPerTorque(), t = peakJointTorque();
    return {{{k * (-bus - margin), t}, {k * (bus - margin), t}, {k * (bus + margin), -t}, {k * (-bus + margin), -t}}};
  }
};
const Motor kMotor;

/// One joint pair's requested torque against its motors' EM-MOR: the applied torque is clipped at 90 N·m, inside the 91 N·m peak, so only the request shows what the motors could not give.
void plotRegion(const char* title, const JointHistory& h, int joint, ImU32 color, float width) {
  const int requested = 2 * kJoints + joint;
  const int window = std::min(h.count, int(std::lround(kRegionSeconds / kPlotSeconds * h.length)));
  const int first = h.count - window;
  int outside = 0;
  for (int side = 0; side < 2; side++)
    for (int k = first; k < h.count; k++) outside += !kMotor.inside(h.at(joint + 3 * side, k), h.at(requested + 3 * side, k), kMotor.busLow);
  ImGui::BeginGroup();
  ImGui::Text("%s  out %.0f%%", title, window ? 50.0 * outside / window : 0.0);
  const ImVec2 p = ImGui::GetCursorScreenPos();
  ImGui::Dummy(ImVec2(width, kRegionHeight));
  const auto high = kMotor.corners(kMotor.busHigh), low = kMotor.corners(kMotor.busLow);
  const double xRange = 1.15 * high[2].first, yRange = 1.2 * kMotor.peakJointTorque();
  const auto toScreen = [&](double speed, double torque) {
    return ImVec2(p.x + 0.5f * width * (1.0f + float(std::clamp(speed / xRange, -1.0, 1.0))),
                  p.y + 0.5f * kRegionHeight * (1.0f - float(std::clamp(torque / yRange, -1.0, 1.0))));
  };
  ImDrawList* draw = ImGui::GetWindowDrawList();
  draw->AddRectFilled(p, ImVec2(p.x + width, p.y + kRegionHeight), IM_COL32(255, 255, 255, 14), 3.0f);
  draw->AddLine(toScreen(-xRange, 0.0), toScreen(xRange, 0.0), IM_COL32(255, 255, 255, 40));
  draw->AddLine(toScreen(0.0, -yRange), toScreen(0.0, yRange), IM_COL32(255, 255, 255, 40));
  ImVec2 region[4];
  for (int i = 0; i < 4; i++) region[i] = toScreen(low[i].first, low[i].second);
  draw->AddConvexPolyFilled(region, 4, IM_COL32(70, 190, 105, 45));
  draw->AddPolyline(region, 4, IM_COL32(95, 215, 125, 220), ImDrawFlags_Closed, 1.2f);
  for (int i = 0; i < 4; i++) {
    const ImVec2 a = toScreen(high[i].first, high[i].second), b = toScreen(high[(i + 1) % 4].first, high[(i + 1) % 4].second);
    for (float t = 0.0f; t < 1.0f; t += 0.08f)
      draw->AddLine(ImVec2(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t), ImVec2(a.x + (b.x - a.x) * (t + 0.04f), a.y + (b.y - a.y) * (t + 0.04f)),
                    IM_COL32(95, 215, 125, 150));
  }
  for (int side = 0; side < 2; side++)
    for (int k = first; k < h.count; k++) {
      const double speed = h.at(joint + 3 * side, k), torque = h.at(requested + 3 * side, k);
      /// squared, so a point keeps a quarter of its alpha halfway through its kRegionSeconds
      const float life = 1.0f - float(h.count - 1 - k) / float(window);
      const bool inside = kMotor.inside(speed, torque, kMotor.busLow);
      const int alpha = int((inside || side == 0 ? 250.0f : 125.0f) * life * life);
      const ImU32 rgb = inside ? legColor(color, side) & 0x00FFFFFF : IM_COL32(255, 60, 60, 0);
      const ImVec2 q = toScreen(speed, torque);
      draw->AddRectFilled(ImVec2(q.x - 1.2f, q.y - 1.2f), ImVec2(q.x + 1.2f, q.y + 1.2f), rgb | IM_COL32(0, 0, 0, alpha));
    }
  char text[48];
  const float small = 0.85f * ImGui::GetFontSize();
  const ImU32 label = IM_COL32(255, 255, 255, 130);
  std::snprintf(text, sizeof(text), "\xC2\xB1%.0f N\xC2\xB7m", kMotor.peakJointTorque());
  draw->AddText(ImGui::GetFont(), small, ImVec2(p.x + 3.0f, p.y + 1.0f), label, text);
  std::snprintf(text, sizeof(text), "\xC2\xB1%.0f rad/s", kMotor.speedPerVolt() * kMotor.busLow / kMotor.gearRatio);
  draw->AddText(ImGui::GetFont(), small, ImVec2(p.x + width - ImGui::CalcTextSize(text).x * 0.85f - 3.0f, p.y + kRegionHeight - small - 1.0f), label, text);
  ImGui::EndGroup();
}

/// "box height" -> "Box height [m]"
std::string sizeLabel(const ObstacleKind& kind) {
  std::string label = kind.quantity + " [m]";
  label[0] = char(std::toupper(label[0]));
  return label;
}

/// the value of key in a "?a=1&b=2" query string
std::optional<std::string> queryValue(const std::string& query, const std::string& key) {
  size_t at = query.empty() || query[0] != '?' ? 0 : 1;
  while (at < query.size()) {
    const size_t end = std::min(query.find('&', at), query.size()), eq = query.find('=', at);
    if (eq < end && query.compare(at, eq - at, key) == 0) return query.substr(eq + 1, end - eq - 1);
    at = end + 1;
  }
  return std::nullopt;
}

/// Level and size edits reach c.level and c.size only once the slider is released, since every change rebuilds the scene.
void drawPanel(Controls& c, const RaiwayDemo& demo, const Readout& r, const JointHistory& h, bool& reset) {
  ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowBgAlpha(0.85f);
  ImGui::Begin("Raiway", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
  ImGui::Combo("Scene", &c.scene, "terrain\0jumpup expert: step up onto a box\0gap expert: jump a gap\0jumpdown expert: step down off a box\0");
  if (c.scene == 0) {
    ImGui::TextUnformatted("Policy");
    ImGui::SetNextItemWidth(2.0f * kPlotWidth + ImGui::GetStyle().ItemSpacing.x);
    if (ImGui::BeginCombo("##policy", demo.policies()[c.policy].label.c_str())) {
      for (int i = 0; i < int(demo.policies().size()); i++)
        if (ImGui::Selectable(demo.policies()[i].label.c_str(), i == c.policy)) c.policy = i;
      ImGui::EndCombo();
    }
    ImGui::Combo("Terrain", &c.terrain, "flat\0stairs\0steps\0holes\0hurdles\0");
    ImGui::SliderFloat("Terrain level", &c.levelSlider, 0.0f, 1.0f, "%.2f");
    if (ImGui::IsItemDeactivatedAfterEdit()) c.level = c.levelSlider;
  } else {
    const int k = c.scene - 1;
    const ObstacleKind& kind = obstacleKind(kSceneTasks[k]);
    ImGui::SliderFloat(sizeLabel(kind).c_str(), &c.sizeSlider[k], float(kind.minSize()), float(kind.maxSize()), "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::IsItemDeactivatedAfterEdit()) c.size[k] = c.sizeSlider[k];
    ImGui::TextDisabled("training's range, difficulty 0 to %g", kind.ceilingCap);
  }
  ImGui::Combo("Restitution", &c.restitution, "0\0" "0.1\0" "0.2\0" "0.3\0" "0.4\0" "0.5\0" "0.65\0");
  ImGui::Separator();
  if (c.scene == 0) {
    ImGui::SliderFloat("Forward speed vx [m/s]", &c.vx, -1.5f, 1.5f, "%.2f");
    ImGui::SliderFloat("Yaw rate wz [rad/s]", &c.wz, -2.0f, 2.0f, "%.2f");
    ImGui::SliderFloat("Key forward speed [m/s]", &c.keyVx, 0.0f, 1.5f, "%.2f");
    ImGui::SliderFloat("Key yaw rate [rad/s]", &c.keyWz, 0.0f, 2.0f, "%.2f");
  } else {
    ImGui::TextDisabled("The expert drives to the green goal past the obstacle,\ncommanded as in training; the keys are not used.\nIt restarts after the goal, a fall or %.0f s.", kCourseTimeout);
  }
  reset |= ImGui::Button("Reset (R)");
  ImGui::SameLine();
  ImGui::Checkbox("Pause", &c.paused);
  ImGui::SameLine();
  ImGui::Checkbox("Height scan", &c.showScan);
  ImGui::Separator();
  ImGui::Text("Command    vx %+.2f m/s   wz %+.2f rad/s", demo.command()[0], demo.command()[2]);
  ImGui::Text("Measured   vx %+.2f m/s   wz %+.2f rad/s", demo.bodyLinVel()[0], demo.bodyAngVel()[2]);
  ImGui::Text("Real-time  %.2fx", r.realTime);
  const float fullWidth = 2.0f * kPlotWidth + ImGui::GetStyle().ItemSpacing.x;
  if (ImGui::CollapsingHeader("Joint Vel & Torque", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::TextDisabled("last 5 s, left leg light, right leg dark");
    for (int j = 0; j < 3; j++) {
      const std::string name = kJointGroups[j].first;
      plotJoint((name + " velocity").c_str(), h, j, kJointGroups[j].second, "rad/s", 0.0);
      ImGui::SameLine();
      plotJoint((name + " torque").c_str(), h, kJoints + j, kJointGroups[j].second, "N\xC2\xB7m", demo.torqueLimit());
    }
  }
  if (ImGui::CollapsingHeader("Motor Operating Region", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::TextDisabled("requested PD torque vs ILM 115x25 x 7.15\n57 V solid, 65 V dashed, red: past 57 V, 2 s");
    const float width = (fullWidth - 2.0f * ImGui::GetStyle().ItemSpacing.x) / 3.0f;
    for (int j = 0; j < 3; j++) {
      if (j) ImGui::SameLine();
      plotRegion(kJointGroups[j].first, h, j, kJointGroups[j].second, width);
    }
  }
  ImGui::TextDisabled(c.scene == 0 ? "Hold arrows or W/A/S/D to drive, R resets.\nDrag to orbit the camera, wheel to zoom."
                                    : "R resets. Drag to orbit the camera, wheel to zoom.");
  ImGui::End();
}

/// bottom left, since the page's license notice takes the bottom right
void drawPolicyNote(const Policy& p) {
  const std::string text = "policy " + p.label + "  (" + p.name + ")";
  const float size = 0.85f * ImGui::GetFontSize();
  const ImVec2 at(12.0f, ImGui::GetIO().DisplaySize.y - size - 10.0f);
  ImGui::GetForegroundDrawList()->AddText(ImGui::GetFont(), size, at, IM_COL32(25, 25, 30, 140), text.c_str());
}

/// rasterizes the font at the framebuffer's pixels per point, so the text stays sharp on HiDPI screens and when zoomed
void loadFont(const std::string& file, float pixelRatio) {
  ImGuiIO& io = ImGui::GetIO();
  const bool uploaded = io.Fonts->TexID != ImTextureID(0);
  ImGui_ImplOpenGL3_DestroyFontsTexture();
  io.Fonts->Clear();
  RSFATAL_IF(!io.Fonts->AddFontFromFileTTF(file.c_str(), kFontSize * pixelRatio), "cannot load the font " << file)
  io.FontGlobalScale = 1.0f / pixelRatio;
  if (uploaded) ImGui_ImplOpenGL3_CreateFontsTexture();
}

}  // namespace

int main() {
  const std::string rsc = RAIWAY_RSC;
  raisim::World world(rsc + "/raiway.rscene");
  RaiwayDemo demo(rsc, world);

  ExampleApp app;
  if (!app.init("Raiway on RaiSim", 1280, 720)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  const std::string fontFile = rsc + "/fonts/Roboto-Medium.ttf";
  float fontPixelRatio = 0.0f;
  {
    /// the renderer owns an empty world and sees the simulation only through copied snapshots
    raisin::PhysicsSnapshotCapture snapshots;
    raisin::RayraiWindow viewer(std::make_shared<raisim::World>(), 1280, 720);
    viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(raisin::RayraiWindow::RenderQualityPreset::Balanced));
    auto& camera = viewer.getCamera();
    camera.position = {-2.0f, -2.6f, 1.9f};
    camera.yaw = 52.0f;
    camera.pitch = -22.0f;
    camera.setTargetObject(demo.robot());

    auto scan = viewer.addInstancedVisuals("scan points", raisim::Shape::Sphere, {0.03f, 0.03f, 0.03f}, {1.0f, 0.4f, 0.1f, 1.0f},
                                           {1.0f, 0.4f, 0.1f, 1.0f});
    auto goal = viewer.addInstancedVisuals("goal", raisim::Shape::Sphere, {0.08f, 0.08f, 0.08f}, {0.1f, 0.85f, 0.3f, 0.9f},
                                           {0.1f, 0.85f, 0.3f, 0.9f});
    Controls controls;
    for (const auto& task : kSceneTasks) controls.sizeSlider.push_back(float(obstacleKind(task).size(kSceneDifficulty)));
    controls.size = controls.sizeSlider;
    Controls applied = controls;
#if defined(__EMSCRIPTEN__)
    /// ?scene=jumpup&h=0.4, ?scene=gap&w=1.2 or ?scene=jumpdown&h=0.5 links straight to an expert's obstacle of that size in metres
    const std::string query = emscripten_run_script_string("location.search");
    if (const auto scene = queryValue(query, "scene")) {
      const auto it = std::find(kSceneTasks.begin(), kSceneTasks.end(), *scene);
      if (it == kSceneTasks.end()) std::cout << "no scene " << *scene << ": jumpup, gap or jumpdown" << std::endl;
      else {
        const int k = int(it - kSceneTasks.begin());
        const ObstacleKind& kind = obstacleKind(*it);
        controls.scene = k + 1;
        if (const auto size = queryValue(query, *it == "gap" ? "w" : "h")) {
          const double wanted = std::atof(size->c_str()), kept = std::clamp(wanted, kind.minSize(), kind.maxSize());
          if (kept != wanted) std::cout << "a " << kind.quantity << " of " << *size << " m is outside training's " << kind.minSize() << " to " << kind.maxSize() << " m; using " << kept << " m" << std::endl;
          controls.size[k] = controls.sizeSlider[k] = float(kept);
        }
      }
    }
#endif
    Readout readout;
    JointHistory history;
    history.clear(demo.policy().conDt);
    bool controlDue = true;
    int tick = 0;
    double owed = 0.0, windowWall = 0.0, windowSim = 0.0;
    using Clock = std::chrono::steady_clock;
    auto last = Clock::now();
    while (!app.quit) {
      app.processEvents();
      if (app.quit) break;
      const auto now = Clock::now();
      const double elapsed = std::chrono::duration<double>(now - last).count();
      owed += std::min(kMaxStepPerFrame, elapsed);
      last = now;
      const float pixelRatio = ImGui::GetIO().DisplayFramebufferScale.x;
      if (pixelRatio != fontPixelRatio) loadFont(fontFile, fontPixelRatio = pixelRatio);
      app.beginFrame();
      const auto viewport = app.beginViewport();

      readout.vx = controls.vx;
      readout.wz = controls.wz;
      bool reset = false;
      if (!ImGui::GetIO().WantTextInput) {
        reset = ImGui::IsKeyPressed(ImGuiKey_R, false);
        const auto down = [](ImGuiKey a, ImGuiKey b) { return ImGui::IsKeyDown(a) || ImGui::IsKeyDown(b); };
        const double forward = double(down(ImGuiKey_UpArrow, ImGuiKey_W)) - double(down(ImGuiKey_DownArrow, ImGuiKey_S));
        const double turn = double(down(ImGuiKey_LeftArrow, ImGuiKey_A)) - double(down(ImGuiKey_RightArrow, ImGuiKey_D));
        if (forward != 0.0 || turn != 0.0) {
          readout.vx = forward * controls.keyVx;
          readout.wz = turn * controls.keyWz;
        }
      }

      if (controls.paused) owed = 0.0;
      const double simStart = world.getWorldTime();
      for (; owed >= world.getTimeStep(); owed -= world.getTimeStep()) {
        if (controlDue) {
          demo.control(readout.vx, readout.wz);
          controlDue = false;
        }
        demo.applyPd();
        world.integrate();
        if (++tick % demo.substeps() == 0) {
          history.record(demo.jointVelocity(), demo.jointTorque(), demo.requestedJointTorque());
          if (demo.checkEpisode()) history.clear(demo.policy().conDt);
          controlDue = true;
        }
      }
      windowSim += world.getWorldTime() - simStart;
      windowWall += elapsed;
      if (windowWall >= 0.5) {
        readout.realTime = windowSim / windowWall;
        windowSim = windowWall = 0.0;
      }

      viewer.applyPhysicsSnapshot(snapshots.capture(world));
      const auto& points = demo.scanPoints();
      const size_t shown = controls.showScan ? points.size() : 0;
      if (scan->count() != shown) scan->resize(shown);
      for (size_t i = 0; i < shown; i++) scan->setPosition(i, glm::vec3(points[i].x(), points[i].y(), points[i].z()));
      const size_t goals = demo.onCourse() ? 1 : 0;
      if (goal->count() != goals) goal->resize(goals);
      /// at the axle height of a robot standing on the goal's floor
      if (goals) goal->setPosition(0, glm::vec3(demo.goal()[0], demo.goal()[1], demo.course().topAt(demo.goal()[0]) + kWheelRadius));
      app.endViewport(viewer, viewport, true, false);

      drawPanel(controls, demo, readout, history, reset);
      drawPolicyNote(demo.policy());
      const bool sceneChanged = controls.scene != applied.scene;
      const bool terrainChanged = controls.scene == 0 && (sceneChanged || controls.terrain != applied.terrain || controls.level != applied.level);
      const int expert = controls.scene - 1;
      const bool courseChanged = expert >= 0 && (sceneChanged || controls.size[expert] != applied.size[expert]);
      if (controls.policy != applied.policy) demo.setPolicy(controls.policy);
      if (terrainChanged) demo.setTerrain(controls.terrain, controls.level);
      else if (courseChanged) demo.setCourse(expertCourse(kSceneTasks[expert], controls.size[expert]));
      else if (reset) demo.reset();
      /// a new episode starts on a control step, as in training
      if (terrainChanged || courseChanged || reset || controls.policy != applied.policy) {
        controlDue = true;
        tick = 0;
        history.clear(demo.policy().conDt);
      }
      if (sceneChanged) controls.restitution = controls.scene == 0 ? kTerrainRestitution : kCourseRestitution;
      if (controls.restitution != applied.restitution || sceneChanged) demo.setRestitution(kRestitutions[controls.restitution]);
      applied = controls;
      app.endFrame();
    }
  }
  app.shutdown();
  return 0;
}
