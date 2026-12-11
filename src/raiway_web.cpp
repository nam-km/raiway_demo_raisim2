// Raiway in the browser: RaiSim and the end-to-end parkour policy run in WebAssembly on the page and Rayrai draws them on its canvas.
// The panel and held arrow/WASD keys give the velocity command; the panel also sizes each obstacle of the mixed course.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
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
constexpr float kFontSize = 16.0f;
const std::array<std::pair<const char*, ImU32>, 3> kJointGroups{
    {{"hip", IM_COL32(70, 130, 245, 255)}, {"knee", IM_COL32(235, 95, 65, 255)}, {"wheel", IM_COL32(60, 190, 110, 255)}}};

/// size k is courseObstacles' obstacle k in metres; a slider reaches it once released
struct Controls {
  std::vector<float> sizeSlider, size;
  float vx = 0.0f, wz = 0.0f, keyVx = 1.5f, keyWz = 1.0f;
  float restitution = 0.0f;
  int start = 0, policy = 0;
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

/// One joint pair's requested torque against the policy's EM-MOR: the actuators clip the applied torque to that region, so only the request shows what the motors could not give.
void plotRegion(const char* title, const JointHistory& h, int joint, ImU32 color, float width, const Motor& motor) {
  const int requested = 2 * kJoints + joint;
  const int window = std::min(h.count, int(std::lround(kRegionSeconds / kPlotSeconds * h.length)));
  const int first = h.count - window;
  int outside = 0;
  for (int side = 0; side < 2; side++)
    for (int k = first; k < h.count; k++) outside += !motor.inside(h.at(joint + 3 * side, k), h.at(requested + 3 * side, k), motor.busLow);
  ImGui::BeginGroup();
  ImGui::Text("%s  out %.0f%%", title, window ? 50.0 * outside / window : 0.0);
  const ImVec2 p = ImGui::GetCursorScreenPos();
  ImGui::Dummy(ImVec2(width, kRegionHeight));
  const auto high = motor.corners(motor.busHigh), low = motor.corners(motor.busLow);
  const double xRange = 1.15 * high[2].first, yRange = 1.2 * motor.peakJointTorque();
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
      const bool inside = motor.inside(speed, torque, motor.busLow);
      const int alpha = int((inside || side == 0 ? 250.0f : 125.0f) * life * life);
      const ImU32 rgb = inside ? legColor(color, side) & 0x00FFFFFF : IM_COL32(255, 60, 60, 0);
      const ImVec2 q = toScreen(speed, torque);
      draw->AddRectFilled(ImVec2(q.x - 1.2f, q.y - 1.2f), ImVec2(q.x + 1.2f, q.y + 1.2f), rgb | IM_COL32(0, 0, 0, alpha));
    }
  char text[48];
  const float small = 0.85f * ImGui::GetFontSize();
  const ImU32 label = IM_COL32(255, 255, 255, 130);
  std::snprintf(text, sizeof(text), "\xC2\xB1%.0f N\xC2\xB7m", motor.peakJointTorque());
  draw->AddText(ImGui::GetFont(), small, ImVec2(p.x + 3.0f, p.y + 1.0f), label, text);
  std::snprintf(text, sizeof(text), "\xC2\xB1%.0f rad/s", motor.speedPerVolt() * motor.busLow / motor.gearRatio);
  draw->AddText(ImGui::GetFont(), small, ImVec2(p.x + width - ImGui::CalcTextSize(text).x * 0.85f - 3.0f, p.y + kRegionHeight - small - 1.0f), label, text);
  ImGui::EndGroup();
}

/// Size edits reach c.size only once the slider is released, since every change rebuilds the course.
void drawPanel(Controls& c, const RaiwayDemo& demo, const Readout& r, const JointHistory& h, bool& reset) {
  ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowBgAlpha(0.85f);
  ImGui::Begin("Raiway", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
#if defined(__EMSCRIPTEN__)
  if (ImGui::Button("Terrain page")) emscripten_run_script("window.location.href = '../'");
  ImGui::SameLine();
  if (ImGui::Button("Parkour experts page")) emscripten_run_script("window.location.href = '../voxel_expert/'");
#endif
  ImGui::TextUnformatted("Policy");
  ImGui::SetNextItemWidth(2.0f * kPlotWidth + ImGui::GetStyle().ItemSpacing.x);
  if (ImGui::BeginCombo("##policy", demo.policies()[c.policy].label.c_str())) {
    for (int i = 0; i < int(demo.policies().size()); i++)
      if (ImGui::Selectable(demo.policies()[i].label.c_str(), i == c.policy)) c.policy = i;
    ImGui::EndCombo();
  }
  const auto obstacles = demo.obstacles();
  for (size_t k = 0; k < obstacles.size(); k++) {
    const std::string label = obstacles[k].name + " " + obstacles[k].quantity + " [m]";
    ImGui::SliderFloat(label.c_str(), &c.sizeSlider[k], float(obstacles[k].min), float(obstacles[k].max), "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::IsItemDeactivatedAfterEdit()) c.size[k] = c.sizeSlider[k];
  }
  ImGui::TextDisabled("each over training's range, level 0 to 1;\nHEIGHT_MAP and SLOPE stay at level 1");
  if (ImGui::BeginCombo("Start at", demo.course().stretches[c.start].name.c_str())) {
    for (int i = 0; i < int(demo.course().stretches.size()); i++)
      if (ImGui::Selectable(demo.course().stretches[i].name.c_str(), i == c.start)) c.start = i;
    ImGui::EndCombo();
  }
  ImGui::SliderFloat("Restitution", &c.restitution, 0.0f, 0.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
  ImGui::Separator();
  ImGui::SliderFloat("Forward speed vx [m/s]", &c.vx, float(kCommandVxMin), float(kCommandVxMax), "%.2f");
  ImGui::SliderFloat("Yaw rate wz [rad/s]", &c.wz, float(-kCommandWzMax), float(kCommandWzMax), "%.2f");
  ImGui::SliderFloat("Key forward speed [m/s]", &c.keyVx, 0.0f, float(kCommandVxMax), "%.2f");
  ImGui::SliderFloat("Key yaw rate [rad/s]", &c.keyWz, 0.0f, float(kCommandWzMax), "%.2f");
  reset |= ImGui::Button("Reset (R)");
  ImGui::SameLine();
  ImGui::Checkbox("Pause", &c.paused);
  ImGui::SameLine();
  ImGui::Checkbox("Height scan", &c.showScan);
  ImGui::Separator();
  const Course::Stretch& stretch = demo.course().stretchAt(demo.robot()->getGeneralizedCoordinate()[0]);
  ImGui::Text("%s  %s", stretch.name.c_str(), stretch.size.c_str());
  ImGui::Text("Command    vx %+.2f m/s   wz %+.2f rad/s", std::clamp(r.vx, kCommandVxMin, kCommandVxMax), std::clamp(r.wz, -kCommandWzMax, kCommandWzMax));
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
    const Motor motor(demo.policy());
    ImGui::TextDisabled("requested PD torque vs ILM 115x25 x %g at %g N\xC2\xB7m\n%g V solid, %g V dashed, red: outside the %g V region, 2 s", motor.gearRatio,
                        motor.peakJointTorque(), motor.busLow, motor.busHigh, motor.busLow);
    const float width = (fullWidth - 2.0f * ImGui::GetStyle().ItemSpacing.x) / 3.0f;
    for (int j = 0; j < 3; j++) {
      if (j) ImGui::SameLine();
      plotRegion(kJointGroups[j].first, h, j, kJointGroups[j].second, width, motor);
    }
  }
  ImGui::TextDisabled("Hold arrows or W/A/S/D to drive, R resets.\nDrag to orbit the camera, wheel to zoom.");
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
  if (!app.init("Raiway parkour on RaiSim", 1280, 720)) return 1;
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
    /// the page starts as the demo does: every obstacle at its terrain's level 1
    Controls controls;
    for (double size : demo.largestSizes()) controls.sizeSlider.push_back(float(size));
    controls.size = controls.sizeSlider;
    controls.restitution = float(demo.restitution());
    Controls applied = controls;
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
        const auto down = [](ImGuiKey a, ImGuiKey b) { return ImGui::IsKeyDown(a) || ImGui::IsKeyDown(b); };
        const double forward = double(down(ImGuiKey_UpArrow, ImGuiKey_W)) - double(down(ImGuiKey_DownArrow, ImGuiKey_S));
        const double turn = double(down(ImGuiKey_LeftArrow, ImGuiKey_A)) - double(down(ImGuiKey_RightArrow, ImGuiKey_D));
        if (forward != 0.0 || turn != 0.0) {
          readout.vx = forward * controls.keyVx;
          readout.wz = turn * controls.keyWz;
        }
        reset = ImGui::IsKeyPressed(ImGuiKey_R, false);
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
      app.endViewport(viewer, viewport, true, false);

      drawPanel(controls, demo, readout, history, reset);
      drawPolicyNote(demo.policy());
      const bool courseChanged = controls.size != applied.size, restarted = courseChanged || controls.start != applied.start || controls.policy != applied.policy;
      if (controls.policy != applied.policy) demo.setPolicy(controls.policy);
      if (courseChanged) {
        /// a float slider at its end can sit a rounding error past the range the course accepts
        const auto obstacles = demo.obstacles();
        std::vector<double> sizes;
        for (size_t k = 0; k < obstacles.size(); k++) sizes.push_back(std::clamp(double(controls.size[k]), obstacles[k].min, obstacles[k].max));
        demo.setCourse(buildCourse(sizes, demo.policy().track), controls.start);
      }
      else if (controls.start != applied.start) demo.setStart(controls.start);
      else if (reset) demo.reset();
      /// a new episode starts on a control step, as in training
      if (restarted || reset) {
        controlDue = true;
        tick = 0;
        history.clear(demo.policy().conDt);
      }
      if (controls.restitution != applied.restitution) demo.setRestitution(controls.restitution);
      applied = controls;
      app.endFrame();
    }
  }
  app.shutdown();
  return 0;
}
