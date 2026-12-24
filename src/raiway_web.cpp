// Raiway in the browser: RaiSim, the UMV training environment and its policy run in WebAssembly on the page and Rayrai draws them.
// The robot races the picked parkour track to its final zone on its own; the panel picks the track, its level and the patch.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "raiway_core.hpp"
#include "rayrai/PhysicsSnapshot.hpp"
#include "rayrai/helper.hpp"
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif
#include "rayrai/example_common.hpp"

using namespace raiway;

namespace {

/// a stalled tab or a slow frame costs simulated time instead of making the next frame catch up
constexpr double kMaxStepPerFrame = 0.1;
/// an ended episode stays in view this long before the next starts
constexpr double kHold = 1.5;
constexpr double kPlotSeconds = 5.0, kRegionSeconds = 2.0;
constexpr float kPlotWidth = 190.0f, kPlotHeight = 44.0f, kRegionHeight = 100.0f;
/// in CSS pixels
constexpr float kFontSize = 16.0f;
const std::array<std::pair<const char*, ImU32>, 3> kJointGroups{
    {{"hip", IM_COL32(70, 130, 245, 255)}, {"knee", IM_COL32(235, 95, 65, 255)}, {"wheel", IM_COL32(60, 190, 110, 255)}}};
const std::array<std::pair<const char*, Terrain::Label>, 5> kLegend{
    {{"start", Terrain::START}, {"trail", Terrain::TRAIL}, {"final zone", Terrain::FINAL}, {"illegal", Terrain::ILLEGAL}, {"off-trail", Terrain::OFF_TRAIL}}};
/// Terrain::colors' label colours, indexed by Terrain::Label
const std::array<ImU32, 5> kLabelColors{IM_COL32(95, 150, 85, 255), IM_COL32(235, 45, 45, 255), IM_COL32(245, 225, 50, 255), IM_COL32(235, 55, 225, 255),
                                        IM_COL32(45, 70, 235, 255)};

/// the patch the panel shows; the level and the seed reach `patch` once their widget is released
struct Controls {
  Patch patch;
  int levelSlider = 0, seedField = 1;
  bool paused = false, showScan = false;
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

/// One joint pair's requested torque against the EM-MOR: the actuators clip the applied torque to that region, so only the request shows what the motors could not give.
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

/// the label colours the terrain is painted in, as the training viewer paints them
void drawLegend() {
  const float box = ImGui::GetFontSize() * 0.8f;
  for (size_t k = 0; k < kLegend.size(); k++) {
    if (k) ImGui::SameLine(0.0f, 10.0f);
    const ImVec2 p = ImGui::GetCursorScreenPos();
    const float lift = 0.5f * (ImGui::GetTextLineHeight() - box);
    ImGui::GetWindowDrawList()->AddRectFilled(ImVec2(p.x, p.y + lift), ImVec2(p.x + box, p.y + lift + box), kLabelColors[kLegend[k].second], 2.0f);
    ImGui::Dummy(ImVec2(box, ImGui::GetTextLineHeight()));
    ImGui::SameLine(0.0f, 4.0f);
    ImGui::TextUnformatted(kLegend[k].first);
  }
}

/// The level and the seed reach c.patch only once released, since every change rebuilds the patch.
void drawPanel(Controls& c, const UmvDemo& demo, double realTime, const JointHistory& h, bool& reset) {
  ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowBgAlpha(0.85f);
  ImGui::Begin("Raiway trail racing (UMV)", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
#if defined(__EMSCRIPTEN__)
  if (ImGui::Button("Main page")) emscripten_run_script("window.location.href = '../'");
  ImGui::SameLine();
  if (ImGui::Button("Parkour experts")) emscripten_run_script("window.location.href = '../voxel_expert/'");
  ImGui::SameLine();
  if (ImGui::Button("End-to-end parkour")) emscripten_run_script("window.location.href = '../parkour_e2e/'");
#endif
  const float fullWidth = 2.0f * kPlotWidth + ImGui::GetStyle().ItemSpacing.x;
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fullWidth);
  ImGui::TextUnformatted("Autonomous: no command. The policy reads a height and label scan ahead of it, races to the final zone and stands there.");
  ImGui::PopTextWrapPos();
  drawLegend();
  ImGui::Separator();
  const auto& tracks = demo.tracks();
  ImGui::SetNextItemWidth(0.5f * fullWidth);
  if (ImGui::BeginCombo("Track", UmvDemo::trackName(tracks[c.patch.track]).c_str())) {
    for (int i = 0; i < int(tracks.size()); i++)
      if (ImGui::Selectable(UmvDemo::trackName(tracks[i]).c_str(), i == c.patch.track)) c.patch.track = i;
    ImGui::EndCombo();
  }
  ImGui::SetNextItemWidth(0.5f * fullWidth);
  ImGui::SliderInt("Level", &c.levelSlider, 0, demo.levels() - 1, "%d", ImGuiSliderFlags_AlwaysClamp);
  if (ImGui::IsItemDeactivatedAfterEdit()) c.patch.level = c.levelSlider;
  int random = c.patch.random ? 1 : 0;
  ImGui::RadioButton("Regular patch", &random, 0);
  ImGui::SameLine();
  ImGui::RadioButton("Random, seed", &random, 1);
  c.patch.random = random == 1;
  ImGui::SameLine();
  ImGui::SetNextItemWidth(110.0f);
  ImGui::BeginDisabled(!c.patch.random);
  ImGui::InputInt("##seed", &c.seedField);
  c.seedField = std::max(c.seedField, 0);
  if (ImGui::IsItemDeactivatedAfterEdit()) c.patch.seed = unsigned(c.seedField);
  ImGui::EndDisabled();
  reset |= ImGui::Button("Reset (R)");
  ImGui::SameLine();
  ImGui::Checkbox("Pause", &c.paused);
  ImGui::SameLine();
  ImGui::Checkbox("Height scan", &c.showScan);
  ImGui::Separator();

  const Patch& p = demo.patch();
  ImGui::Text("%s level %d (d = %.2f), %s", UmvDemo::trackName(tracks[p.track]).c_str(), p.level, double(p.level) / (demo.levels() - 1),
              p.random ? ("random patch, seed " + std::to_string(p.seed)).c_str() : "regular patch");
  ImGui::Text("Episode    %.1f s: the %.1f m path at %.2f m/s, or %.1f s in the final zone", demo.episodeLength(), demo.pathLength(), demo.parkourPace(),
              demo.standTime());
  ImGui::Text("Elapsed    %.2f s", demo.episodeTime());
  if (demo.reachedFinal()) ImGui::Text("Final zone reached in %.2f s", demo.timeToFinal());
  else ImGui::TextDisabled("Final zone not reached yet");
  if (demo.end() == End::kFailed) ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.4f, 1.0f), "Failed: %s", UmvDemo::failName(demo.controller().failCause()));
  else if (demo.end() == End::kTimeOut) ImGui::TextColored(ImVec4(0.5f, 0.9f, 0.55f, 1.0f), "Time is up");
  else ImGui::TextDisabled("Running");
  ImGui::Text("Speed      %+.2f m/s forward", demo.bodyLinVel()[0]);
  ImGui::Text("Real-time  %.2fx", realTime);
  if (ImGui::CollapsingHeader("Joint Vel & Torque", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::TextDisabled("last 5 s, left leg light, right leg dark");
    for (int j = 0; j < 3; j++) {
      const std::string name = kJointGroups[j].first;
      plotJoint((name + " velocity").c_str(), h, j, kJointGroups[j].second, "rad/s", 0.0);
      ImGui::SameLine();
      plotJoint((name + " torque").c_str(), h, kJoints + j, kJointGroups[j].second, "N\xC2\xB7m", demo.motor().peakJointTorque());
    }
  }
  if (ImGui::CollapsingHeader("Motor Operating Region", ImGuiTreeNodeFlags_DefaultOpen)) {
    const Motor& motor = demo.motor();
    ImGui::TextDisabled("requested PD torque vs ILM 115x25 x %g at %g N\xC2\xB7m\n%g V solid, %g V dashed, red: outside the %g V region, 2 s", motor.gearRatio,
                        motor.peakJointTorque(), motor.busLow, motor.busHigh, motor.busLow);
    const float width = (fullWidth - 2.0f * ImGui::GetStyle().ItemSpacing.x) / 3.0f;
    for (int j = 0; j < 3; j++) {
      if (j) ImGui::SameLine();
      plotRegion(kJointGroups[j].first, h, j, kJointGroups[j].second, width, motor);
    }
  }
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + fullWidth);
  ImGui::TextDisabled("This first UMV policy saturates its actions and arrives in an odd scissor pose; a retrained policy will replace it.");
  ImGui::TextDisabled("An episode resets on its own %.1f s after it ends. R resets. Drag to orbit the camera, wheel to zoom.", kHold);
  ImGui::TextDisabled("Policy: %s (%s)", demo.policy().label.c_str(), demo.policy().checkpoint.c_str());
  ImGui::PopTextWrapPos();
  ImGui::End();
}

/// rayrai's snapshots drop a heightmap's colour map, so the labelled terrain is rayrai's own heightmap mesh coloured with the nearest sample's label
void showLabelledTerrain(raisin::RayraiWindow& viewer, raisim::HeightMap& map) {
  static const std::string name = "labelled terrain";
  if (viewer.findVisualObject(name)) viewer.removeVisualObject(name);
  const auto& colours = map.getColorMap();
  const int nx = int(map.getXSamples()), ny = int(map.getYSamples());
  const auto sample = [](double at, double centre, double size, int n) { return std::clamp(int(std::lround((at - centre + 0.5 * size) / size * (n - 1))), 0, n - 1); };
  auto meshes = std::make_shared<std::vector<std::shared_ptr<OpenGLMesh>>>();
  const raisin::MeshList source = raisin::GenMeshHeightmapRaisim(&map);
  for (const auto& mesh : *source) {
    std::vector<Vertex> vertices = mesh->vertices;
    for (auto& v : vertices) {
      const raisim::ColorRGB& c =
          colours[size_t(sample(v.Position.y, map.getCenterY(), map.getYSize(), ny)) * nx + sample(v.Position.x, map.getCenterX(), map.getXSize(), nx)];
      v.Color = glm::vec4(c.r / 255.0f, c.g / 255.0f, c.b / 255.0f, 1.0f);
    }
    auto painted = std::make_shared<OpenGLMesh>(std::move(vertices), std::vector<unsigned int>(mesh->indices));
    painted->material = mesh->material;
    painted->material.useVertexColorAsAlbedo = true;
    painted->material.vertexColorIsSrgb = true;
    meshes->push_back(painted);
  }
  const Eigen::Vector3d at = map.getPosition();
  viewer.addVisualCustomMesh(name, meshes, glm::vec4(1.0f), false)->setPosition(at.x(), at.y(), at.z());
  viewer.setObjectHidden(&map, true);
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
  /// the page opens on a track the policy finishes
  UmvDemo demo(rsc, false, Terrain::GroundType::PARKOUR_STAIRS, 3);
  Controls controls;
  controls.patch = demo.patch();
  controls.levelSlider = controls.patch.level;
  raisim::World& world = demo.world();

  ExampleApp app;
  if (!app.init("Raiway trail racing on RaiSim", 1280, 720)) return 1;
  ImGui::GetIO().IniFilename = nullptr;
  const std::string fontFile = rsc + "/fonts/Roboto-Medium.ttf";
  float fontPixelRatio = 0.0f;
  {
    /// the renderer owns an empty world and sees the simulation only through copied snapshots
    raisin::PhysicsSnapshotCapture snapshots;
    raisin::RayraiWindow viewer(std::make_shared<raisim::World>(), 1280, 720);
    viewer.setRenderQualitySettings(raisin::RayraiWindow::defaultRenderQualitySettings(raisin::RayraiWindow::RenderQualityPreset::Balanced));
    auto& camera = viewer.getCamera();
    camera.position = {-2.5f, -3.0f, 2.4f};
    camera.yaw = 50.0f;
    camera.pitch = -25.0f;
    camera.setTargetObject(demo.robot());

    /// the training viewer's scan colours: blue where the scan reads trail, red where it does not
    auto scan = viewer.addInstancedVisuals("scan points", raisim::Shape::Box, {0.04f, 0.04f, 0.04f}, {0.0f, 0.3f, 1.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f});
    std::optional<Patch> shownPatch;
    double realTime = 1.0;
    JointHistory history;
    history.clear(demo.controlDt());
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

      bool reset = !ImGui::GetIO().WantTextInput && ImGui::IsKeyPressed(ImGuiKey_R, false);
      if (controls.paused) owed = 0.0;
      int steps = 0;
      for (; owed >= demo.controlDt(); owed -= demo.controlDt(), steps++) {
        const bool running = demo.end() == End::kRunning;
        demo.tick(kHold);
        history.record(demo.jointVelocity(), demo.jointTorque(), demo.requestedJointTorque());
        if (!running && demo.end() == End::kRunning) history.clear(demo.controlDt());
      }
      windowSim += steps * demo.controlDt();
      windowWall += elapsed;
      if (windowWall >= 0.5) {
        realTime = windowSim / windowWall;
        windowSim = windowWall = 0.0;
      }

      viewer.applyPhysicsSnapshot(snapshots.capture(world));
      if (!(shownPatch == demo.patch())) showLabelledTerrain(viewer, demo.heightMap());
      shownPatch = demo.patch();
      const size_t shown = controls.showScan ? Controller::scanN_ : 0;
      if (scan->count() != shown) scan->resize(shown);
      for (size_t i = 0; i < shown; i++) {
        const Eigen::Vector3d& point = demo.controller().scanPoint_[i];
        scan->setPosition(i, glm::vec3(point.x(), point.y(), point.z()));
        scan->setColorWeight(i, demo.controller().scanOnTrail_[i] ? 0.0f : 1.0f);
      }
      app.endViewport(viewer, viewport, true, false);

      drawPanel(controls, demo, realTime, history, reset);
      const bool patchChanged = !(controls.patch == demo.patch());
      if (patchChanged) demo.setPatch(controls.patch);
      else if (reset) demo.reset();
      if (patchChanged || reset) history.clear(demo.controlDt());
      app.endFrame();
    }
  }
  app.shutdown();
  return 0;
}
