// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <Eigen/Dense>
#include "raisim/World.hpp"
#include "../../Yaml.hpp"
#include "../../BasicEigenTypes.hpp"

namespace raisim {

/// unidirectional terrain patches with the navigation task painted on them: a height grid and a label grid (arXiv 2611.15280, section 3.1)
class RandomHeightMapGenerator {
public:
    enum class GroundType : int { STAIRS, WAVES, JUMPS, DROPS, ROCKS, CURVES, ROOTS, RAMPS,
                                  PARKOUR_SLALOM, PARKOUR_BOXES, PARKOUR_RAMPS, PARKOUR_PLATFORM,
                                  PARKOUR_GAPS, PARKOUR_STAIRS, PARKOUR_CURBS, PARKOUR_STONES, PARKOUR_BUMPS, PARKOUR_SLOPES, PARKOUR_CIRCUIT, PARKOUR_MIXED,
                                  PARKOUR_BENDS, PARKOUR_STEPS, PARKOUR_ROUGH_HILL, PARKOUR_STEPS_INCLINE, PARKOUR_TERRACES };
    static constexpr int typeNum = 25, trailTypeNum = 8;
    enum Label : uint8_t { OFF_TRAIL = 0, TRAIL = 1, START = 2, FINAL = 3, ILLEGAL = 4 };
    /// a stretch the trail leaves the ground over, from its take-off edge to its landing edge
    struct Gap { Eigen::Vector2d from, to; };

    static bool isParkour(GroundType type) { return int(type) >= trailTypeNum; }

    static const std::array<std::string, typeNum> &names() {
        static const std::array<std::string, typeNum> all = {"STAIRS", "WAVES", "JUMPS", "DROPS", "ROCKS", "CURVES", "ROOTS", "RAMPS",
                                                              "PARKOUR_SLALOM", "PARKOUR_BOXES", "PARKOUR_RAMPS", "PARKOUR_PLATFORM",
                                                              "PARKOUR_GAPS", "PARKOUR_STAIRS", "PARKOUR_CURBS", "PARKOUR_STONES", "PARKOUR_BUMPS",
                                                              "PARKOUR_SLOPES", "PARKOUR_CIRCUIT", "PARKOUR_MIXED", "PARKOUR_BENDS", "PARKOUR_STEPS",
                                                              "PARKOUR_ROUGH_HILL", "PARKOUR_STEPS_INCLINE", "PARKOUR_TERRACES"};
        return all;
    }
    static std::string name(GroundType type) { return names()[int(type)]; }
    static GroundType fromName(const std::string &wanted) {
        const auto found = std::find(names().begin(), names().end(), wanted);
        RSFATAL_IF(found == names().end(), "unknown terrain type " << wanted)
        return GroundType(found - names().begin());
    }

    /// riser, crest, lip, ledge, rock and root height [m], heading and slope [rad], the largest height or depth under a track's path [m] (a bound for the bump fields, whose slope may cap them first, and for the blocks, which draw their heights): zero at difficulty 0 as in the released presets, but for a 1 cm rock or root and the sizes the e2e laws below start from
    static double elementSize(GroundType type, double difficulty) {
        switch (type) {
            case GroundType::STAIRS: return riserAt(difficulty);
            case GroundType::WAVES: return 0.35 * difficulty;
            case GroundType::JUMPS: return 0.5 * difficulty;
            case GroundType::DROPS: return 0.7 * difficulty;
            case GroundType::ROCKS: return lerp(0.01, 0.2, difficulty);
            case GroundType::CURVES: return 55. * deg * difficulty;
            case GroundType::ROOTS: return lerp(0.01, 0.12, difficulty);
            case GroundType::RAMPS: return 25. * deg * difficulty;
            case GroundType::PARKOUR_SLALOM: return slalomTop * difficulty;
            case GroundType::PARKOUR_BOXES: return boxAt(difficulty);
            case GroundType::PARKOUR_RAMPS: return 0.6 * difficulty;
            case GroundType::PARKOUR_PLATFORM: return 1.0 * difficulty;
            case GroundType::PARKOUR_GAPS: return pitDepthAt(difficulty);
            case GroundType::PARKOUR_STAIRS: return climbSteps * riserAt(difficulty);
            case GroundType::PARKOUR_CURBS: return riserAt(difficulty);
            case GroundType::PARKOUR_STONES: return stoneFloorDepth(difficulty);
            case GroundType::PARKOUR_BUMPS: return bumpTop * difficulty;
            case GroundType::PARKOUR_SLOPES: return (std::tan(plateRoll) * 0.5 * obstacleWidth + slotDepth) * difficulty;
            case GroundType::PARKOUR_CIRCUIT: return std::max(roundSteps * riserAt(difficulty), pitDepthAt(difficulty));
            case GroundType::PARKOUR_MIXED: return std::max({boxAt(difficulty), stoneFloorDepth(difficulty), pitDepthAt(difficulty), stepTopAt(difficulty)});
            case GroundType::PARKOUR_BENDS: return std::max(pitDepthAt(difficulty), riserAt(difficulty));
            case GroundType::PARKOUR_STEPS: return stepTopAt(difficulty);
            case GroundType::PARKOUR_ROUGH_HILL: return (roughHillTop + roughBumpTop) * difficulty;
            case GroundType::PARKOUR_STEPS_INCLINE: return (inclineTop + inclineJitter) * difficulty;
            case GroundType::PARKOUR_TERRACES: return terraceTop * difficulty;
        }
        RSFATAL("unknown terrain type " << int(type))
        return 0.;
    }
    /// the raiway_parkour_e2e laws over the difficulty: a riser of a flight or a curb, a box, a flat pit's width and depth, a stepping stone's rise and the floor's drop below the lowest stone, the top a block of a field of steps draws up to; each is the largest of its kind on a patch, the others keeping their level-1 ratio to it
    static double riserAt(double difficulty) { return lerp(0.02, 0.4, difficulty); }
    static double boxAt(double difficulty) { return lerp(0.2, 1.0, difficulty); }
    static double pitWidthAt(double difficulty) { return lerp(0.4, 4.0, difficulty); }
    static double pitDepthAt(double difficulty) { const double t = std::min(1., difficulty / 0.3); return lerp(0.05, 1.0, t * t); }
    static double stoneRiseAt(double difficulty) { return lerp(0.05, 0.3, difficulty); }
    static double stoneDropAt(double difficulty) { return lerp(0.05, 0.8, difficulty * difficulty); }
    /// the share of its full width a slot between stones has: a wheel rolls over the first ones, and they are full from the level a flat pit is full deep from
    static double slotShareAt(double difficulty) { return lerp(slotStart, 1., std::min(1., difficulty / slotFullAt)); }
    static double stepTopAt(double difficulty) { return lerp(0.05, 0.4, difficulty); }
    /// a flight's tread, widened from the one it is drawn with where its riser would climb steeper than stairSlope, by a cell more on a track, whose faces snap to the grid
    static double treadFor(double riser, double tread) { return std::max(tread, riser / std::tan(stairSlope) + cellMax); }
    static double jumpGap(double difficulty) { return 2.0 * difficulty; }
    static double jumpPitDepth(double difficulty) { return lerp(0.2, 0.8, difficulty); }
    [[nodiscard]] double trailWidth(double difficulty) const { return lerp(trailWidthEasy, trailWidthHard, difficulty); }

    void readYaml(const Yaml::Node &terrain) {
        READ_YAML(double, gridSize, terrain["grid_size"])
        READ_YAML(double, platformLength, terrain["platform_length"])
        READ_YAML(double, trailLength, terrain["trail_length"])
        READ_YAML(double, patchWidth, terrain["patch_width"])
        READ_YAML(double, trailWidthEasy, terrain["trail_width_easy"])
        READ_YAML(double, trailWidthHard, terrain["trail_width_hard"])
        READ_YAML(double, border, terrain["border"])
        READ_YAML(bool, trees, terrain["trees"])
        READ_YAML(double, labelFlipProb, terrain["label_flip_prob"])
        READ_YAML(double, parkourSkew, terrain["parkour_skew"])
        RSFATAL_IF(gridSize <= 0. || border < gridSize || trailWidthHard <= 0. || trailWidthEasy < trailWidthHard ||
                   platformLength < 2. * (border + spawnMargin) || trailLength < leadIn + leadOut + 6. ||
                   labelFlipProb < 0. || labelFlipProb > 1. || parkourSkew < 0. || parkourSkew > skewMax,
                   "terrain: needs grid_size > 0, border >= grid_size, trail_width_easy >= trail_width_hard > 0, a platform that holds the spawn, "
                   "a trail of 12 m or more, label_flip_prob in [0, 1] and parkour_skew in [0, " << skewMax << "]")
        RSFATAL_IF(gridSize > cellMax, "terrain: grid_size " << gridSize << " is coarser than the " << cellMax << " m the treads are sized for")
    }

    double gridSize = 0.04;
    double platformLength = 10.0;
    double trailLength = 36.0;
    double patchWidth = 12.0;
    double trailWidthEasy = 2.4, trailWidthHard = 1.4;
    double border = 0.6;
    bool trees = true;
    double labelFlipProb = 0.08;
    double parkourSkew = 0.1;

    /// the caller removes the height map of the patch before
    raisim::HeightMap *generateTerrain(raisim::World *world, GroundType type, double difficulty, std::mt19937 &gen, bool randomize = true) {
        generate(type, difficulty, gen, randomize);
        return world->addHeightMap(nx, ny, sizeX, sizeY, centerX, centerY, heights, "default", raisim::CollisionGroup(2), raisim::CollisionGroup(1));
    }

    /// without randomize the patch is the canonical one of its type and difficulty, whatever the generator's state
    void generate(GroundType type, double difficulty, std::mt19937 &gen, bool randomize = true) {
        RSFATAL_IF(!(difficulty >= 0. && difficulty <= 1.), "terrain difficulty " << difficulty << " is outside [0, 1]")
        if (isParkour(type)) generateParkour(type, difficulty, gen, randomize);
        else generateTrail(type, difficulty, gen, randomize);
    }

    int nx = 0, ny = 0;
    double sizeX = 0., sizeY = 0., centerX = 0., centerY = 0.;
    std::vector<double> heights;
    std::vector<uint8_t> labels;
    Eigen::Vector3d spawn = Eigen::Vector3d::Zero();
    Eigen::Vector2d spawnJitter = Eigen::Vector2d::Zero();
    Eigen::Vector2d finalCentre = Eigen::Vector2d::Zero();
    double pathLength = 0.;
    std::vector<Gap> gaps;
    /// per vertex of a parkour track's pit floor, how far it lies below the pit's rim, the lowest top a wheel reaches it from; 0 elsewhere
    std::vector<float> pitDrop;
    /// a trail patch's centreline y per grid column; empty on a parkour track
    std::vector<double> centreline;
    /// a parkour track's frame in the world: x = parkourMap (u, v), and the heights tilted by parkourTilt from the spawn on
    Eigen::Matrix2d parkourMap = Eigen::Matrix2d::Identity();
    Eigen::Vector2d parkourTilt = Eigen::Vector2d::Zero();

    [[nodiscard]] double xAt(int column) const { return centerX - 0.5 * sizeX + column * gridSize; }
    [[nodiscard]] double yAt(int row) const { return centerY - 0.5 * sizeY + row * gridSize; }
    [[nodiscard]] int columnOf(double x) const { return int(std::lround((x - (centerX - 0.5 * sizeX)) / gridSize)); }
    [[nodiscard]] int rowOf(double y) const { return int(std::lround((y - (centerY - 0.5 * sizeY)) / gridSize)); }

    [[nodiscard]] Label labelAt(double x, double y) const {
        const int column = columnOf(x), row = rowOf(y);
        if (column < 0 || column >= nx || row < 0 || row >= ny) return ILLEGAL;
        return Label(labels[row * nx + column]);
    }

    /// a contact this close above a pit-floor vertex is on the floor rather than on the pit's wall or lip
    static constexpr double pitFloorBand = 0.03;
    /// the drop of the pit floor at a point within pitFloorBand above its nearest vertex; 0 anywhere else
    [[nodiscard]] double pitDropUnder(double x, double y, double z) const {
        const int column = columnOf(x), row = rowOf(y);
        if (column < 0 || column >= nx || row < 0 || row >= ny) return 0.;
        const size_t k = size_t(row) * nx + column;
        return z <= heights[k] + pitFloorBand ? pitDrop[k] : 0.;
    }

    [[nodiscard]] double heightAt(double x, double y) const {
        const double fx = std::clamp((x - xAt(0)) / gridSize, 0., double(nx - 1)), fy = std::clamp((y - yAt(0)) / gridSize, 0., double(ny - 1));
        const int column = std::min(int(fx), nx - 2), row = std::min(int(fy), ny - 2);
        const double tx = fx - column, ty = fy - row;
        const double *at = &heights[row * nx + column];
        return (1. - ty) * ((1. - tx) * at[0] + tx * at[1]) + ty * ((1. - tx) * at[nx] + tx * at[nx + 1]);
    }

    /// a vertex whose height steps to a 4-neighbour more steeply than faceSlope: a riser, a wall, the side of a pit
    [[nodiscard]] bool atFace(int row, int column) const {
        const size_t k = size_t(row) * nx + column;
        const double step = faceSlope * gridSize, h = heights[k];
        return (column > 0 && std::abs(h - heights[k - 1]) > step) || (column + 1 < nx && std::abs(h - heights[k + 1]) > step) ||
               (row > 0 && std::abs(h - heights[k - nx]) > step) || (row + 1 < ny && std::abs(h - heights[k + nx]) > step);
    }

    /// the paper's semantic colours, shaded by height over the range the trail covers, and a face in grey: a riser or a wall is no trail, though the labels around it say so at the scan's spacing
    [[nodiscard]] std::vector<raisim::ColorRGB> colors() const {
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (size_t k = 0; k < heights.size(); ++k)
            if (labels[k] != OFF_TRAIL && labels[k] != ILLEGAL) { low = std::min(low, heights[k]); high = std::max(high, heights[k]); }
        static const std::array<std::array<double, 3>, 5> base = {{{95., 150., 85.}, {235., 45., 45.}, {245., 225., 50.}, {235., 55., 225.}, {45., 70., 235.}}};
        std::vector<raisim::ColorRGB> colour(heights.size());
        for (int row = 0; row < ny; ++row)
            for (int column = 0; column < nx; ++column) {
                const size_t k = size_t(row) * nx + column;
                const double shade = 0.55 + 0.45 * std::clamp((heights[k] - low) / (high - low + 1e-9), 0., 1.);
                const auto &rgb = atFace(row, column) ? faceColour : base[labels[k]];
                colour[k] = {uint8_t(rgb[0] * shade), uint8_t(rgb[1] * shade), uint8_t(rgb[2] * shade)};
            }
        return colour;
    }

    static constexpr double deg = M_PI / 180.;
    static constexpr double platformMargin = 1.5, spawnMargin = 1.5, trailShoulder = 0.4;
    static constexpr double stairTread = 0.30, leadIn = 3.0, leadOut = 3.0, dropWindow = 3.0;
    static constexpr double kickerAngle = 20. * deg, landingAngle = 15. * deg, landingRatio = 0.6;
    static constexpr double mildHeading = 15. * deg, slopeMax = 8. * deg, bermMax = 20. * deg, bermSpeed = 3.0, treeHeight = 2.0;
    /// the coarsest grid_size the tracks are sized for: a face snaps to the grid, which takes up to a cell off a tread
    static constexpr double cellMax = 0.04;
    /// the steepest a flight climbs, as on the raiway_parkour_e2e stairs
    static constexpr double stairSlope = 35. * deg;
    /// a straight flight's tread, the shortest: under the largest skew it is 0.31 m deep, which less a cell is still deeper than the wheel radius
    static constexpr double flightTread = 0.35;
    /// PARKOUR_SLALOM is the paper's Fig. 4F track: four poles, a 24.8 deg slope, a 1.2 m gap with a beam and stairs of flightTread treads, the paper's 0.27 m deepened
    static constexpr double slalomTop = 0.555, slalomSlope = 24.8 * deg, slalomGap = 1.2, slalomTread = flightTread, slalomPoleSpacing = 2.75, slalomPoleHeight = 1.2;
    static constexpr int slalomSteps = 6;
    static constexpr double parkourZone = 1.2, parkourMargin = 1.5;
    /// a step to a neighbouring vertex steeper than this, 8 cm over the 4 cm grid, is a vertical face drawn in faceColour; a terrace's 62 deg riser, a tile's and one between blocks of near heights are lower and drawn as ground
    static constexpr double faceSlope = 2.;
    static constexpr std::array<double, 3> faceColour = {170., 170., 170.};
    /// how much consecutive stones or plates, and the ground before and after them, may differ in roll: a bank is ridden, a zigzag is not
    static constexpr double rollStep = 10. * deg;
    /// Raiway's wheel radius, wheel width and track: a stair tread must be deeper than the radius, since the robot steps up a flight rather than rolling up it
    static constexpr double wheelRadius = 0.254, wheelWidth = 0.052, trackWidth = 0.39;
    /// the largest parkour_skew under which every tread, block and gap between curbs stays as deep as a wheel needs: the skew shrinks a length by at most 1 - 2 skewMax
    static constexpr double skewMax = 0.1;
    /// the fenced tracks take their level-1 sizes from the raiway_parkour_e2e terrains; an obstacle spans the corridor and a wheel at the fence, whose outer side is 1.571 m from the path, with 8 cm to spare
    static constexpr double corridorHalfWidth = 1.35, obstacleWidth = 3.3;
    static constexpr std::array<double, 4> gapWidths = {1.0, 1.6, 2.2, 2.8};
    static constexpr double gapSpread = 0.2;
    static constexpr double climbTread = 0.67, descentTread = flightTread, curbWidth = 0.12, curbSpacing = 1.5, curbAngle = 30. * deg;
    static constexpr int climbSteps = 5, descentSteps = 12;
    static constexpr double stoneStep = 0.03, stoneBank = 15. * deg, stoneMin = 0.3, stoneMax = 0.6, slotMin = 0.4, slotMax = 0.7, slotStart = 0.3, slotFullAt = 0.3, wheelLane = 0.2;
    static constexpr double bumpTop = 0.35, bumpFrequency = 0.6, bumpFade = 1.0, hillSlope = 35. * deg, hillTop = 1.0, plateRoll = 30. * deg, plateLength = 1.2, plateSlot = 0.4;
    static constexpr double circuitRadius = 2.5, roundTread = 0.8, circuitGap = 1.2, bendGap = 1.6;
    static constexpr int roundSteps = 3;
    static constexpr double stepMin = 0.375, stepMax = 0.5;
    /// the slots between PARKOUR_SLOPES' plates reach this far below the lowest plate edge at level 1
    static constexpr double slotDepth = 1.0;
    /// e2e SLOPE: a 15 to 20 deg incline up and down with bumps on it; STEPS_INCLINE: blocks on a floor rising 0.2 m per 0.5 m; HEIGHT_MAP_DISCRETE: a field of level terraces
    static constexpr double roughHillTop = 1.0, roughBumpTop = 0.3, inclineGrade = 0.4, inclineTop = 1.2, inclineJitter = 0.16, terraceTop = 0.375, terraceStep = 0.075, terraceFrequency = 0.1, terraceFade = 2.0, terraceAngle = 30. * deg;
    /// the ground between obstacles: bumps of e2e HEIGHT_MAP's easiest level, level tiles of e2e STEPS at 0.08 m, both eased in over textureFade, and level within texturePad of a pit's edge, where a jump pushes off or lands
    static constexpr double textureTop = 0.05, textureFrequency = 1.0, tileTop = 0.08, textureFade = 0.5, texturePad = 0.3;
    /// below the ground, as far as a stone of the highest rise and the steepest bank, which scales with the difficulty, reaches down at the corridor's edge, and the law's drop more
    static double stoneFloorDepth(double difficulty) { return stoneRiseAt(difficulty) + difficulty * std::tan(stoneBank) * 0.5 * obstacleWidth + stoneDropAt(difficulty); }

private:
    static double lerp(double from, double to, double t) { return from + (to - from) * t; }
    static double smooth(double t) { t = std::clamp(t, 0., 1.); return t * t * (3. - 2. * t); }

    void setGrid(double xMin, double xMax, double yMin, double yMax) {
        nx = int(std::lround((xMax - xMin) / gridSize)) + 1;
        ny = int(std::lround((yMax - yMin) / gridSize)) + 1;
        sizeX = (nx - 1) * gridSize;
        sizeY = (ny - 1) * gridSize;
        centerX = xMin + 0.5 * sizeX;
        centerY = yMin + 0.5 * sizeY;
        heights.assign(size_t(nx) * ny, 0.);
        labels.assign(size_t(nx) * ny, OFF_TRAIL);
        pitDrop.assign(size_t(nx) * ny, 0.f);
        gaps.clear();
        centreline.clear();
        parkourMap.setIdentity();
        parkourTilt.setZero();
    }

    void paintRim() {
        const int rim = int(std::ceil(border / gridSize - 1e-9));
        for (int row = 0; row < ny; ++row)
            for (int column = 0; column < nx; ++column)
                if (row < rim || row >= ny - rim || column < rim || column >= nx - rim) labels[row * nx + column] = ILLEGAL;
    }

    /// calls visit(index, x, y) on every grid vertex of the box
    template<class Visit>
    void forBox(double xMin, double xMax, double yMin, double yMax, Visit &&visit) const {
        const int c0 = std::max(0, columnOf(xMin) - 1), c1 = std::min(nx - 1, columnOf(xMax) + 1);
        const int r0 = std::max(0, rowOf(yMin) - 1), r1 = std::min(ny - 1, rowOf(yMax) + 1);
        for (int row = r0; row <= r1; ++row)
            for (int column = c0; column <= c1; ++column) visit(row * nx + column, xAt(column), yAt(row));
    }

    struct Column { double centre = 0., heading = 0., cosHeading = 1., curvature = 0., trail = 0., ground = 0., halfWidth = 0., shoulder = 0., bank = 0.; Label label = TRAIL; };

    void generateTrail(GroundType type, double d, std::mt19937 &gen, bool randomize) {
        std::mt19937 canonical(7919u * (unsigned(type) + 1u));
        std::mt19937 &rng = randomize ? gen : canonical;
        std::uniform_real_distribution<double> uniform(0., 1.);
        const auto draw = [&](double low, double high) { return low + (high - low) * uniform(rng); };
        const auto cells = [&](double length) { return std::max(1, int(std::lround(length / gridSize))); };

        const double trailStart = 0.5 * platformLength, trailEnd = trailStart + trailLength;
        setGrid(-0.5 * platformLength, trailEnd + platformLength, -0.5 * patchWidth, 0.5 * patchWidth);
        const double width = trailWidth(d), size = elementSize(type, d), platformHalfWidth = 0.5 * width + platformMargin;
        const int first = columnOf(trailStart), last = columnOf(trailEnd);
        std::vector<Column> columns(nx);
        for (int i = 0; i < nx; ++i) {
            columns[i].halfWidth = i < first || i >= last ? platformHalfWidth : 0.5 * width;
            columns[i].shoulder = trailShoulder;
            columns[i].label = i < first ? START : i >= last ? FINAL : TRAIL;
        }
        const auto taper = [&](double s) { return smooth(s / 4.) * smooth((trailLength - s) / 4.); };

        /// the centreline is single-valued in x: a sinusoid scaled until its steepest heading is the one wanted
        const double headingMax = type == GroundType::CURVES ? size : randomize ? draw(0., mildHeading) * d : 0.;
        if (headingMax > 0.) {
            const double wavelength = type == GroundType::CURVES ? draw(9., 14.) : draw(10., 18.), phase = draw(0., 2. * M_PI);
            for (int i = first; i <= last; ++i) {
                const double s = xAt(i) - trailStart;
                columns[i].centre = taper(s) * std::sin(2. * M_PI * s / wavelength + phase);
            }
            double steepest = 0.;
            for (int i = first + 1; i < last; ++i) steepest = std::max(steepest, std::abs(columns[i + 1].centre - columns[i - 1].centre) / (2. * gridSize));
            double widest = 0.;
            for (int i = first; i <= last; ++i) {
                columns[i].centre *= std::tan(headingMax) / steepest;
                widest = std::max(widest, std::abs(columns[i].centre));
            }
            RSFATAL_IF(widest + 0.5 * width + border + 0.3 > 0.5 * patchWidth, "terrain.patch_width " << patchWidth << " cannot hold the curves of " << name(type))
            for (int i = first + 1; i < last; ++i) {
                const double slope = (columns[i + 1].centre - columns[i - 1].centre) / (2. * gridSize);
                const double bend = (columns[i + 1].centre - 2. * columns[i].centre + columns[i - 1].centre) / (gridSize * gridSize);
                columns[i].heading = std::atan(slope);
                columns[i].cosHeading = 1. / std::sqrt(1. + slope * slope);
                columns[i].curvature = bend * std::pow(columns[i].cosHeading, 3);
            }
            /// a berm lowers the inside of the bend, as far as a rider at bermSpeed would lean
            if (type == GroundType::CURVES && randomize && uniform(rng) < 0.5)
                for (int i = first; i < last; ++i)
                    columns[i].bank = std::clamp(columns[i].curvature * bermSpeed * bermSpeed / 9.81, -std::tan(bermMax) * d, std::tan(bermMax) * d);
        }

        /// the profile is laid from the start platform on: trail is the surface on the trail, ground the one beside it
        int cursor = first;
        double z = 0.;
        const auto left = [&]() { return (last - cursor) * gridSize; };
        const auto run = [&](double length) {
            for (int n = std::min(cells(length), last - cursor); n > 0; --n, ++cursor) columns[cursor].trail = columns[cursor].ground = z;
        };
        const auto slope = [&](double length, double tangent) {
            for (int n = cells(length); n > 0; --n, ++cursor) {
                z += tangent * gridSize;
                columns[cursor].trail = columns[cursor].ground = z;
            }
        };
        /// a trail's faces lie between columns, so a tread of whole cells no shallower than stairSlope needs no cell more
        const auto treadCells = [&](double riser) { return std::max(cells(stairTread), int(std::ceil(riser / std::tan(stairSlope) / gridSize - 1e-9))); };
        const auto stairs = [&](int steps, double riser) {
            const int tread = treadCells(std::abs(riser)), total = steps * tread;
            const double from = z;
            for (int s = 0; s < steps; ++s) {
                z += riser;
                for (int k = 0; k < tread; ++k, ++cursor) {
                    columns[cursor].trail = z;
                    columns[cursor].ground = from + riser * steps * double(s * tread + k + 1) / total;
                }
            }
        };
        const auto rollers = [&](int count, double wavelength) {
            const int period = 2 * cells(0.5 * wavelength);
            for (int k = 0; k < count * period; ++k, ++cursor) {
                columns[cursor].trail = z + 0.5 * size * (1. - std::cos(2. * M_PI * k / period));
                columns[cursor].ground = z;
            }
        };
        const auto jump = [&]() {
            const double landingTop = landingRatio * size;
            const int kicker = cells(size / std::tan(kickerAngle)), pit = int(std::lround(jumpGap(d) / gridSize)) - 1, landing = cells(landingTop / std::tan(landingAngle));
            for (int k = 0; k < kicker; ++k, ++cursor) {
                columns[cursor].trail = z + size * (k + 1.) / kicker;
                columns[cursor].ground = z;
            }
            const int lip = cursor - 1;
            for (int k = 0; k < pit; ++k, ++cursor) {
                columns[cursor].trail = z - jumpPitDepth(d);
                columns[cursor].ground = z;
                columns[cursor].shoulder = gridSize;
                columns[cursor].label = OFF_TRAIL;
            }
            if (pit > 0) gaps.push_back({{xAt(lip), columns[lip].centre}, {xAt(cursor), columns[cursor].centre}});
            for (int k = 0; k < landing; ++k, ++cursor) {
                columns[cursor].trail = z + landingTop * (1. - double(k) / landing);
                columns[cursor].ground = z;
            }
        };
        const auto ledge = [&]() {
            const int half = cells(0.5 * dropWindow);
            for (int k = 0; k < 2 * half; ++k, ++cursor) {
                columns[cursor].trail = k < half ? z : z - size;
                columns[cursor].ground = z - size * smooth((k + 0.5) / (2. * half));
            }
            z -= size;
        };

        run(leadIn);
        if (type == GroundType::STAIRS) {
            while (true) {
                const int steps = 4 + int(5. * uniform(rng));
                const bool down = uniform(rng) < 0.65;
                const double after = draw(2., 4.);
                if (left() < steps * treadCells(size) * gridSize + after + leadOut) break;
                stairs(steps, down ? -size : size);
                run(after);
            }
        } else if (type == GroundType::WAVES) {
            while (true) {
                const int count = 3 + int(3. * uniform(rng));
                const double wavelength = draw(2., 3.5), after = draw(2., 4.);
                if (left() < count * (wavelength + gridSize) + after + leadOut) break;
                rollers(count, wavelength);
                run(after);
            }
        } else if (type == GroundType::JUMPS) {
            const double length = size / std::tan(kickerAngle) + jumpGap(d) + landingRatio * size / std::tan(landingAngle) + 3. * gridSize;
            while (true) {
                const double after = draw(4., 7.);
                if (left() < length + after + leadOut) break;
                jump();
                run(after);
            }
        } else if (type == GroundType::DROPS) {
            while (true) {
                const double after = draw(3., 6.);
                if (left() < dropWindow + after + leadOut) break;
                ledge();
                run(after);
            }
        } else if (type == GroundType::RAMPS) {
            bool up = uniform(rng) < 0.5;
            while (true) {
                const double length = draw(2., 4.), top = draw(2., 3.);
                if (left() < length + top + leadOut) break;
                slope(length, up ? std::tan(size) : -std::tan(size));
                run(top);
                up = uniform(rng) < (up ? 0.3 : 0.5);
            }
        }
        run(left());
        for (int i = last; i < nx; ++i) columns[i].trail = columns[i].ground = z;

        /// eq. 1's disturbances on the elevation: a constant downhill slope and a sinusoid, both zero on the platforms
        if (randomize) {
            const double fall = std::tan(draw(0., slopeMax) * d), amplitude = draw(0., 0.15) * d, wavelength = draw(6., 12.), phase = draw(0., 2. * M_PI);
            for (int i = first; i < nx; ++i) {
                const double s = std::min(xAt(i) - trailStart, trailLength);
                const double shift = -fall * s + amplitude * taper(s) * std::sin(2. * M_PI * s / wavelength + phase);
                columns[i].trail += shift;
                columns[i].ground += shift;
            }
        }

        std::vector<float> bump(heights.size(), 0.f);
        const auto raise = [&](size_t index, double height) { bump[index] = std::max(bump[index], float(height)); };
        const auto cap = [&](double cx, double cy, double radius, double height) {
            forBox(cx - radius, cx + radius, cy - radius, cy + radius, [&](size_t index, double x, double y) {
                const double r2 = ((x - cx) * (x - cx) + (y - cy) * (y - cy)) / (radius * radius);
                if (r2 < 1.) raise(index, height * (1. - r2));
            });
        };
        const double usable = trailLength - leadIn - leadOut;
        if (type == GroundType::ROCKS) {
            const int count = int(std::lround(usable * lerp(0.4, 1.5, d)));
            for (int k = 0; k < count; ++k) {
                const int i = columnOf(draw(trailStart + leadIn, trailEnd - leadOut));
                const double height = k == 0 ? size : size * draw(0.5, 1.), radius = std::max(1.5 * height, draw(0.1, 0.3));
                const int j = rowOf(columns[i].centre + draw(-1., 1.) * (columns[i].halfWidth - 0.1) / columns[i].cosHeading);
                cap(xAt(i), yAt(j), radius, height);
            }
        } else if (type == GroundType::ROOTS) {
            const int count = int(std::lround(usable * lerp(0.3, 1.3, d)));
            for (int k = 0; k < count; ++k) {
                const Column &column = columns[columnOf(draw(trailStart + leadIn, trailEnd - leadOut))];
                const double cx = xAt(int(&column - columns.data())), across = column.heading + 0.5 * M_PI + draw(-35., 35.) * deg;
                const double height = k == 0 ? size : size * draw(0.6, 1.), radius = std::max(draw(0.03, 0.06), 0.55 * gridSize);
                const double reach = (column.halfWidth + 0.3) / std::cos(across - column.heading - 0.5 * M_PI);
                const Eigen::Vector2d along(std::cos(across), std::sin(across)), centre(cx, column.centre);
                forBox(cx - std::abs(along[0]) * reach - radius, cx + std::abs(along[0]) * reach + radius,
                       centre[1] - std::abs(along[1]) * reach - radius, centre[1] + std::abs(along[1]) * reach + radius, [&](size_t index, double x, double y) {
                    const Eigen::Vector2d offset = Eigen::Vector2d(x, y) - centre;
                    if (std::abs(offset.dot(along)) <= reach && std::abs(offset[0] * along[1] - offset[1] * along[0]) <= radius) raise(index, height);
                });
            }
        }

        /// stones and tree trunks keep their distance from the trail and the platforms
        if (randomize) {
            const auto clearance = [&](double x, double y, double reach) {
                double nearest = std::numeric_limits<double>::infinity();
                for (int i = std::max(0, columnOf(x - reach)); i <= std::min(nx - 1, columnOf(x + reach)); ++i)
                    nearest = std::min(nearest, std::hypot(std::max(0., std::abs(y - columns[i].centre) - columns[i].halfWidth / columns[i].cosHeading), xAt(i) - x));
                return nearest;
            };
            const auto scatter = [&](int count, double radiusLow, double radiusHigh, double keepOff, auto &&place) {
                for (int k = 0; k < count; ++k)
                    for (int attempt = 0; attempt < 20; ++attempt) {
                        const double radius = draw(radiusLow, radiusHigh);
                        const double x = draw(xAt(0) + border + radius, xAt(nx - 1) - border - radius), y = draw(yAt(0) + border + radius, yAt(ny - 1) - border - radius);
                        if (clearance(x, y, radius + keepOff + 0.2) < radius + keepOff) continue;
                        place(x, y, radius);
                        break;
                    }
            };
            scatter(int(std::lround(draw(10., 30.) * d)), 0.15, 0.45, 0.2, [&](double x, double y, double radius) { cap(x, y, radius, draw(0.05, 0.3)); });
            if (trees)
                scatter(int(std::lround(draw(6., 14.) * d)), 0.15, 0.3, 1.0, [&](double x, double y, double radius) {
                    forBox(x - radius, x + radius, y - radius, y + radius, [&](size_t index, double px, double py) {
                        if (std::hypot(px - x, py - y) <= radius) raise(index, treeHeight);
                    });
                });
        }

        /// off-trail roughness comes from a coarse lattice, so it rolls rather than spikes
        const double latticeStep = 0.3, roughness = randomize ? lerp(0.01, 0.06, d) : 0., grain = randomize ? lerp(0.002, 0.012, d) : 0.;
        const int latticeX = int(sizeX / latticeStep) + 2, latticeY = int(sizeY / latticeStep) + 2;
        std::vector<float> lattice(randomize ? size_t(latticeX) * latticeY : 0);
        for (auto &value : lattice) value = float(draw(-1., 1.));

        for (int row = 0; row < ny; ++row) {
            const double y = yAt(row), ly = (y - yAt(0)) / latticeStep;
            const int l0 = int(ly);
            for (int i = 0; i < nx; ++i) {
                const Column &column = columns[i];
                const double offset = (y - column.centre) * column.cosHeading, t = std::clamp((std::abs(offset) - column.halfWidth) / column.shoulder, 0., 1.);
                double trail = column.trail - column.bank * std::clamp(offset, -column.halfWidth, column.halfWidth), ground = column.ground;
                if (randomize && i >= first && i < last) {
                    const double fade = taper(xAt(i) - trailStart), lx = i * gridSize / latticeStep;
                    const int k0 = int(lx);
                    const float *at = &lattice[l0 * latticeX + k0];
                    const double tx = lx - k0, ty = ly - l0;
                    ground += fade * roughness * ((1. - ty) * ((1. - tx) * at[0] + tx * at[1]) + ty * ((1. - tx) * at[latticeX] + tx * at[latticeX + 1]));
                    if (t < 1.) trail += fade * grain * draw(-1., 1.);
                }
                const size_t index = size_t(row) * nx + i;
                heights[index] = (1. - t) * trail + t * ground + bump[index];
                labels[index] = t == 0. ? column.label : OFF_TRAIL;
            }
        }
        paintRim();

        centreline.resize(nx);
        pathLength = trailStart;
        for (int i = 0; i < nx; ++i) {
            centreline[i] = columns[i].centre;
            if (i >= first && i < last) pathLength += gridSize / columns[i].cosHeading;
        }
        spawn << 0., 0., 0.;
        spawnJitter << 0.5 * platformLength - border - spawnMargin, platformHalfWidth - 0.8;
        finalCentre << trailEnd + 0.5 * platformLength, 0.;
    }

public:
    struct Primitive {
        enum Kind { BOX, RAMP, STAIRS, POLE, PIT, BANK, BUMPS } kind;
        /// centre, yaw of the direction a ramp or a staircase rises in, extent along and across it, height (depth for a pit)
        double u, v, yaw, length, width, height;
        int steps = 1;
        /// BANK only: an annular sector from the angle from in [-pi, pi] to to, less than a turn on, that rises with the radius and fades in and out over the angle fade
        double inner = 0., outer = 0., from = 0., to = 0., fade = 0.;
        /// BOX only: the top's slope across, about the box's centreline
        double roll = 0.;
        /// PIT only: how far below the ground the lowest stone or plate edge standing in it reaches, in the height's units; 0 for a pit cut into the ground
        double rim = 0.;
        /// BUMPS only: wave numbers along and across [1/m], phase and weight of the waves summed over the box, which eases in over fade [m] at its sides
        std::vector<std::array<double, 4>> waves;
        /// BUMPS only: the height of the level terraces the field is rounded to, none at 0
        double terrace = 0.;
        /// BUMPS or a block: ground texture, laid before every primitive but a pit so the obstacles stand on it
        bool texture = false;
        /// BOX only: a block of a field of steps, or a tile of the texture
        bool block = false;
        /// u is arc length along the track's path and v the offset to its left, so the primitive bends with the path
        bool onPath = false;
        /// its height is the one at the track's difficulty, which an e2e law sets, rather than the level-1 one that generateParkour scales by the difficulty
        bool sized = false;
    };

    /// a line or an arc of a track's path, from arc length s0 on
    struct Piece {
        Eigen::Vector2d start;
        double heading, length, curvature, s0;
        /// the unit heading at the start, and an arc's centre
        Eigen::Vector2d along, centre;
        Piece(const Eigen::Vector2d &start, double heading, double length, double curvature, double s0)
            : start(start), heading(heading), length(length), curvature(curvature), s0(s0), along(std::cos(heading), std::sin(heading)),
              centre(curvature == 0. ? start : Eigen::Vector2d(start + Eigen::Vector2d(-along[1], along[0]) / curvature)) {}
    };

    /// the description a parkour track is built from, in its own frame (u, v)
    struct Track {
        double uMin, uMax, vMin, vMax, pathWidth;
        /// above zero the track is fenced: every vertex farther than this from the path is ILLEGAL
        double corridor = 0.;
        Eigen::Vector3d spawn;
        Eigen::Vector2d final;
        std::vector<Eigen::Vector2d> path;
        /// the lines and arcs lineTo and arc lay, which obstacles laid along the path need; points pushed by hand are not among them
        std::vector<Piece> pieces;
        std::vector<Primitive> primitives;
        std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> illegalLines;
        std::vector<std::pair<Eigen::Vector2d, double>> illegalDiscs;
        std::vector<Gap> gaps;
        /// a wheel's line over a row of stepping stones, from the ground before the first to the ground after the last
        std::vector<std::vector<Eigen::Vector2d>> lanes;
        /// gaps and lanes as {from, to} in arc length and an offset, put on the path once it is laid
        std::vector<std::array<double, 3>> pathGaps, pathLanes;

        void lineTo(const Eigen::Vector2d &to) {
            const Eigen::Vector2d from = path.back();
            pieces.push_back({from, std::atan2((to - from)[1], (to - from)[0]), (to - from).norm(), 0., length()});
            const int n = std::max(1, int(std::ceil((to - from).norm() / pathStep)));
            for (int k = 1; k <= n; ++k) path.push_back(from + (to - from) * double(k) / n);
        }
        /// sweep > 0 turns left
        void arc(const Eigen::Vector2d &centre, double sweep) {
            const Eigen::Vector2d arm = path.back() - centre;
            const double radius = arm.norm(), start = std::atan2(arm[1], arm[0]);
            pieces.push_back({path.back(), start + std::copysign(0.5 * M_PI, sweep), std::abs(sweep) * radius, std::copysign(1. / radius, sweep), length()});
            const int n = std::max(1, int(std::ceil(std::abs(sweep) * radius / pathStep)));
            for (int k = 1; k <= n; ++k) path.emplace_back(centre + radius * Eigen::Vector2d(std::cos(start + sweep * k / n), std::sin(start + sweep * k / n)));
        }
        [[nodiscard]] double length() const { return pieces.empty() ? 0. : pieces.back().s0 + pieces.back().length; }
        [[nodiscard]] double heading() const { return pieces.back().heading + pieces.back().curvature * pieces.back().length; }
        /// a turn of sweep from the path's end, sweep > 0 to the left
        void turn(double radius, double sweep) { arc(path.back() + std::copysign(radius, sweep) * Eigen::Vector2d(-std::sin(heading()), std::cos(heading())), sweep); }
        void ahead(double distance) { lineTo(path.back() + distance * Eigen::Vector2d(std::cos(heading()), std::sin(heading()))); }
        [[nodiscard]] const Piece &pieceAt(double s) const {
            RSFATAL_IF(pieces.empty() || s < -1e-9 || s > length() + 1e-9, "arc length " << s << " is off a path of " << length() << " m")
            size_t k = 0;
            while (k + 1 < pieces.size() && s > pieces[k + 1].s0) ++k;
            return pieces[k];
        }
        /// the point offset n to the left of a piece t along it, and the heading there
        static Eigen::Vector2d pointOf(const Piece &piece, double t, double n, double &heading) {
            heading = piece.heading + piece.curvature * t;
            if (piece.curvature == 0.) return piece.start + t * piece.along + n * Eigen::Vector2d(-piece.along[1], piece.along[0]);
            const Eigen::Vector2d radial(std::sin(heading), -std::cos(heading));
            return piece.centre + (1. / piece.curvature - n) * radial;
        }
        /// the point offset n to the left of the path at arc length s, and the path's heading and curvature there
        Eigen::Vector2d at(double s, double n, double *heading = nullptr, double *curvature = nullptr) const {
            const Piece &piece = pieceAt(s);
            double angle;
            const Eigen::Vector2d point = pointOf(piece, s - piece.s0, n, angle);
            if (heading) *heading = angle;
            if (curvature) *curvature = piece.curvature;
            return point;
        }
        /// arc length and left offset of the point of a piece nearest to q, and the distance to it
        static double projectOnto(const Piece &piece, const Eigen::Vector2d &q, double &s, double &n) {
            double t = (q - piece.start).dot(piece.along);
            if (piece.curvature == 0.) {
                const double lateral = (q - piece.start).dot(Eigen::Vector2d(-piece.along[1], piece.along[0])), beyond = t < 0. ? t : std::max(0., t - piece.length);
                s = piece.s0 + std::clamp(t, 0., piece.length);
                n = lateral;
                return beyond == 0. ? std::abs(lateral) : std::hypot(beyond, lateral);
            }
            const Eigen::Vector2d first = piece.start - piece.centre, arm = q - piece.centre;
            /// the angle turned from the piece's start, taken within half a turn of the piece's middle
            double turned = std::atan2(first[0] * arm[1] - first[1] * arm[0], first.dot(arm));
            turned += 2. * M_PI * std::round((0.5 * piece.curvature * piece.length - turned) / (2. * M_PI));
            t = turned / piece.curvature;
            if (t >= 0. && t <= piece.length) {
                const double radius = 1. / std::abs(piece.curvature), r = arm.norm();
                s = piece.s0 + t;
                n = piece.curvature > 0. ? radius - r : r - radius;
                return std::abs(r - radius);
            }
            t = std::clamp(t, 0., piece.length);
            double heading;
            const Eigen::Vector2d offset = q - pointOf(piece, t, 0., heading);
            s = piece.s0 + t;
            n = offset.dot(Eigen::Vector2d(-std::sin(heading), std::cos(heading)));
            return offset.norm();
        }
        /// arc length and left offset of the path point nearest to q, and the distance to it
        double project(const Eigen::Vector2d &q, double &s, double &n) const {
            double nearest = std::numeric_limits<double>::infinity(), pieceS, pieceN;
            for (const Piece &piece : pieces) {
                const double distance = projectOnto(piece, q, pieceS, pieceN);
                if (distance >= nearest) continue;
                nearest = distance;
                s = pieceS;
                n = pieceN;
            }
            return nearest;
        }
        /// keeps a robot from driving round the obstacles between u0 and u1 of a leg along u
        void fence(double u0, double u1, double v, double offset) {
            illegalLines.push_back({{u0, v - offset}, {u1, v - offset}});
            illegalLines.push_back({{u0, v + offset}, {u1, v + offset}});
        }
        static constexpr double pathStep = 0.05;
    };

    /// the canonical layout of a type at difficulty d
    static Track track(GroundType type, double d) {
        std::mt19937 canonical(7919u * (unsigned(type) + 1u));
        return track(type, d, canonical);
    }

    /// the layout at difficulty d, whose laws size the sized primitives and the lengths of the pits and flights; the same draws lay it out at every difficulty
    static Track track(GroundType type, double d, std::mt19937 &rng) {
        Track t;
        const double m = parkourMargin;
        if (type == GroundType::PARKOUR_SLALOM) {
            const double lane = 2.5, back = -2.0, firstPole = 3.0, sway = 1.1, weaveEnd = firstPole + 3. * slalomPoleSpacing + 2.25, turn = 2.25, wide = 1.8;
            t.pathWidth = 1.2;
            t.spawn << 0., lane, 0.;
            t.final << 2.5, back;
            t.path.emplace_back(0., lane);
            t.lineTo({0.5, lane});
            for (double u = 0.5 + Track::pathStep; u < weaveEnd; u += Track::pathStep) {
                const double envelope = smooth((u - 0.5) / (firstPole - 0.5)) * smooth((weaveEnd - u) / 2.25);
                t.path.emplace_back(u, lane + sway * envelope * std::cos(M_PI * (u - firstPole) / slalomPoleSpacing));
            }
            t.lineTo({weaveEnd, lane});
            t.arc({weaveEnd, 0.5 * (lane + back)}, -M_PI);
            t.lineTo(t.final);
            for (int k = 0; k < 4; ++k) {
                t.primitives.push_back({Primitive::POLE, firstPole + k * slalomPoleSpacing, lane, 0., 0.12, 0.12, slalomPoleHeight});
                t.illegalDiscs.push_back({{firstPole + k * slalomPoleSpacing, lane}, 0.4});
            }
            /// driven in -u: a straight run, the slope up to the lip, the gap with its beam, the stairs down
            const double slopeBase = weaveEnd - 3.0, slopeLength = slalomTop / std::tan(slalomSlope), lip = slopeBase - slopeLength, landing = lip - slalomGap;
            const double stairLength = slalomSteps * slalomTread;
            t.primitives.push_back({Primitive::RAMP, slopeBase - 0.5 * slopeLength, back, M_PI, slopeLength, wide, slalomTop});
            t.primitives.push_back({Primitive::BOX, lip - 0.5 * slalomGap, back, 0., 0.1, wide, 0.35});
            /// the gap's floor is the ground, a pit as deep as the ground is
            t.primitives.push_back({Primitive::PIT, lip - 0.5 * slalomGap, back, 0., slalomGap, wide, 0.});
            t.primitives.push_back({Primitive::STAIRS, landing - 0.5 * stairLength, back, 0., stairLength, wide, slalomTop, slalomSteps});
            t.gaps.push_back({{lip, back}, {landing, back}});
            t.illegalLines.push_back({{-m - 1.2, 0.5 * (lane + back)}, {weaveEnd + 1.1, 0.5 * (lane + back)}});
            t.fence(landing - stairLength - 0.4, slopeBase + 0.4, back, 0.5 * wide + 0.35);
            t.uMin = -1.2 - m; t.uMax = weaveEnd + turn + 0.6 + m; t.vMin = back - 1.25 - m; t.vMax = lane + sway + 0.6 + m;
        } else if (type == GroundType::PARKOUR_BOXES) {
            const double wide = 2.0, first = 4.0, length = 2.5, gap = 1.5;
            t.pathWidth = 1.2;
            t.spawn << 0., 0., 0.;
            t.final << first + 2. * length + gap + 3.5, 0.;
            t.path.emplace_back(0., 0.);
            t.lineTo(t.final);
            t.primitives.push_back(sized({Primitive::BOX, first + 0.5 * length, 0., 0., length, wide, boxAt(d)}));
            t.primitives.push_back(sized({Primitive::BOX, first + 1.5 * length + gap, 0., 0., length, wide, 0.75 * boxAt(d)}));
            t.primitives.push_back({Primitive::PIT, first + length + 0.5 * gap, 0., 0., gap, wide, 0.});
            t.gaps.push_back({{first + length, 0.}, {first + length + gap, 0.}});
            t.fence(first - 0.4, first + 2. * length + gap + 0.5, 0., 0.5 * wide + 0.45);
            t.uMin = -1.2 - m; t.uMax = t.final[0] + 1.2 + m; t.vMin = -1.7 - m; t.vMax = 1.7 + m;
        } else if (type == GroundType::PARKOUR_RAMPS) {
            const double wide = 1.8, kicker = 4.0, kickerLength = 1.6, gap = 1.5, landingLength = 1.8, top = 0.6, turnAt = 11.4, radius = 3.0;
            t.pathWidth = 1.2;
            t.spawn << 0., 0., 0.;
            t.final << turnAt + radius, radius + 3.0;
            t.path.emplace_back(0., 0.);
            t.lineTo({turnAt, 0.});
            t.arc({turnAt, radius}, 0.5 * M_PI);
            t.lineTo(t.final);
            const double lip = kicker + kickerLength, landing = lip + gap;
            t.primitives.push_back({Primitive::PIT, lip + 0.5 * gap, 0., 0., gap, wide, 0.4});
            t.primitives.push_back({Primitive::RAMP, kicker + 0.5 * kickerLength, 0., 0., kickerLength, wide, top});
            t.primitives.push_back({Primitive::RAMP, landing + 0.5 * landingLength, 0., M_PI, landingLength, wide, top});
            /// the wall the turn is ridden on: it rises with the radius and fades in before the turn and out after it
            Primitive wall{Primitive::BANK, turnAt, radius, 0., 0., 0., 1.2};
            wall.inner = radius - 0.7; wall.outer = radius + 1.0; wall.from = -115. * deg; wall.to = 25. * deg; wall.fade = 25. * deg;
            t.primitives.push_back(wall);
            t.gaps.push_back({{lip, 0.}, {landing, 0.}});
            t.fence(kicker - 0.4, landing + landingLength + 0.4, 0., 0.5 * wide + 0.55);
            t.illegalDiscs.push_back({{turnAt, radius}, 1.3});
            t.uMin = -1.2 - m; t.uMax = turnAt + wall.outer + m; t.vMin = -1.7 - m; t.vMax = t.final[1] + 1.2 + m;
        } else if (type == GroundType::PARKOUR_PLATFORM) {
            const double wide = 2.0, ramp = 3.5, rampLength = 3.0, deck = 2.5, bridge = 3.0, deck2 = 2.0, top = 1.0;
            /// the deck scales with the difficulty, and the descent splits it into the fewest even risers no taller than the law's, as the e2e stairs down do
            const int steps = std::max(1, int(std::ceil(d * top / riserAt(d) - 1e-9)));
            const double stairLength = steps * treadFor(d * top / steps, flightTread);
            t.pathWidth = 1.0;
            t.spawn << 0., 0., 0.;
            double u = ramp;
            t.primitives.push_back({Primitive::RAMP, u + 0.5 * rampLength, 0., 0., rampLength, wide, top});
            u += rampLength;
            t.primitives.push_back({Primitive::BOX, u + 0.5 * deck, 0., 0., deck, wide, top});
            u += deck;
            t.primitives.push_back({Primitive::BOX, u + 0.5 * bridge, 0., 0., bridge, platformBridgeWidth, top});
            u += bridge;
            t.primitives.push_back({Primitive::BOX, u + 0.5 * deck2, 0., 0., deck2, wide, top});
            u += deck2;
            t.primitives.push_back(sized({Primitive::STAIRS, u + 0.5 * stairLength, 0., M_PI, stairLength, wide, d * top, steps}));
            u += stairLength;
            t.final << u + 3.5, 0.;
            t.path.emplace_back(0., 0.);
            t.lineTo(t.final);
            t.fence(ramp - 0.5, u + 0.5, 0., 0.5 * wide + 0.5);
            t.uMin = -1.2 - m; t.uMax = t.final[0] + 1.2 + m; t.vMin = -1.7 - m; t.vMax = 1.7 + m;
        } else if (type == GroundType::PARKOUR_GAPS) {
            straightDraft(t);
            double s = 4.0, end = s;
            const double scale = pitWidthAt(d) / (*std::max_element(gapWidths.begin(), gapWidths.end()) + gapSpread);
            for (double nominal : gapWidths) {
                const double gap = scale * (nominal + draw(rng, -gapSpread, gapSpread));
                addPit(t, s + 0.5 * gap, gap, pitDepthAt(d));
                end = s + gap;
                s = end + draw(rng, 2.5, 3.5);
            }
            straightTrack(t, end);
        } else if (type == GroundType::PARKOUR_STAIRS) {
            straightDraft(t);
            const bool tallFirst = draw(rng, 0., 1.) < 0.5;
            const double landing = draw(rng, 2., 2.5), between = draw(rng, 1.0, 1.5), landing2 = draw(rng, 2., 2.5);
            straightTrack(t, addStairs(t, d, addStairs(t, d, 4.0, tallFirst, landing) + between, !tallFirst, landing2));
        } else if (type == GroundType::PARKOUR_CURBS) {
            straightDraft(t);
            std::array<double, 8> angles{};
            for (double &angle : angles) angle = draw(rng, -curbAngle, curbAngle);
            double s = 4.0;
            for (size_t k = 0; k < angles.size(); ++k) {
                const double angle = angles[k];
                onPath(t, sized({Primitive::BOX, s, 0., angle, curbWidth, obstacleWidth / std::cos(angle), riserAt(d)}));
                double spacing = draw(rng, curbSpacing, curbSpacing + 0.5);
                /// a wheel's diameter of ground between two curbs on every line a wheel takes, under the largest skew
                if (k + 1 < angles.size())
                    spacing = std::max(spacing, 2. * wheelRadius / (1. - 2. * skewMax) + 0.5 * curbWidth * (1. / std::cos(angle) + 1. / std::cos(angles[k + 1])) +
                                                0.5 * obstacleWidth * std::abs(std::tan(angles[k + 1]) - std::tan(angle)));
                s += spacing;
            }
            straightTrack(t, s);
        } else if (type == GroundType::PARKOUR_STONES) {
            /// the stones follow an S, so each wheel's row is the inner one of a bend and then the outer one
            const double side = sideOf(rng), radius = draw(rng, 6., 7.), bend = 8.5;
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            t.turn(radius, side * bend / radius);
            t.turn(radius, -side * bend / radius);
            finish(t);
            addStones(t, d, 4.0, 2. * bend, rng);
        } else if (type == GroundType::PARKOUR_BUMPS) {
            const double side = sideOf(rng), radius = draw(rng, 5., 7.), field = 12.;
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            for (double share : {0.25, -0.5, 0.25}) t.turn(radius, side * share * field / radius);
            finish(t);
            addBumps(t, 4.0, field, bumpFrequency, bumpTop, bumpFade, rng);
        } else if (type == GroundType::PARKOUR_SLOPES) {
            straightDraft(t);
            double s = addHill(t, 4.0) + draw(rng, 2.5, 3.5);
            const double section = 5. * plateLength + 6. * plateSlot, side = sideOf(rng), peak = draw(rng, 20. * deg, plateRoll);
            Primitive slots{Primitive::PIT, s + 0.5 * section, 0., 0., section, obstacleWidth, std::tan(plateRoll) * 0.5 * obstacleWidth + slotDepth};
            slots.rim = slots.height - slotDepth;
            onPath(t, slots);
            for (double n : {-1.2, -0.6, 0., 0.6, 1.2}) t.pathLanes.push_back({s, s + section, n});
            /// plates rolled to one side across narrow slots, the roll growing a third of its peak from plate to plate and shrinking again
            for (double share : {1. / 3., 2. / 3., 1., 2. / 3., 1. / 3.}) {
                t.pathGaps.push_back({s, s + plateSlot, 0.});
                s += plateSlot;
                Primitive plate{Primitive::BOX, s + 0.5 * plateLength, 0., 0., plateLength, obstacleWidth, 0.};
                plate.roll = side * std::tan(share * peak);
                onPath(t, plate);
                s += plateLength;
            }
            t.pathGaps.push_back({s, s + plateSlot, 0.});
            straightTrack(t, s + plateSlot);
        } else if (type == GroundType::PARKOUR_CIRCUIT) {
            const double side = sideOf(rng), r = draw(rng, circuitRadius, circuitRadius + 0.25), leg = 3.5, flight = roundSteps * treadFor(riserAt(d), roundTread);
            t.path.emplace_back(0., 0.);
            t.lineTo({leg, 0.});
            t.turn(r, side * M_PI);
            t.ahead(leg);
            /// the first turn climbs round stairs, crosses a top and comes down again
            const double first = leg + 0.5 * M_PI * r, top = roundSteps * riserAt(d);
            onPath(t, sized({Primitive::STAIRS, first - flight, 0., 0., flight, obstacleWidth, top, roundSteps}));
            onPath(t, sized({Primitive::BOX, first, 0., 0., flight, obstacleWidth, top}));
            onPath(t, sized({Primitive::STAIRS, first + flight, 0., M_PI, flight, obstacleWidth, top, roundSteps}));
            const double between = leg + M_PI * r;
            for (double along : {1.0, 2.5}) {
                const double angle = draw(rng, -15. * deg, 15. * deg);
                onPath(t, sized({Primitive::BOX, between + along, 0., angle, curbWidth, obstacleWidth / std::cos(angle), riserAt(d)}));
            }
            /// the second turn is jumped across at its apex, and widens by half of what the pit gains on its drawn width, so the pit stays as far inside the inner fence's wheel circle as the drawn pit on the drawn radius
            const double drawn = draw(rng, circuitGap - gapSpread, circuitGap + gapSpread), gap = drawn * pitWidthAt(d) / (circuitGap + gapSpread), apex = r + 0.5 * std::max(0., gap - drawn);
            t.turn(apex, -side * M_PI);
            t.ahead(leg + 1.0);
            t.final = t.path.back();
            fenced(t);
            addPit(t, between + leg + 0.5 * M_PI * apex, gap, pitDepthAt(d));
        } else if (type == GroundType::PARKOUR_BENDS) {
            /// a gap in the middle of a bend, a gap whose landing is the start of the next bend, and curbs met while turning
            const double side = sideOf(rng), wideDrawn = draw(rng, 3.5, 4.5), tight = draw(rng, 2.75, 3.25), scale = pitWidthAt(d) / (bendGap + gapSpread);
            const double inBendDrawn = draw(rng, bendGap - gapSpread, bendGap + gapSpread), turnDrawn = draw(rng, circuitGap - gapSpread, circuitGap + gapSpread);
            const double inBendGap = scale * inBendDrawn, turnGap = scale * turnDrawn;
            /// the bend widens by half of what its pit gains on its drawn width and the run lengthens by all of what the next pit gains, so each pit keeps the room its drawn width leaves
            const double wide = wideDrawn + 0.5 * std::max(0., inBendGap - inBendDrawn), run = 3.0 + std::max(0., turnGap - turnDrawn);
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            t.turn(wide, side * 0.5 * M_PI);
            const double inBend = 4.0 + 0.25 * M_PI * wide;
            t.ahead(run);
            const double turn = t.length();
            t.turn(tight, -side * 0.5 * M_PI);
            finish(t);
            addPit(t, inBend, inBendGap, pitDepthAt(d));
            addPit(t, turn - 0.5 * turnGap, turnGap, pitDepthAt(d));
            for (int k = 0; k < 3; ++k) onPath(t, sized({Primitive::BOX, turn + 1.2 + k * 1.4, 0., 0., curbWidth, obstacleWidth, riserAt(d)}));
        } else if (type == GroundType::PARKOUR_STEPS) {
            const double side = sideOf(rng), radius = draw(rng, 3.5, 4.5);
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            t.turn(radius, side * 0.5 * M_PI);
            t.ahead(10.0 - 3.5);
            finish(t);
            addBlocks(t, 4.0, t.length() - 3.5, stepTopAt(d), 0., 0., 0., false, true, rng);
        } else if (type == GroundType::PARKOUR_MIXED) {
            /// a box, a gap, stepping stones round a bend and a field of steps, each an element of another track
            const double side = sideOf(rng), radius = draw(rng, 4., 5.), box = 1.6, run = 2.0, gap = pitWidthAt(d) / (bendGap + gapSpread) * draw(rng, bendGap - gapSpread, bendGap + gapSpread);
            const double bend = 4.0 + box + run + gap + run;
            t.path.emplace_back(0., 0.);
            t.lineTo({bend, 0.});
            t.turn(radius, side * 0.5 * M_PI);
            const double steps = t.length() + run + 0.5;
            t.ahead(run + 0.5 + 3.0);
            finish(t);
            onPath(t, sized({Primitive::BOX, 4.0 + 0.5 * box, 0., 0., box, obstacleWidth, boxAt(d)}));
            addPit(t, bend - run - 0.5 * gap, gap, pitDepthAt(d));
            addStones(t, d, bend, 0.5 * M_PI * radius - 1.0, rng);
            addBlocks(t, steps, steps + 3.0, stepTopAt(d), 0., 0., 0., false, true, rng);
        } else if (type == GroundType::PARKOUR_ROUGH_HILL) {
            /// e2e SLOPE along an S: an incline up and down, bumps on all of it
            const double side = sideOf(rng), radius = draw(rng, 6., 8.), field = 13., incline = draw(rng, 15. * deg, 20. * deg), ramp = roughHillTop / std::tan(incline);
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            for (double share : {0.25, -0.5, 0.25}) t.turn(radius, side * share * field / radius);
            finish(t);
            const double foot = 4.0 + 0.5 * (field - 2. * ramp - 2.0);
            onPath(t, {Primitive::RAMP, foot + 0.5 * ramp, 0., 0., ramp, obstacleWidth, roughHillTop});
            onPath(t, {Primitive::BOX, foot + ramp + 1.0, 0., 0., 2.0, obstacleWidth, roughHillTop});
            onPath(t, {Primitive::RAMP, foot + 1.5 * ramp + 2.0, 0., M_PI, ramp, obstacleWidth, roughHillTop});
            addBumps(t, 4.0, field, bumpFrequency, roughBumpTop, bumpFade, rng);
        } else if (type == GroundType::PARKOUR_STEPS_INCLINE) {
            const double side = sideOf(rng), radius = draw(rng, 3.5, 4.5);
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            t.turn(radius, side * 0.5 * M_PI);
            t.ahead(10.0 - 3.5);
            finish(t);
            addBlocks(t, 4.0, 4.0 + 2. * inclineTop / inclineGrade + 2.0, inclineJitter, inclineGrade, inclineTop, 0., false, false, rng);
        } else if (type == GroundType::PARKOUR_TERRACES) {
            const double side = sideOf(rng), radius = draw(rng, 5., 7.), field = 13.;
            t.path.emplace_back(0., 0.);
            t.lineTo({4.0, 0.});
            for (double share : {0.25, -0.5, 0.25}) t.turn(radius, side * share * field / radius);
            finish(t);
            /// one wave, its crests within terraceAngle of square to the path, summed to a triangle so the field climbs near its slope bound almost everywhere and its treads stay short
            const double angle = draw(rng, -terraceAngle, terraceAngle), wavenumber = terraceFrequency * draw(rng, 0.75, 1.25), phase = 2. * M_PI * draw(rng, 0., 1.);
            Primitive terraces{Primitive::BUMPS, 4.0 + 0.5 * field, 0., 0., field, obstacleWidth + 2. * terraceFade, terraceTop - 0.5 * terraceStep};
            terraces.fade = terraceFade;
            terraces.terrace = terraceStep;
            for (int m = 1; m <= 7; m += 2) terraces.waves.push_back({m * wavenumber * std::cos(angle), m * wavenumber * std::sin(angle), m * phase, 1. / (m * m)});
            onPath(t, terraces);
        } else {
            RSFATAL(name(type) << " is not a parkour track")
        }
        if (t.corridor > 0.) addTexture(t, rng);
        for (const auto &[from, to, offset] : t.pathGaps) t.gaps.push_back({t.at(from, offset), t.at(to, offset)});
        for (const auto &[from, to, offset] : t.pathLanes) {
            std::vector<Eigen::Vector2d> lane;
            for (double s = from; s < to; s += Track::pathStep) lane.push_back(t.at(s, offset));
            lane.push_back(t.at(to, offset));
            t.lanes.push_back(lane);
        }
        /// a bump field is scaled as far as the painted path allows: no higher or deeper than its top, and the ground under the path, what the field lies on included unless it is texture, no steeper than hillSlope or a terraced field's bound, sampled every 0.1 m along and across it
        const auto ground = [&](double s, double n) {
            double top = 0., height;
            for (const Primitive &q : t.primitives)
                if (q.onPath && q.kind != Primitive::BUMPS && q.kind != Primitive::PIT && primitiveHeight(q, s, n, height)) top = std::max(top, height);
            return top;
        };
        for (Primitive &p : t.primitives) {
            if (p.kind != Primitive::BUMPS) continue;
            RSFATAL_IF(!p.onPath, name(type) << ": a bump field is laid along the path")
            Primitive smooth = p;
            smooth.height = 1.;
            smooth.terrace = 0.;
            /// a terraced field climbs a terrace over no less than the wheel radius and a cell under the largest skew, so a wheel meets one terrace's riser at a time
            const double steepest = p.terrace > 0. ? p.terrace * (1. - 2. * skewMax) / (wheelRadius + cellMax) : std::tan(hillSlope);
            const double probe = 0.02, reach = 0.5 * t.pathWidth + 0.05;
            double largest = 0., scale = std::numeric_limits<double>::infinity(), height, ahead, side;
            /// inside the field's ends, where the ground it eases out against may step
            for (double s = p.u - 0.5 * p.length + probe; s < p.u + 0.5 * p.length - 2. * probe; s += 0.1) {
                double curvature;
                t.at(s, 0., nullptr, &curvature);
                for (double n = -reach; n <= reach + 1e-9; n += 0.1) {
                    primitiveHeight(smooth, s, n, height);
                    primitiveHeight(smooth, s + probe, n, ahead);
                    primitiveHeight(smooth, s, n + probe, side);
                    largest = std::max(largest, std::abs(height));
                    const double stretch = 1. - curvature * n;
                    const Eigen::Vector2d field((ahead - height) / (probe * stretch), (side - height) / probe);
                    Eigen::Vector2d base = Eigen::Vector2d::Zero();
                    if (!p.texture) {
                        const double under = ground(s, n);
                        base << (ground(s + probe, n) - under) / (probe * stretch), (ground(s, n + probe) - under) / probe;
                    }
                    /// the largest scale k with |base + k field| <= steepest
                    const double ff = field.squaredNorm(), bf = base.dot(field), bb = base.squaredNorm();
                    RSFATAL_IF(bb > steepest * steepest, name(type) << ": the ground under a bump field is steeper than " << std::atan(steepest) / deg << " deg already")
                    if (ff > 0.) scale = std::min(scale, (-bf + std::sqrt(bf * bf - ff * (bb - steepest * steepest))) / ff);
                }
            }
            p.height = std::min(p.height / largest, scale);
        }
        return t;
    }

    static constexpr double platformBridgeWidth = 1.1;

private:
    static double draw(std::mt19937 &rng, double low, double high) { return low + (high - low) * std::uniform_real_distribution<double>(0., 1.)(rng); }
    static double sideOf(std::mt19937 &rng) { return draw(rng, 0., 1.) < 0.5 ? 1. : -1.; }

    static Primitive sized(Primitive p) {
        p.sized = true;
        return p;
    }

    static void onPath(Track &t, Primitive p) {
        p.onPath = true;
        t.primitives.push_back(std::move(p));
    }

    /// a straight path along u to lay a straight track's obstacles on before its end is known
    static void straightDraft(Track &t) {
        t.path.assign(1, Eigen::Vector2d::Zero());
        t.lineTo({200., 0.});
    }

    /// the straight path from the spawn to a final zone 3.5 m past end, fenced
    static void straightTrack(Track &t, double end) {
        t.path.assign(1, Eigen::Vector2d::Zero());
        t.pieces.clear();
        t.lineTo({end, 0.});
        finish(t);
    }

    /// the final zone 3.5 m on along the path's last heading, which is along an axis as the zone's square is, and the corridor
    static void finish(Track &t) {
        t.ahead(3.5);
        t.final = t.path.back();
        fenced(t);
    }

    /// the spawn at the path's start facing along it, the corridor, and a map round the path with room for the obstacles
    static void fenced(Track &t) {
        const double reach = 0.5 * obstacleWidth + parkourMargin;
        t.pathWidth = 1.2;
        t.corridor = corridorHalfWidth;
        t.spawn << t.path[0][0], t.path[0][1], std::atan2(t.path[1][1] - t.path[0][1], t.path[1][0] - t.path[0][0]);
        t.uMin = t.vMin = std::numeric_limits<double>::infinity();
        t.uMax = t.vMax = -t.uMin;
        for (const Eigen::Vector2d &p : t.path) {
            t.uMin = std::min(t.uMin, p[0] - reach);
            t.uMax = std::max(t.uMax, p[0] + reach);
            t.vMin = std::min(t.vMin, p[1] - reach);
            t.vMax = std::max(t.vMax, p[1] + reach);
        }
    }

    /// stairs up to a landing and down again: one flight of the law's risers (RIGHT_STAIRS at level 1) and one of risers 2.4 times shorter on deep treads
    static double addStairs(Track &t, double d, double s, bool tallClimb, double landing) {
        const double top = climbSteps * riserAt(d), tall = climbSteps * treadFor(riserAt(d), climbTread), fine = descentSteps * treadFor(top / descentSteps, descentTread);
        const double up = tallClimb ? tall : fine, down = tallClimb ? fine : tall;
        onPath(t, sized({Primitive::STAIRS, s + 0.5 * up, 0., 0., up, obstacleWidth, top, tallClimb ? climbSteps : descentSteps}));
        s += up;
        onPath(t, sized({Primitive::BOX, s + 0.5 * landing, 0., 0., landing, obstacleWidth, top}));
        s += landing;
        onPath(t, sized({Primitive::STAIRS, s + 0.5 * down, 0., M_PI, down, obstacleWidth, top, tallClimb ? descentSteps : climbSteps}));
        return s + down;
    }

    /// up at hillSlope to hillTop, a 2 m top and down again, SLOPE at level 1
    static double addHill(Track &t, double s) {
        const double ramp = hillTop / std::tan(hillSlope), top = 2.0;
        onPath(t, {Primitive::RAMP, s + 0.5 * ramp, 0., 0., ramp, obstacleWidth, hillTop});
        onPath(t, {Primitive::BOX, s + ramp + 0.5 * top, 0., 0., top, obstacleWidth, hillTop});
        onPath(t, {Primitive::RAMP, s + 1.5 * ramp + top, 0., M_PI, ramp, obstacleWidth, hillTop});
        return s + 2. * ramp + top;
    }

    /// HOLES at level 1 along the path from s0: a row of stones per wheel over a pit, each drawn on its own, both under one rise or dip and one bank into each bend; returns where the longer row ends
    static double addStones(Track &t, double d, double s0, double length, std::mt19937 &rng) {
        /// each row reaches past the centreline farther than a vertex of the 4 cm grid lies from it under the largest skew, so the centreline reads a stone wherever either row has one
        const double half = 0.5 * obstacleWidth, overlap = 0.05, rise = stoneRiseAt(d) * draw(rng, -1., 1.), scale = draw(rng, 0.5, 1.), slot = slotShareAt(d);
        /// the bank's slope across the path: it leans into a bend and turns over by less than rollStep between the farthest-apart consecutive stones
        const auto bank = [&](double s) {
            const Piece &piece = t.pieceAt(s);
            if (piece.curvature == 0.) return 0.;
            const double pitch = slotMax + stoneMax / (1. - std::abs(piece.curvature) * corridorHalfWidth);
            const double peak = scale * std::min(stoneBank, 0.9 * rollStep * piece.length / (M_PI * pitch));
            return -std::copysign(std::tan(peak * std::sin(M_PI * (s - piece.s0) / piece.length)), piece.curvature);
        };
        /// how much a length along the path stretches, at its least or most, on the lines a wheel takes on one side within the next 1.5 m
        const auto stretch = [&](double s, double side, bool least) {
            double f = least ? std::numeric_limits<double>::infinity() : 0.;
            for (double ahead : {0., 0.75, 1.5}) {
                double curvature;
                t.at(std::min(s + ahead, t.length()), 0., nullptr, &curvature);
                for (double n : {0., side * corridorHalfWidth}) f = least ? std::min(f, 1. - curvature * n) : std::max(f, 1. - curvature * n);
            }
            return f;
        };
        double end = s0;
        std::array<std::vector<Primitive>, 2> rows;
        std::array<std::vector<double>, 2> lifts;
        for (double side : {1., -1.}) {
            const double centre = side * 0.5 * (half - overlap);
            std::vector<Primitive> &stones = rows[side < 0.];
            double edge = s0;
            while (edge < s0 + length) {
                const double from = edge + slot * draw(rng, slotMin, slotMax) / stretch(edge, side, false);
                /// no shorter than stoneMin on the grid under the largest skew
                const double to = from + draw(rng, stoneMin / (1. - 2. * skewMax), stoneMax) / stretch(from, side, true);
                const double middle = 0.5 * (from + to), roll = d * bank(middle), sine = std::sin(M_PI * (middle - s0) / length);
                Primitive stone{Primitive::BOX, middle, centre, 0., to - from, half + overlap, roll * centre};
                stone.roll = roll;
                stone.onPath = true;
                stone.sized = true;
                stones.push_back(stone);
                lifts[side < 0.].push_back(sine * sine);
                t.pathGaps.push_back({edge, from, side * wheelLane});
                edge = to;
            }
            const double exit = edge + slot * draw(rng, slotMin, slotMax) / stretch(edge, side, false);
            t.pathGaps.push_back({edge, exit, side * wheelLane});
            for (double n : {0.2, 0.4, 0.6, 0.85, 1.1, 1.3}) t.pathLanes.push_back({s0, exit, side * n});
            Primitive floor{Primitive::PIT, 0.5 * (s0 + exit), side * 0.5 * half, 0., exit - s0, half, stoneFloorDepth(d)};
            floor.rim = floor.height - stoneDropAt(d);
            onPath(t, sized(floor));
            end = std::max(end, exit);
        }
        /// the rise, cut so that two stones side by side differ by no more than stoneStep at the overlap's edges and the track does not tilt left and right from stone to stone
        double cut = 1.;
        for (size_t i = 0; i < rows[0].size(); ++i)
            for (size_t j = 0; j < rows[1].size(); ++j) {
                const Primitive &a = rows[0][i], &b = rows[1][j];
                if (std::abs(a.u - b.u) >= 0.5 * (a.length + b.length)) continue;
                const double tilt = std::abs(a.roll - b.roll) * overlap, apart = std::abs(rise * (lifts[0][i] - lifts[1][j]));
                RSFATAL_IF(tilt >= stoneStep, "two stones side by side differ in bank by " << tilt << " m at the overlap's edge")
                if (apart > 0.) cut = std::min(cut, (stoneStep - tilt) / apart);
            }
        for (int row = 0; row < 2; ++row)
            for (size_t k = 0; k < rows[row].size(); ++k) {
                rows[row][k].height += cut * rise * lifts[row][k];
                t.primitives.push_back(rows[row][k]);
            }
        return end;
    }

    /// a straight pit square to the path at arc length s, gap wide, reaching inward on a bend to where the circle of a wheel at the fence meets its edges; declares the gap where it crosses the path
    static void addPit(Track &t, double s, double gap, double depth) {
        double heading, curvature;
        const Eigen::Vector2d centre = t.at(s, 0., &heading, &curvature), along(std::cos(heading), std::sin(heading)), left(-along[1], along[0]);
        const double outer = 0.5 * obstacleWidth, radius = curvature == 0. ? 0. : 1. / std::abs(curvature);
        const double inner = curvature == 0. ? outer : radius - std::sqrt((radius - outer) * (radius - outer) - 0.25 * gap * gap);
        const Eigen::Vector2d middle = centre + std::copysign(0.5 * (inner - outer), curvature) * left;
        RSFATAL_IF(!std::isfinite(inner), "a pit " << gap << " m wide does not fit a bend of radius " << radius)
        t.primitives.push_back(sized({Primitive::PIT, middle[0], middle[1], heading, gap, inner + outer, depth}));
        const auto edge = [&](double offset) {
            double low = std::max(0., s - gap), high = std::min(t.length(), s + gap);
            for (int k = 0; k < 60; ++k) ((t.at(0.5 * (low + high), 0.) - centre).dot(along) < offset ? low : high) = 0.5 * (low + high);
            return 0.5 * (low + high);
        };
        t.pathGaps.push_back({edge(-0.5 * gap), edge(0.5 * gap), 0.});
    }

    /// e2e HEIGHT_MAP along the path from s0: 16 waves around frequency, across the obstacles' width and eased in over fade outside it and at the field's ends, as high as top; track() scales them
    static void addBumps(Track &t, double s0, double length, double frequency, double top, double fade, std::mt19937 &rng) {
        std::uniform_real_distribution<double> uniform(0., 1.);
        std::normal_distribution<double> normal(0., 1.);
        Primitive field{Primitive::BUMPS, s0 + 0.5 * length, 0., 0., length, obstacleWidth + 2. * fade, top};
        field.fade = fade;
        for (int k = 0; k < 16; ++k) {
            const double kx = normal(rng), ky = normal(rng), scale = frequency * (0.5 + uniform(rng)) / std::hypot(kx, ky);
            field.waves.push_back({scale * kx, scale * ky, 2. * M_PI * uniform(rng), uniform(rng)});
        }
        onPath(t, field);
    }

    /// e2e STEPS from s0 to s1 along the path: rows of level blocks side wide along it, the centreline between two rows, each block at least side deep on every line of its row, so a wheel's line along the path never cuts a corner; each drawn up to top over a floor rising at grade to plateau and falling again, eased in over fade at both ends
    static void addBlocks(Track &t, double s0, double s1, double top, double grade, double plateau, double fade, bool texture, bool lawSized, std::mt19937 &rng) {
        const double side = draw(rng, stepMin, stepMax);
        const auto ease = [&](double inside) { if (fade <= 0.) return 1.; const double e = std::sin(0.5 * M_PI * std::clamp(inside / fade, 0., 1.)); return e * e; };
        for (double sign : {1., -1.})
            for (double inner = 0.; inner < 0.5 * obstacleWidth; inner += side)
                for (double from = s0;;) {
                    double stretch = std::numeric_limits<double>::infinity();
                    for (double ahead : {0., 0.5 * side, side}) {
                        double curvature;
                        t.at(std::min(from + ahead, t.length()), 0., nullptr, &curvature);
                        for (double n : {sign * inner, sign * (inner + side)}) stretch = std::min(stretch, 1. - curvature * n);
                    }
                    const double to = from + side / stretch;
                    if (to > s1) break;
                    const double middle = 0.5 * (from + to), floor = grade * std::min({middle - s0, s1 - middle, plateau / std::max(grade, 1e-9)});
                    Primitive block{Primitive::BOX, middle, sign * (inner + 0.5 * side), 0., to - from, side, floor + draw(rng, 0., top) * ease(middle - s0 - 0.5 * side) * ease(s1 - middle - 0.5 * side)};
                    block.texture = texture;
                    block.block = true;
                    block.sized = lawSized;
                    onPath(t, block);
                    from = to;
                }
    }

    /// the ground under the obstacles, across their width: bumps, or level tiles on a third of the runs no obstacle stands in, between the pits, bump fields and fields of blocks it stops at; START and FINAL level, and the ground level within texturePad of a pit, where a jump pushes off or lands
    static void addTexture(Track &t, std::mt19937 &rng) {
        struct Span { double from, to; bool pit; };
        std::vector<Span> spans, obstacles;
        for (const Primitive &p : t.primitives) {
            double from = p.u - 0.5 * (std::abs(std::cos(p.yaw)) * p.length + std::abs(std::sin(p.yaw)) * p.width), to = 2. * p.u - from, s, n;
            if (p.onPath && p.kind != Primitive::PIT && p.kind != Primitive::BUMPS && !p.block) {
                obstacles.push_back({from, to, false});
                continue;
            }
            if (!p.onPath) {
                from = std::numeric_limits<double>::infinity();
                to = -from;
                /// only the part over the obstacles' band counts: a pit on a bend reaches inward, where the path's arc length runs fast
                const int across = int(std::ceil(p.width / 0.2));
                for (double a : {-0.5, 0., 0.5})
                    for (int c = 0; c <= across; ++c) {
                        t.project(Eigen::Vector2d(p.u, p.v) + Eigen::Rotation2Dd(p.yaw) * Eigen::Vector2d(a * p.length, (double(c) / across - 0.5) * p.width), s, n);
                        if (std::abs(n) > 0.5 * obstacleWidth) continue;
                        from = std::min(from, s);
                        to = std::max(to, s);
                    }
                if (from > to) continue;
            }
            spans.push_back({from, to, p.kind == Primitive::PIT});
        }
        std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) { return a.from < b.from; });
        const double end = t.length() - parkourZone;
        spans.push_back({end, end, false});
        double from = parkourZone;
        bool landing = false;
        for (size_t k = 0; k < spans.size(); ++k) {
            if (spans[k].from <= from) {
                if (spans[k].to >= from) { landing = spans[k].to > from ? spans[k].pit : landing || spans[k].pit; from = spans[k].to; }
                continue;
            }
            bool takeOff = false;
            for (size_t j = k; j < spans.size() && spans[j].from <= spans[k].from + 1e-9; ++j) takeOff = takeOff || spans[j].pit;
            const double a = from + (landing ? texturePad : 0.), b = std::min(spans[k].from, end) - (takeOff ? texturePad : 0.);
            if (b - a > 2. * textureFade) {
                /// a tile's edge just before an obstacle's riser would make it a step with a short tread
                const bool clear = std::none_of(obstacles.begin(), obstacles.end(), [&](const Span &o) { return o.to > a && o.from < b; });
                if (draw(rng, 0., 1.) < 1. / 3. && clear) addBlocks(t, a, b, tileTop, 0., 0., textureFade, true, false, rng);
                else {
                    addBumps(t, a, b - a, textureFrequency, textureTop, textureFade, rng);
                    t.primitives.back().texture = true;
                }
            }
            from = spans[k].to;
            landing = spans[k].pit;
        }
    }

    /// a bump field's height from the sum of its waves at a point of its frame: eased out over fade at its ends and sides, and levelled to its terraces if it has them
    static double bumpHeight(const Primitive &p, double along, double across, double waves) {
        const auto ease = [&](double inside) { if (inside >= p.fade) return 1.; const double s = std::sin(0.5 * M_PI * std::max(inside, 0.) / p.fade); return s * s; };
        const double height = p.height * waves * ease(0.5 * p.length - std::abs(along)) * ease(0.5 * p.width - std::abs(across));
        return p.terrace > 0. ? p.terrace * std::round(height / p.terrace) : height;
    }

    /// the sum of a bump field's waves on a lattice of its frame spaced step apart from its corner, each wave turned from point to point along a row by a rotation rather than a cosine
    static std::vector<double> waveLattice(const Primitive &p, double step, int columns, int rows) {
        std::vector<double> sum(size_t(rows) * columns, 0.);
        for (const auto &wave : p.waves) {
            const double turn = 2. * M_PI * wave[0] * step, turnCos = std::cos(turn), turnSin = std::sin(turn);
            for (int row = 0; row < rows; ++row) {
                const double start = 2. * M_PI * (-0.5 * wave[0] * p.length + wave[1] * (row * step - 0.5 * p.width)) + wave[2];
                double c = std::cos(start), s = std::sin(start), *at = &sum[size_t(row) * columns];
                for (int column = 0; column < columns; ++column) {
                    at[column] += wave[3] * c;
                    const double next = c * turnCos - s * turnSin;
                    s = s * turnCos + c * turnSin;
                    c = next;
                }
            }
        }
        return sum;
    }

public:
    /// the height of a primitive over a point of the track frame, or false outside its footprint
    static bool primitiveHeight(const Primitive &p, double u, double v, double &height) {
        const double c = std::cos(p.yaw), s = std::sin(p.yaw), along = c * (u - p.u) + s * (v - p.v), across = -s * (u - p.u) + c * (v - p.v);
        if (p.kind == Primitive::POLE) {
            height = p.height;
            return std::hypot(along, across) <= 0.5 * p.width;
        }
        if (p.kind == Primitive::BANK) {
            const double radius = std::hypot(along, across);
            double angle = std::atan2(across, along);
            if (angle < p.from) angle += 2. * M_PI;
            if (radius < p.inner || radius > p.outer || angle > p.to) return false;
            const double rise = (radius - p.inner) / (p.outer - p.inner);
            height = p.height * rise * rise * smooth((angle - p.from) / p.fade) * smooth((p.to - angle) / p.fade);
            return true;
        }
        if (std::abs(along) > 0.5 * p.length || std::abs(across) > 0.5 * p.width) return false;
        if (p.kind == Primitive::BUMPS) {
            double waves = 0.;
            for (const auto &wave : p.waves) waves += wave[3] * std::cos(2. * M_PI * (wave[0] * along + wave[1] * across) + wave[2]);
            height = bumpHeight(p, along, across, waves);
            return true;
        }
        const double t = std::clamp(along / p.length + 0.5, 0., 1.);
        height = p.kind == Primitive::RAMP ? p.height * t
               : p.kind == Primitive::STAIRS ? p.height * (std::min(p.steps - 1, int(t * p.steps)) + 1.) / p.steps
               : p.height + p.roll * across;
        return true;
    }

private:
    void generateParkour(GroundType type, double d, std::mt19937 &gen, bool randomize) {
        std::mt19937 canonical(7919u * (unsigned(type) + 1u));
        const Track t = track(type, d, randomize ? gen : canonical);
        std::uniform_real_distribution<double> uniform(0., 1.);
        const auto skew = [&]() { return parkourSkew * (2. * uniform(gen) - 1.); };
        /// the paper's affine map also shears x and y with z, which a height grid cannot hold
        Eigen::Matrix2d map = Eigen::Matrix2d::Identity();
        double tiltX = 0., tiltY = 0.;
        if (randomize) {
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) map(i, j) += skew();
            tiltX = skew();
            tiltY = skew();
        }
        const Eigen::Matrix2d inverse = map.inverse();
        const auto boundsOf = [&](double uMin, double uMax, double vMin, double vMax) {
            Eigen::Vector2d low = Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()), high = -low;
            for (const Eigen::Vector2d corner : {Eigen::Vector2d(uMin, vMin), Eigen::Vector2d(uMax, vMin), Eigen::Vector2d(uMin, vMax), Eigen::Vector2d(uMax, vMax)}) {
                low = low.cwiseMin(map * corner);
                high = high.cwiseMax(map * corner);
            }
            return std::array<double, 4>{low[0], high[0], low[1], high[1]};
        };
        /// calls visit(index, u, v) on the grid vertices that may lie in the box of the track frame
        const auto forTrackBox = [&](double uMin, double uMax, double vMin, double vMax, auto &&visit) {
            const auto b = boundsOf(uMin, uMax, vMin, vMax);
            forBox(b[0], b[1], b[2], b[3], [&](size_t index, double x, double y) {
                const Eigen::Vector2d p = inverse * Eigen::Vector2d(x, y);
                visit(index, p[0], p[1]);
            });
        };
        const auto bounds = boundsOf(t.uMin, t.uMax, t.vMin, t.vMax);
        setGrid(bounds[0], bounds[1], bounds[2], bounds[3]);

        /// the farthest from the path that the corridor or a primitive laid along it reaches
        double reach = t.corridor;
        for (const Primitive &p : t.primitives)
            if (p.onPath) reach = std::max(reach, std::abs(p.v) + 0.5 * (std::abs(std::sin(p.yaw)) * p.length + std::abs(std::cos(p.yaw)) * p.width));
        /// arc length, left offset and distance of the nearest point of the path, for every vertex within reach of it
        std::vector<double> pathS, pathN, pathDistance;
        if (reach > 0.) {
            pathS.assign(heights.size(), 0.);
            pathN.assign(heights.size(), 0.);
            pathDistance.assign(heights.size(), std::numeric_limits<double>::infinity());
            for (const Piece &piece : t.pieces) {
                Eigen::Vector2d low = Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()), high = -low;
                double heading;
                for (double along = 0.;; along = std::min(piece.length, along + 0.2)) {
                    low = low.cwiseMin(Track::pointOf(piece, along, 0., heading));
                    high = high.cwiseMax(Track::pointOf(piece, along, 0., heading));
                    if (along >= piece.length) break;
                }
                const auto b = boundsOf(low[0] - reach, high[0] + reach, low[1] - reach, high[1] + reach);
                const int c0 = std::max(0, columnOf(b[0]) - 1), c1 = std::min(nx - 1, columnOf(b[1]) + 1), r0 = std::max(0, rowOf(b[2]) - 1), r1 = std::min(ny - 1, rowOf(b[3]) + 1);
                const Eigen::Vector2d left(-piece.along[1], piece.along[0]), step = inverse.col(0) * gridSize;
                const double radius = piece.curvature == 0. ? 0. : 1. / std::abs(piece.curvature);
                /// a row is walked in the track frame by a constant step, and a vertex is projected only if no nearer piece and no bound on its distance rules it out
                for (int row = r0; row <= r1; ++row) {
                    Eigen::Vector2d q = inverse * Eigen::Vector2d(xAt(c0), yAt(row));
                    for (int column = c0; column <= c1; ++column, q += step) {
                        const size_t index = size_t(row) * nx + column;
                        const double bound = std::min(pathDistance[index], reach);
                        if (piece.curvature == 0. ? std::abs((q - piece.start).dot(left)) > bound
                                                  : std::abs((q - piece.centre).squaredNorm() - radius * radius) > bound * (2. * radius + bound)) continue;
                        double s, n;
                        const double distance = Track::projectOnto(piece, q, s, n);
                        if (distance >= pathDistance[index]) continue;
                        pathDistance[index] = distance;
                        pathS[index] = s;
                        pathN[index] = n;
                    }
                }
            }
        }

        std::vector<double> canon(heights.size(), 0.), rim(heights.size(), 0.);
        std::vector<uint8_t> pitFloor(heights.size(), 0), covered(heights.size(), 0);
        /// pits first, so whatever stands in a pit stands on its floor, then the texture the obstacles stand on
        for (int layer = 0; layer < 3; ++layer)
            for (const Primitive &p : t.primitives) {
                if ((p.kind == Primitive::PIT ? 0 : p.texture ? 1 : 2) != layer) continue;
                RSFATAL_IF(p.roll != 0. && p.kind != Primitive::BOX, name(type) << ": only a BOX has a roll")
                /// a bump field's waves are summed once on a lattice at the grid's spacing and read bilinearly: a cosine per wave at every vertex cost more than the rest of a build
                const int columns = int(std::ceil(p.length / gridSize)) + 1, rows = int(std::ceil(p.width / gridSize)) + 1;
                const std::vector<double> lattice = p.kind == Primitive::BUMPS ? waveLattice(p, gridSize, columns, rows) : std::vector<double>();
                const double yawCos = std::cos(p.yaw), yawSin = std::sin(p.yaw);
                const auto heightOf = [&](double u, double v, double &height) {
                    if (p.kind != Primitive::BUMPS) return primitiveHeight(p, u, v, height);
                    const double along = yawCos * (u - p.u) + yawSin * (v - p.v), across = -yawSin * (u - p.u) + yawCos * (v - p.v);
                    if (std::abs(along) > 0.5 * p.length || std::abs(across) > 0.5 * p.width) return false;
                    const double fa = std::clamp((along + 0.5 * p.length) / gridSize, 0., columns - 1.), fc = std::clamp((across + 0.5 * p.width) / gridSize, 0., rows - 1.);
                    const int i = std::min(int(fa), columns - 2), j = std::min(int(fc), rows - 2);
                    const double ta = fa - i, tc = fc - j, *at = &lattice[size_t(j) * columns + i];
                    height = bumpHeight(p, along, across, (1. - tc) * ((1. - ta) * at[0] + ta * at[1]) + tc * ((1. - ta) * at[columns] + ta * at[columns + 1]));
                    return true;
                };
                const auto lay = [&](size_t index, double u, double v) {
                    double height;
                    if (!heightOf(u, v, height)) return;
                    const double scale = p.sized ? 1. : d;
                    height *= scale;
                    (p.kind == Primitive::PIT ? pitFloor : covered)[index] = 1;
                    if (p.kind == Primitive::PIT && -height <= canon[index]) rim[index] = scale * p.rim;
                    canon[index] = p.kind == Primitive::PIT ? std::min(canon[index], -height)
                                 : p.kind == Primitive::BUMPS ? canon[index] + height
                                 : std::max(canon[index], height);
                };
                if (!p.onPath) {
                    const double reach = p.kind == Primitive::BANK ? p.outer : 0.5 * std::hypot(p.length, p.width);
                    forTrackBox(p.u - reach, p.u + reach, p.v - reach, p.v + reach, lay);
                    continue;
                }
                /// the box of the track frame that the primitive's footprint along the path covers, sampled closer than a bend can bulge between samples
                const double c = std::abs(std::cos(p.yaw)), sn = std::abs(std::sin(p.yaw));
                const double from = std::max(0., p.u - 0.5 * (c * p.length + sn * p.width)), to = std::min(t.length(), p.u + 0.5 * (c * p.length + sn * p.width));
                const double nMin = p.v - 0.5 * (sn * p.length + c * p.width), nMax = p.v + 0.5 * (sn * p.length + c * p.width);
                Eigen::Vector2d low = Eigen::Vector2d::Constant(std::numeric_limits<double>::infinity()), high = -low;
                for (double s = from;; s = std::min(to, s + 0.1)) {
                    for (double n : {nMin, nMax}) {
                        low = low.cwiseMin(t.at(s, n));
                        high = high.cwiseMax(t.at(s, n));
                    }
                    if (s >= to) break;
                }
                forTrackBox(low[0], high[0], low[1], high[1], [&](size_t index, double, double) {
                    if (pathDistance[index] <= reach) lay(index, pathS[index], pathN[index]);
                });
            }
        /// a pit's floor is off the trail wherever no other primitive covers it, however shallow the level leaves it
        for (size_t k = 0; k < pitFloor.size(); ++k) pitFloor[k] = pitFloor[k] && !covered[k];
        const Eigen::Vector2d spawnWorld = map * t.spawn.head<2>();
        for (int row = 0; row < ny; ++row)
            for (int column = 0; column < nx; ++column)
                heights[row * nx + column] = canon[row * nx + column] + tiltX * (xAt(column) - spawnWorld[0]) + tiltY * (yAt(row) - spawnWorld[1]);

        /// a line of the track frame, painted by walking it and marking the vertices across it
        const auto paint = [&](const std::vector<Eigen::Vector2d> &line, double width, Label label) {
            const double step = gridSize / 3.;
            for (size_t k = 0; k + 1 < line.size(); ++k) {
                const Eigen::Vector2d from = map * line[k], to = map * line[k + 1];
                const double length = (to - from).norm();
                if (length < 1e-12) continue;
                const Eigen::Vector2d normal(-(to - from)[1] / length, (to - from)[0] / length);
                const int along = std::max(1, int(std::ceil(length / step))), across = std::max(1, int(std::ceil(0.5 * width / step)));
                for (int a = 0; a <= along; ++a)
                    for (int c = -across; c <= across; ++c) {
                        const Eigen::Vector2d p = from + (to - from) * double(a) / along + normal * (0.5 * width * c / across);
                        const int column = columnOf(p[0]), row = rowOf(p[1]);
                        if (column >= 0 && column < nx && row >= 0 && row < ny) labels[row * nx + column] = label;
                    }
            }
        };
        const auto paintZone = [&](const Eigen::Vector2d &centre, Label label) {
            forTrackBox(centre[0] - parkourZone, centre[0] + parkourZone, centre[1] - parkourZone, centre[1] + parkourZone, [&](size_t index, double u, double v) {
                if (std::abs(u - centre[0]) <= parkourZone && std::abs(v - centre[1]) <= parkourZone) labels[index] = label;
            });
        };
        if (t.corridor > 0.)
            for (size_t k = 0; k < labels.size(); ++k) labels[k] = pathDistance[k] <= t.corridor ? OFF_TRAIL : ILLEGAL;
        for (const auto &line : t.illegalLines) paint({line.first, line.second}, 0.25, ILLEGAL);
        for (const auto &disc : t.illegalDiscs)
            forTrackBox(disc.first[0] - disc.second, disc.first[0] + disc.second, disc.first[1] - disc.second, disc.first[1] + disc.second, [&](size_t index, double u, double v) {
                if (std::hypot(u - disc.first[0], v - disc.first[1]) <= disc.second) labels[index] = ILLEGAL;
            });
        if (t.corridor > 0.) {
            for (size_t k = 0; k < labels.size(); ++k)
                if (pathDistance[k] <= 0.5 * t.pathWidth) labels[k] = TRAIL;
        } else {
            paint(t.path, t.pathWidth, TRAIL);
        }
        paintZone(t.spawn.head<2>(), START);
        paintZone(t.final, FINAL);
        for (size_t k = 0; k < labels.size(); ++k)
            if (pitFloor[k]) {
                if (labels[k] == TRAIL) labels[k] = OFF_TRAIL;
                pitDrop[k] = float(std::max(0., -canon[k] - rim[k]));
            }

        /// the paper's boundary bleed: a vertex on a semantic boundary takes a neighbour's label with probability labelFlipProb
        if (randomize && labelFlipProb > 0.) {
            const std::vector<uint8_t> painted = labels;
            const std::array<int, 4> neighbour = {-1, 1, -nx, nx};
            for (int row = 1; row < ny - 1; ++row)
                for (int column = 1; column < nx - 1; ++column) {
                    const int index = row * nx + column, start = int(4. * uniform(gen)) % 4;
                    for (int k = 0; k < 4; ++k) {
                        const uint8_t other = painted[index + neighbour[(start + k) % 4]];
                        if (other == painted[index]) continue;
                        if (uniform(gen) < labelFlipProb) labels[index] = other;
                        break;
                    }
                }
        }
        paintRim();

        const Eigen::Vector2d heading = map * Eigen::Vector2d(std::cos(t.spawn[2]), std::sin(t.spawn[2]));
        spawn << spawnWorld[0], spawnWorld[1], std::atan2(heading[1], heading[0]);
        parkourMap = map;
        parkourTilt << tiltX, tiltY;
        spawnJitter << 0.5, 0.5;
        finalCentre = map * t.final;
        for (const Gap &gap : t.gaps) gaps.push_back({map * gap.from, map * gap.to});
        pathLength = 0.;
        for (size_t k = 0; k + 1 < t.path.size(); ++k) {
            if ((t.path[k] - t.final).cwiseAbs().maxCoeff() <= parkourZone) break;
            pathLength += (map * (t.path[k + 1] - t.path[k])).norm();
        }
    }
};

}
