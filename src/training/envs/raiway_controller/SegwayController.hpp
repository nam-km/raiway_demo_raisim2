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
#include <random>
#include <string>
#include <vector>

#include "raisim/World.hpp"
#include "../../Yaml.hpp"
#include "../../BasicEigenTypes.hpp"
#include "RandomHeightMapGenerator.hpp"

namespace raisim {

    /// the MDP of "Autonomous Trail Racing with a Bicycle Robot" (TENa) on RAIWAY: no velocity command, the terrain's semantic layer says where to go
    class RaiboController {

    public:
        using Terrain = RandomHeightMapGenerator;
        enum FailCause { FAIL_NONE = -1, FAIL_CONTACT, FAIL_JOINT, FAIL_ILLEGAL, FAIL_CAUSES };

        static constexpr int nJoints_ = 6, actionDim_ = 6, gcDim_ = 13, gvDim_ = 12;
        static constexpr std::array<double, 6> nominalJoints_ = {0.8, -1.6, 0, 0.8, -1.6, 0};
        static constexpr std::array<int, 4> legJoints_ = {0, 1, 3, 4};
        static constexpr std::array<int, 2> wheelJoints_ = {2, 5};
        static constexpr std::array<const char *, 2> wheelBodies_ = {"Segway_L_WHEEL", "Segway_R_WHEEL"};
        /// scan rows run along the heading, row 0 nearest the robot; ppo reads the layout through these offsets
        static constexpr int scanRows_ = 16, scanCols_ = 16, scanN_ = scanRows_ * scanCols_;
        static constexpr int standAt_ = 16, scanHeightAt_ = 17, scanSemanticAt_ = scanHeightAt_ + scanN_, lastActionAt_ = scanSemanticAt_ + scanN_;
        static constexpr int obDim_ = lastActionAt_ + actionDim_;
        /// the critic adds the base linear velocity, the base pose against the final zone and the time left
        static constexpr int valueObDim_ = obDim_ + 3 + 6 + 1;
        /// the standing command and the semantic layer are 0 or 1 and stay out of the running normalization
        [[nodiscard]] static constexpr bool isBooleanOb(int k) { return k == standAt_ || (k >= scanSemanticAt_ && k < lastActionAt_); }

        inline bool create(raisim::World *world) {
            world_ = world;
            segway_ = reinterpret_cast<raisim::ArticulatedSystem *>(world->getObject("robot"));
            gc_.setZero(gcDim_);
            gv_.setZero(gvDim_);
            jointLimit_ = segway_->getJointLimits();
            /// raisim keeps a velocity limit per body, that of the joint into it
            for (int k = 0; k < 2; k++) wheelSpeedLimit_[k] = segway_->getJointVelocityLimits()[segway_->getBodyIdx(wheelBodies_[k])];

            nominalJointConfig_ = Eigen::Map<const Eigen::VectorXd>(nominalJoints_.data(), nominalJoints_.size());
            jointPosTarget_.setZero(nJoints_);
            jointVelTarget_.setZero(nJoints_);
            action_.setZero(actionDim_);
            target_.setZero(actionDim_);
            previousTarget_.setZero(actionDim_);

            jointPgain_.setZero(gvDim_);
            jointPgain_.tail(6) << 50., 50., 0., 50., 50., 0.;
            jointDgain_.setZero(gvDim_);
            jointDgain_.tail(6) << 0.5, 0.5, 4.0, 0.5, 0.5, 4.0;

            /// the wheels and the shanks may touch the terrain; anything else is the upper body
            for (const char *name : {"Segway_L_WHEEL", "Segway_R_WHEEL", "Segway_L_SHANK", "Segway_R_SHANK"})
                contactBodies_.push_back(segway_->getBodyIdx(name));

            obDouble_.setZero(obDim_);
            valueObDouble_.setZero(valueObDim_);
            scanPoint_.assign(scanN_, Eigen::Vector3d::Zero());
            scanOnTrail_.assign(scanN_, false);
            driftedScanHeight_.assign(scanN_, 0.0);
            driftedScanOnTrail_.assign(scanN_, false);
            jointTorque_.setZero(nJoints_);
            requestedTorque_.setZero(nJoints_);
            previousTorque_.setZero(nJoints_);
            prepreviousTorque_.setZero(nJoints_);
            prepreviousTarget_.setZero(actionDim_);
            targetWeight_.setOnes(actionDim_);
            for (int j : wheelJoints_) targetWeight_[j] = 0.08;
            torqueLimit_ = segway_->getActuationUpperLimits().e().tail(nJoints_);

            stepDataTag_ = {"exploration_rew", "survival_rew", "trackstand_rew", "leg_action_rate_rew", "wheel_action_rate_rew",
                            "joint_vel_rew", "joint_power_rew", "torque_rew", "torque_limit_rew", "mor_rew", "target_rate_rew",
                            "target_accel_rew", "torque_rate_rew", "joint_limit_rew", "stumble_rew",
                            "forward_speed", "on_trail", "in_final_zone", "driving", "flight", "stumble"};
            stepData_.setZero(stepDataTag_.size());
            return true;
        }

        inline void readYaml(const Yaml::Node &cfg) {
            READ_YAML(bool, testMode_, cfg["test_mode"])
            RSFATAL_IF(cfg["action"].Size() != 1, "environment.action holds leg_target_reach only: the policy's tanh output spans the leg joints' range, "
                                                  "that far past it, and the wheels' URDF speed limit")
            READ_YAML(double, legTargetReach_, cfg["action"]["leg_target_reach"])
            RSFATAL_IF(legTargetReach_ < 0.0, "action.leg_target_reach must be nonnegative")

            RSFATAL_IF(!cfg["scan"]["center_ahead"].IsNone(), "scan.center_ahead is gone: scan.rows_ahead lists every row's distance ahead of the base")
            const Yaml::Node &rowsAhead = cfg["scan"]["rows_ahead"];
            RSFATAL_IF(!rowsAhead.IsSequence() || rowsAhead.Size() != size_t(scanRows_), "scan.rows_ahead is a block list, one `- value` per line, of the " << scanRows_ << " rows' distances ahead of the base")
            int row = 0;
            for (auto it = rowsAhead.Begin(); it != rowsAhead.End(); it++, row++) {
                scanRowAhead_[row] = (*it).second.template As<double>(std::nan(""));
                RSFATAL_IF(!std::isfinite(scanRowAhead_[row]) || (row > 0 && scanRowAhead_[row] <= scanRowAhead_[row - 1]), "scan.rows_ahead must be numbers that increase")
            }
            READ_YAML(double, scanResolution_, cfg["scan"]["resolution"])
            READ_YAML(double, scanHeightNoise_, cfg["scan"]["height_noise"])
            READ_YAML(double, scanDrift_, cfg["scan"]["drift"])
            READ_YAML(double, labelFlipProb_, cfg["scan"]["label_flip_prob"])
            READ_YAML(double, labelBlockProb_, cfg["scan"]["label_block_prob"])
            READ_YAML(double, labelFarFlipProb_, cfg["scan"]["label_far_flip_prob"])

            READ_YAML(double, explorationWeight_, cfg["reward"]["exploration"])
            READ_YAML(double, survivalWeight_, cfg["reward"]["survival"])
            READ_YAML(double, trackstandWeight_, cfg["reward"]["trackstand"])
            READ_YAML(double, trackstandPosture_, cfg["reward"]["trackstand_posture"])
            RSFATAL_IF(trackstandPosture_ < 0.0, "reward.trackstand_posture must be nonnegative")
            READ_YAML(double, vMin_, cfg["reward"]["v_min"])
            READ_YAML(double, legActionRateWeight_, cfg["reward"]["leg_action_rate"])
            READ_YAML(double, wheelActionRateWeight_, cfg["reward"]["wheel_action_rate"])
            READ_YAML(double, jointVelWeight_, cfg["reward"]["joint_vel"])
            READ_YAML(double, jointPowerWeight_, cfg["reward"]["joint_power"])
            READ_YAML(bool, penaltiesMultiply_, cfg["reward"]["penalties_multiply"])
            READ_YAML(double, penaltyGain_, cfg["reward"]["penalty_gain"])
            READ_YAML(double, torqueWeight_, cfg["reward"]["torque"])
            READ_YAML(double, torqueLimitWeight_, cfg["reward"]["torque_limit"])
            READ_YAML(double, morWeight_, cfg["reward"]["mor"])
            READ_YAML(double, targetRateWeight_, cfg["reward"]["target_rate"])
            READ_YAML(double, targetAccelWeight_, cfg["reward"]["target_accel"])
            READ_YAML(double, torqueRateWeight_, cfg["reward"]["torque_rate"])
            READ_YAML(double, jointLimitWeight_, cfg["reward"]["joint_limit"])
            READ_YAML(double, jointLimitMargin_, cfg["reward"]["joint_limit_margin"])
            READ_YAML(double, stumbleWeight_, cfg["reward"]["stumble"])
            READ_YAML(double, stumbleHeight_, cfg["reward"]["stumble_height"])
            RSFATAL_IF(jointLimitMargin_ < 0.0, "reward.joint_limit_margin must be nonnegative")
            RSFATAL_IF(stumbleHeight_ <= 0.0 || stumbleHeight_ >= Terrain::wheelRadius, "reward.stumble_height must lie between the wheel's lowest point and its axle, " << Terrain::wheelRadius << " m up")
            RSFATAL_IF(penaltyGain_ <= 0.0, "reward.penalty_gain must be positive")
            bool emMor = false;
            READ_YAML(bool, emMor, cfg["actuator"]["em_mor"])
            RSFATAL_IF(morWeight_ != 0.0 && !emMor, "reward.mor charges torque past the EM-MOR, which actuator.em_mor: False does not model")
            for (double weight : {legActionRateWeight_, wheelActionRateWeight_, jointVelWeight_, jointPowerWeight_, torqueWeight_,
                                  torqueLimitWeight_, morWeight_, targetRateWeight_, targetAccelWeight_, torqueRateWeight_, jointLimitWeight_, stumbleWeight_})
                RSFATAL_IF(weight > 0.0, "a penalty's weight in reward must not be positive: " << weight)
            RSFATAL_IF(vMin_ <= 0.0, "reward.v_min must be positive")

            READ_YAML(double, jointPositionMargin_, cfg["termination"]["joint_position_margin"])
            READ_YAML(double, jointVelocityLimit_, cfg["termination"]["joint_velocity_limit"])
            READ_YAML(bool, jointLimitsTerminate_, cfg["termination"]["joint_limits"])
            READ_YAML(double, pitFallDepth_, cfg["termination"]["pit_fall_depth"])
            RSFATAL_IF(pitFallDepth_ <= Terrain::pitFloorBand, "termination.pit_fall_depth must be over " << Terrain::pitFloorBand << " m: a wheel on the lip of a shallower pit reads as on its floor")
            setTargetRange();
        }

        /// a = -1, 0, 1 give targetLow_, targetZero_, targetHigh_: leg positions from the joint limits less the termination margin to legTargetReach_ past them, wheel speeds up to the URDF's
        void setTargetRange() {
            targetZero_ = nominalJointConfig_;
            targetLow_.setZero(actionDim_);
            targetHigh_.setZero(actionDim_);
            for (int j : legJoints_) {
                targetLow_[j] = jointLimit_[6 + j][0] + jointPositionMargin_ - legTargetReach_;
                targetHigh_[j] = jointLimit_[6 + j][1] - jointPositionMargin_ + legTargetReach_;
            }
            /// the URDF's 25 rad/s, which termination.joint_velocity_limit takes for the legs, is about the EM-MOR's no-load speed at the joint (24 to 27 rad/s over the bus voltages)
            for (int k = 0; k < 2; k++) {
                const int j = wheelJoints_[k];
                targetZero_[j] = 0.0;
                targetLow_[j] = -wheelSpeedLimit_[k];
                targetHigh_[j] = wheelSpeedLimit_[k];
            }
            for (int j = 0; j < actionDim_; j++)
                RSFATAL_IF(!std::isfinite(targetLow_[j]) || !std::isfinite(targetHigh_[j]) || !(targetLow_[j] < targetZero_[j] && targetZero_[j] < targetHigh_[j]),
                           "joint " << j << " has no finite target range around its nominal target: [" << targetLow_[j] << ", " << targetHigh_[j] << "]")
        }

        /// each joint's target is linear in a on either side of a = 0, so the nominal pose sits at 0 however lopsided the range is
        [[nodiscard]] Eigen::VectorXd targetOf(const Eigen::VectorXd &a) const {
            Eigen::VectorXd target(actionDim_);
            for (int j = 0; j < actionDim_; j++)
                target[j] = targetZero_[j] + a[j] * (a[j] > 0.0 ? targetHigh_[j] - targetZero_[j] : targetZero_[j] - targetLow_[j]);
            return target;
        }

        /// a row per action: its targets at a = -1, 0 and 1
        [[nodiscard]] Eigen::MatrixXd getActionTargetRange() const {
            Eigen::MatrixXd range(actionDim_, 3);
            range << targetLow_, targetZero_, targetHigh_;
            return range;
        }

        /// per action, its key in ppo.init_target_noise
        [[nodiscard]] static std::vector<std::string> getActionGroups() {
            std::vector<std::string> groups(actionDim_);
            for (int j : legJoints_) groups[j] = "leg";
            for (int j : wheelJoints_) groups[j] = "wheel";
            return groups;
        }

        void reset(std::mt19937 &gen, std::uniform_real_distribution<double> &uniDist, bool observationNoise) {
            segway_->getState(gc_, gv_);
            action_.setZero();
            prepreviousTarget_ = previousTarget_ = target_ = targetZero_;
            previousTorque_.setZero();
            prepreviousTorque_.setZero();
            jointVelCost_ = jointPowerCost_ = torqueCost_ = torqueLimitCost_ = morCost_ = torqueRateCost_ = jointLimitCost_ = stumbleCost_ = 0.0;
            failCause_ = FAIL_NONE;
            /// the map the scan is read from sits a little off the robot's true pose for the whole episode
            for (int k = 0; k < 3; k++)
                scanOffset_[k] = observationNoise ? scanDrift_ * (2.0 * uniDist(gen) - 1.0) : 0.0;
        }

        bool advance(const Eigen::Ref<EigenVec> &action) {
            RSFATAL_IF(!(action.array().abs() <= 1.f).all(), "the policy's actions are tanh-squashed into [-1, 1], not " << action.transpose())
            action_ = action.cast<double>();
            prepreviousTarget_ = previousTarget_;
            previousTarget_ = target_;
            target_ = targetOf(action_);
            jointPosTarget_ << target_[0], target_[1], 0., target_[3], target_[4], 0.;
            jointVelTarget_ << 0., 0., target_[2], 0., 0., target_[5];
            return true;
        }

        /// once per simulation step: the state, what lies under the base, and whether the episode has failed
        void updateStateVariables(const Terrain &terrain) {
            segway_->getState(gc_, gv_);
            baseRot_ = segway_->getBaseOrientation();
            bodyLinVel_ = baseRot_.e().transpose() * gv_.segment(0, 3);
            bodyAngVel_ = baseRot_.e().transpose() * gv_.segment(3, 3);

            /// the paper's single gravity-aligned ray from the base
            const Terrain::Label label = terrain.labelAt(gc_[0], gc_[1]);
            inFinalZone_ = label == Terrain::FINAL;
            onTrail_ = label == Terrain::TRAIL || label == Terrain::START || label == Terrain::FINAL;
            heightAboveTerrain_ = gc_[2] - terrain.heightAt(gc_[0], gc_[1]);

            if (failCause_ != FAIL_NONE) return;
            if (label == Terrain::ILLEGAL || wheelOnPitFloor(terrain)) failCause_ = FAIL_ILLEGAL;
            else if (upperBodyContact()) failCause_ = FAIL_CONTACT;
            else if (jointLimitsTerminate_ && jointLimitViolated()) failCause_ = FAIL_JOINT;
        }

        [[nodiscard]] bool upperBodyContact() const {
            for (auto &contact : segway_->getContacts())
                if (contact.isSelfCollision() ||
                    std::find(contactBodies_.begin(), contactBodies_.end(), contact.getlocalBodyIndex()) == contactBodies_.end())
                    return true;
            return false;
        }

        /// a wheel stands on a pit's floor at least pitFallDepth_ below the pit's rim: it fell in, and that floor is as illegal for a wheel as a fenced zone for the base
        [[nodiscard]] bool wheelOnPitFloor(const Terrain &terrain) const {
            for (auto &contact : segway_->getContacts()) {
                if (contact.getlocalBodyIndex() != contactBodies_[0] && contact.getlocalBodyIndex() != contactBodies_[1]) continue;
                const auto &at = contact.getPosition();
                if (terrain.pitDropUnder(at[0], at[1], at[2]) >= pitFallDepth_) return true;
            }
            return false;
        }

        /// neither wheel touches anything: a flight, which the log counts while driving
        [[nodiscard]] bool wheelsOffGround() const {
            for (auto &contact : segway_->getContacts())
                if (contact.getlocalBodyIndex() == contactBodies_[0] || contact.getlocalBodyIndex() == contactBodies_[1]) return false;
            return true;
        }

        /// before a simulation step, which finds its contacts at this pose: the wheels' centres and axles, and the upward and forward directions in their planes
        void rememberWheels() {
            for (int k = 0; k < 2; k++) {
                raisim::Mat<3, 3> rot;
                raisim::Vec<3> centre;
                segway_->getBodyPose(contactBodies_[k], rot, centre);
                wheelCentre_[k] = centre.e();
                wheelAxle_[k] = rot.e().col(1);
                wheelUp_[k] = (Eigen::Vector3d::UnitZ() - wheelAxle_[k][2] * wheelAxle_[k]).normalized();
                /// both wheels' axles point to the robot's left
                wheelForward_[k] = wheelAxle_[k].cross(wheelUp_[k]);
            }
        }

        /// the share of the robot's weight the terrain bears on the wheels through contacts higher than stumbleHeight_ up the front of the rim, over the last simulation step: a wheel run into an edge or a face, not one riding a slope, landing on it or rolling off an edge
        [[nodiscard]] double stumbleLoad() const {
            double impulse = 0.0;
            for (auto &contact : segway_->getContacts())
                for (int k = 0; k < 2; k++) {
                    if (contact.skip() || contact.isSelfCollision() || contact.getlocalBodyIndex() != contactBodies_[k]) continue;
                    const Eigen::Vector3d arm = contact.getPosition().e() - wheelCentre_[k], inPlane = arm - wheelAxle_[k].dot(arm) * wheelAxle_[k];
                    /// this near the axle a contact is on the wheel's side, not on its rim
                    if (inPlane.norm() < 0.5 * Terrain::wheelRadius) continue;
                    /// the direction only: the contact lies on the terrain, so a wheel sunk into it at an impact would reach higher up its own rim
                    const Eigen::Vector3d spoke = inPlane.normalized();
                    if (Terrain::wheelRadius * (1.0 + wheelUp_[k].dot(spoke)) > stumbleHeight_ && spoke.dot(wheelForward_[k]) > 0.0)
                        impulse += std::abs(contact.getImpulse()[2]);
                }
            return impulse / (simDt_ * segway_->getTotalMass() * world_->getGravity().e().norm());
        }

        /// legs only: an unloaded wheel spins up to the motor's no-load speed in flight, which is not a fault
        [[nodiscard]] bool jointLimitViolated() const {
            for (int j : legJoints_) {
                const double q = gc_[7 + j], qd = gv_[6 + j];
                const auto &limit = jointLimit_[6 + j];
                if (q < limit[0] + jointPositionMargin_ || q > limit[1] - jointPositionMargin_ || std::abs(qd) > jointVelocityLimit_)
                    return true;
            }
            return false;
        }

        /// once per simulation step, after updateStateVariables
        void accumulateStyleCosts() {
            for (int j : legJoints_) jointVelCost_ += penalty(gv_[6 + j]);
            for (int j = 0; j < nJoints_; j++) jointPowerCost_ += penalty(gv_[6 + j] * jointTorque_[j]);
            for (int j : legJoints_)
                jointLimitCost_ += penalty(std::max({0.0, jointLimit_[6 + j][0] + jointLimitMargin_ - gc_[7 + j], gc_[7 + j] - jointLimit_[6 + j][1] + jointLimitMargin_}));
            stumbleCost_ += stumbleLoad();
            /// the requested torque, so a PD command past the drive's reach stays visible after the clip
            torqueCost_ += requestedTorque_.squaredNorm();
            torqueLimitCost_ += (requestedTorque_.cwiseAbs() - torqueLimit_).cwiseMax(0.0).sum();
            morCost_ += morExcess_;
            torqueRateCost_ += 0.5 * (prepreviousTorque_ + jointTorque_ - 2.0 * previousTorque_).squaredNorm() + (jointTorque_ - previousTorque_).squaredNorm();
            prepreviousTorque_ = previousTorque_;
            previousTorque_ = jointTorque_;
        }

        /// the paper's shaping function for every style term
        [[nodiscard]] static double penalty(double e) { return std::abs(e) + e * e; }

        /// once per control step; rewards carry the control period as Isaac Lab's do, so their sum over an episode is in seconds
        [[nodiscard]] float getReward(bool terminal, int simSteps) {
            const double forward = bodyLinVel_[0];
            /// eq. 3: paid for progress only until the final zone is reached, saturating at v_min
            const double exploration = inFinalZone_ ? 0.0 : std::min(forward / vMin_, 1.0);
            /// eq. 4: the trail is a soft boundary
            const double survival = (!terminal && onTrail_) ? 1.0 : 0.0;
            /// eq. 5, at rest in the final zone, here in the nominal pose too: a twist-free scissor stance holds its legs on saturated torques
            double legPostureError = 0.0;
            for (int j : legJoints_) legPostureError += std::abs(gc_[7 + j] - targetZero_[j]);
            const double trackstand = inFinalZone_ ? std::exp(-(bodyLinVel_.cwiseAbs().sum() + bodyAngVel_.cwiseAbs().sum()) - trackstandPosture_ * legPostureError) : 0.0;

            double legActionRate = 0.0, wheelActionRate = 0.0;
            for (int j : legJoints_) legActionRate += penalty(target_[j] - previousTarget_[j]);
            for (int j : wheelJoints_) wheelActionRate += penalty(target_[j] - previousTarget_[j]);

            stepData_ << explorationWeight_ * exploration, survivalWeight_ * survival, trackstandWeight_ * trackstand,
                         legActionRateWeight_ * legActionRate, wheelActionRateWeight_ * wheelActionRate,
                         jointVelWeight_ * jointVelCost_ / simSteps, jointPowerWeight_ * jointPowerCost_ / simSteps,
                         torqueWeight_ * torqueCost_ / simSteps, torqueLimitWeight_ * torqueLimitCost_ / simSteps, morWeight_ * morCost_ / simSteps,
                         targetRateWeight_ * (target_ - previousTarget_).cwiseProduct(targetWeight_).norm(),
                         targetAccelWeight_ * (target_ + prepreviousTarget_ - 2.0 * previousTarget_).cwiseProduct(targetWeight_).norm(),
                         torqueRateWeight_ * torqueRateCost_ / simSteps, jointLimitWeight_ * jointLimitCost_ / simSteps, stumbleWeight_ * stumbleCost_ / simSteps,
                         forward, onTrail_ ? 1.0 : 0.0, inFinalZone_ ? 1.0 : 0.0, inFinalZone_ ? 0.0 : 1.0, !inFinalZone_ && wheelsOffGround() ? 1.0 : 0.0,
                         stumbleCost_ / simSteps;
            jointVelCost_ = jointPowerCost_ = torqueCost_ = torqueLimitCost_ = morCost_ = torqueRateCost_ = jointLimitCost_ = stumbleCost_ = 0.0;
            const double positive = stepData_.head(3).sum(), penalties = stepData_.segment(3, 12).sum();
            /// multiplied, no penalty can turn a step's reward negative and so pay for an early fall; a negative reward they leave as it is, or they would shrink it
            return float(conDt_ * (penaltiesMultiply_ ? std::max(positive, 0.0) * std::exp(penaltyGain_ * penalties) + std::min(positive, 0.0) : positive + penalties));
        }

        /// the critic reads the terrain at the scan points, the actor at the points shifted by the episode's drift
        void updateScan(const Terrain &terrain) {
            const double yaw = std::atan2(baseRot_[1], baseRot_[0]);
            const double c = std::cos(yaw), s = std::sin(yaw);
            for (int i = 0; i < scanRows_; i++) {
                for (int j = 0; j < scanCols_; j++) {
                    const double left = (j - 0.5 * (scanCols_ - 1)) * scanResolution_;
                    const double x = gc_[0] + c * scanRowAhead_[i] - s * left, y = gc_[1] + s * scanRowAhead_[i] + c * left;
                    const double xDrifted = x + scanOffset_[0], yDrifted = y + scanOffset_[1];
                    const int k = i * scanCols_ + j;
                    scanPoint_[k] << x, y, terrain.heightAt(x, y);
                    scanOnTrail_[k] = isOnTrail(terrain.labelAt(x, y));
                    driftedScanHeight_[k] = terrain.heightAt(xDrifted, yDrifted);
                    driftedScanOnTrail_[k] = isOnTrail(terrain.labelAt(xDrifted, yDrifted));
                }
            }
        }

        [[nodiscard]] static bool isOnTrail(Terrain::Label label) { return label == Terrain::TRAIL || label == Terrain::START || label == Terrain::FINAL; }

        /// the three error patterns the paper trains against: isolated flips, a block of rows lost, and trail lost with distance
        void corruptLabels(std::vector<bool> &onTrail, std::mt19937 &gen, std::uniform_real_distribution<double> &uniDist) const {
            for (int i = 0; i < scanRows_; i++) {
                const double farFlip = labelFarFlipProb_ * (scanRowAhead_[i] - scanRowAhead_.front()) / (scanRowAhead_.back() - scanRowAhead_.front());
                for (int j = 0; j < scanCols_; j++)
                    if (onTrail[i * scanCols_ + j] && uniDist(gen) < farFlip) onTrail[i * scanCols_ + j] = false;
            }
            if (uniDist(gen) < labelBlockProb_) {
                const int a = std::min(int(uniDist(gen) * scanRows_), scanRows_ - 1), b = std::min(int(uniDist(gen) * scanRows_), scanRows_ - 1);
                for (int i = std::min(a, b); i <= std::max(a, b); i++)
                    for (int j = 0; j < scanCols_; j++) onTrail[i * scanCols_ + j] = false;
            }
            for (int k = 0; k < scanN_; k++)
                if (uniDist(gen) < labelFlipProb_) onTrail[k] = !onTrail[k];
        }

        /// writes the noise-free observation into the critic's and the noisy one into the actor's
        void updateObservation(bool noise, double timeLeft, const Terrain &terrain, std::mt19937 &gen,
                               std::normal_distribution<double> &normDist, std::uniform_real_distribution<double> &uniDist) {
            updateScan(terrain);
            const auto uniform = [&](double bound) { return noise ? bound * (2.0 * uniDist(gen) - 1.0) : 0.0; };
            const auto normal = [&](double sigma) { return noise ? sigma * normDist(gen) : 0.0; };
            const bool stand = standOverride_ >= 0 ? standOverride_ == 1 : inFinalZone_;

            Eigen::VectorXd &truth = valueObDouble_;
            for (int k = 0; k < 4; k++) {
                truth[k] = gc_[7 + legJoints_[k]];
                truth[4 + k] = gv_[6 + legJoints_[k]];
            }
            for (int k = 0; k < 2; k++) truth[8 + k] = gv_[6 + wheelJoints_[k]];
            truth.segment(10, 3) = bodyAngVel_;
            truth.segment(13, 3) = baseRot_.e().row(2);
            truth[standAt_] = stand ? 1.0 : 0.0;
            for (int k = 0; k < scanN_; k++) {
                truth[scanHeightAt_ + k] = gc_[2] - scanPoint_[k][2];
                truth[scanSemanticAt_ + k] = scanOnTrail_[k] ? 1.0 : 0.0;
            }
            truth.segment(lastActionAt_, actionDim_) = action_;

            obDouble_ = truth.head(obDim_);
            std::vector<bool> seen = driftedScanOnTrail_;
            if (noise) {
                /// table S2 of the paper, with RAIWAY's one IMU and two wheels
                for (int k = 0; k < 4; k++) {
                    obDouble_[k] += uniform(0.01);
                    obDouble_[4 + k] += uniform(0.15);
                }
                for (int k = 0; k < 2; k++) obDouble_[8 + k] += normal(0.05);
                for (int k = 0; k < 3; k++) {
                    obDouble_[10 + k] += uniform(0.1);
                    obDouble_[13 + k] += uniform(0.015);
                }
                corruptLabels(seen, gen, uniDist);
            }
            for (int k = 0; k < scanN_; k++) {
                obDouble_[scanHeightAt_ + k] = gc_[2] - driftedScanHeight_[k] + uniform(scanHeightNoise_) + scanOffset_[2];
                obDouble_[scanSemanticAt_ + k] = seen[k] ? 1.0 : 0.0;
            }

            /// where the final zone is, in the heading frame, which the actor is never told
            const double yaw = std::atan2(baseRot_[1], baseRot_[0]);
            const Eigen::Vector2d toFinal = terrain.finalCentre - gc_.head(2);
            const double c = std::cos(yaw), s = std::sin(yaw);
            const Eigen::Vector2d toFinalHeading(c * toFinal[0] + s * toFinal[1], -s * toFinal[0] + c * toFinal[1]);
            truth.segment(obDim_, 3) = bodyLinVel_;
            truth.segment(obDim_ + 3, 6) << toFinalHeading, heightAboveTerrain_,
                                            std::atan2(baseRot_[5], baseRot_[8]), -std::asin(std::clamp(baseRot_[2], -1.0, 1.0)),
                                            std::atan2(toFinalHeading[1], toFinalHeading[0]);
            truth[obDim_ + 9] = timeLeft;
        }

        [[nodiscard]] const Eigen::VectorXd &getObservation() const { return obDouble_; }
        [[nodiscard]] const Eigen::VectorXd &getValueObservation() const { return valueObDouble_; }

        [[nodiscard]] FailCause failCause() const { return failCause_; }
        [[nodiscard]] bool inFinalZone() const { return inFinalZone_; }
        [[nodiscard]] bool onTrail() const { return onTrail_; }
        [[nodiscard]] double forwardSpeed() const { return bodyLinVel_[0]; }

        /// the tester's joystick button: -1 follows the terrain, 0 and 1 force the standing command
        void setStandOverride(int stand) { standOverride_ = stand; }

        [[nodiscard]] static constexpr int getObDim() { return obDim_; }
        [[nodiscard]] static constexpr int getValueObDim() { return valueObDim_; }
        [[nodiscard]] static constexpr int getActionDim() { return actionDim_; }
        [[nodiscard]] double getSimDt() const { return simDt_; }
        [[nodiscard]] double getConDt() const { return conDt_; }
        void setSimDt(double dt) { simDt_ = dt; }
        void setConDt(double dt) { conDt_ = dt; }
        [[nodiscard]] const std::vector<std::string> &getStepDataTag() const { return stepDataTag_; }
        [[nodiscard]] const Eigen::VectorXd &getStepData() const { return stepData_; }

        raisim::World *world_ = nullptr;
        raisim::ArticulatedSystem *segway_ = nullptr;
        std::vector<size_t> contactBodies_;
        std::vector<raisim::Vec<2>> jointLimit_;
        std::array<double, 2> wheelSpeedLimit_{};
        bool testMode_ = false;

        Eigen::VectorXd gc_, gv_;
        /// the drives' joint torques over the last simulation step, after clipping; the env sets them
        Eigen::VectorXd jointTorque_, requestedTorque_;
        /// how far the requested torques reach past the EM-MOR, summed over the joints [Nm]
        double morExcess_ = 0.0;
        raisim::Mat<3, 3> baseRot_;
        Eigen::Vector3d bodyLinVel_ = Eigen::Vector3d::Zero(), bodyAngVel_ = Eigen::Vector3d::Zero();
        std::array<Eigen::Vector3d, 2> wheelCentre_{}, wheelAxle_{}, wheelUp_{}, wheelForward_{};
        double heightAboveTerrain_ = 0.0;
        bool inFinalZone_ = false, onTrail_ = false;
        FailCause failCause_ = FAIL_NONE;
        int standOverride_ = -1;

        Eigen::VectorXd nominalJointConfig_, action_;
        /// per joint in action order: a leg's position target or a wheel's velocity target
        Eigen::VectorXd targetLow_, targetZero_, targetHigh_, target_, previousTarget_, prepreviousTarget_, targetWeight_;
        Eigen::VectorXd previousTorque_, prepreviousTorque_, torqueLimit_;
        Eigen::VectorXd jointPosTarget_, jointVelTarget_, jointPgain_, jointDgain_;

        std::vector<Eigen::Vector3d> scanPoint_;
        std::vector<bool> scanOnTrail_, driftedScanOnTrail_;
        std::vector<double> driftedScanHeight_;
        Eigen::Vector3d scanOffset_ = Eigen::Vector3d::Zero();
        std::array<double, scanRows_> scanRowAhead_{};
        double scanResolution_ = 0.0, scanHeightNoise_ = 0.0, scanDrift_ = 0.0;
        double labelFlipProb_ = 0.0, labelBlockProb_ = 0.0, labelFarFlipProb_ = 0.0;

        double explorationWeight_ = 0.0, survivalWeight_ = 0.0, trackstandWeight_ = 0.0, trackstandPosture_ = 0.0, vMin_ = 1.0;
        double legActionRateWeight_ = 0.0, wheelActionRateWeight_ = 0.0, jointVelWeight_ = 0.0, jointPowerWeight_ = 0.0;
        double jointVelCost_ = 0.0, jointPowerCost_ = 0.0;
        bool penaltiesMultiply_ = false;
        double penaltyGain_ = 1.0, torqueWeight_ = 0.0, torqueLimitWeight_ = 0.0, morWeight_ = 0.0;
        double targetRateWeight_ = 0.0, targetAccelWeight_ = 0.0, torqueRateWeight_ = 0.0;
        double torqueCost_ = 0.0, torqueLimitCost_ = 0.0, morCost_ = 0.0, torqueRateCost_ = 0.0;
        double jointLimitWeight_ = 0.0, jointLimitMargin_ = 0.0, jointLimitCost_ = 0.0, stumbleWeight_ = 0.0, stumbleHeight_ = 0.05, stumbleCost_ = 0.0;
        double jointPositionMargin_ = 0.0, jointVelocityLimit_ = 0.0, legTargetReach_ = 0.0, pitFallDepth_ = 1e9;
        bool jointLimitsTerminate_ = true;

        Eigen::VectorXd obDouble_, valueObDouble_, stepData_;
        std::vector<std::string> stepDataTag_;
        double simDt_ = 0.0025, conDt_ = 0.01;
    };

}
