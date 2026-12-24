// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#pragma once

#include "raisim/World.hpp"
#include "raisim/RaisimServer.hpp"

#include "../../Yaml.hpp"
#include "../../BasicEigenTypes.hpp"
#include "SegwayController.hpp"
#include "RandomHeightMapGenerator.hpp"


namespace raisim {

    /// one robot on one unidirectional terrain patch: it starts on the start zone and the episode is a fixed length of time
    class ENVIRONMENT {

    public:
        using Terrain = RandomHeightMapGenerator;
        static constexpr int terrainTypeNum_ = Terrain::typeNum;
        static constexpr int nJoints_ = RaiboController::nJoints_;
        /// episodes, those that reached the final zone, failures by RaiboController::FailCause (also after reaching it), time-outs short of it, summed mean speed, summed time to it
        enum Outcome { EPISODES, SUCCESSES, FAILURES, TIMEOUTS = FAILURES + RaiboController::FAIL_CAUSES, SPEED_SUM, TIME_SUM, OUTCOME_COLUMNS };
        static constexpr int outcomeColumns_ = OUTCOME_COLUMNS;

        explicit ENVIRONMENT(const std::string &resourceDir, const Yaml::Node &cfg, bool visualizable, int id) :
                resourceDir_(resourceDir), visualizable_(visualizable) {
            setSeed(id);
            readActuatorCfg(cfg);
            loadRobot();
            controller_.create(&world_);
            if (emMor_) {
                /// the EM-MOR is where the motors' speed tops out, so the URDF's 25 rad/s limit impulse would only clip it early; the controller has read it for the wheels' range
                raisim::VecDyn unlimited = segway_->getJointVelocityLimits();
                unlimited.e().setConstant(std::numeric_limits<double>::infinity());
                segway_->setJointVelocityLimits(unlimited);
            }
            controller_.readYaml(cfg);
            double simDt, conDt;
            READ_YAML(double, simDt, cfg["simulation_dt"])
            READ_YAML(double, conDt, cfg["control_dt"])
            setSimulationTimeStep(simDt);
            setControlTimeStep(conDt);

            READ_YAML(double, maxTime_, cfg["episode"]["max_time"])
            READ_YAML(double, parkourPace_, cfg["episode"]["parkour_pace"])
            READ_YAML(double, standTime_, cfg["episode"]["stand_time"])
            RSFATAL_IF(maxTime_ <= 0.0 || parkourPace_ <= 0.0 || standTime_ <= 0.0, "episode: max_time, parkour_pace and stand_time must be positive")
            terrainGenerator_.readYaml(cfg["terrain"]);
            READ_YAML(bool, randomizeTerrain_, cfg["terrain"]["randomize"])
            READ_YAML(int, levels_, cfg["curriculum"]["levels"])
            READ_YAML(int, initialLevelMax_, cfg["curriculum"]["initial_level_max"])
            READ_YAML(int, episodesPerPatch_, cfg["curriculum"]["episodes_per_patch"])
            RSFATAL_IF(levels_ < 2 || initialLevelMax_ < 0 || initialLevelMax_ >= levels_ || episodesPerPatch_ < 1,
                       "curriculum needs levels >= 2, initial_level_max in [0, levels) and episodes_per_patch >= 1")
            readRandomizationCfg(cfg["randomization"]);
            READ_YAML(bool, scanVisualize_, cfg["visualize"]["scan"])
            READ_YAML(int, serverPort_, cfg["visualize"]["port"])

            if (controller_.testMode_) {
                std::string type;
                READ_YAML(std::string, type, cfg["testmap"]["type"])
                READ_YAML(double, testDifficulty_, cfg["testmap"]["difficulty"])
                groundType_ = Terrain::fromName(type);
            } else {
                /// each terrain type holds the contiguous env-id range its weight cuts out, as a column of terrain patches does in the paper
                const auto counts = terrainEnvCounts(readTerrainWeights(cfg["terrain"]["types"]), cfg["num_envs"].template As<int>());
                int slot = id, type = 0;
                while (type < terrainTypeNum_ - 1 && slot >= counts[type]) slot -= counts[type++];
                groundType_ = Terrain::GroundType(type);
                level_ = std::min(int(uniDist_(gen_) * (initialLevelMax_ + 1)), initialLevelMax_);
            }

            gcDim_ = int(segway_->getGeneralizedCoordinateDim());
            gvDim_ = int(segway_->getDOF());
            gc_init_.setZero(gcDim_);
            gv_init_.setZero(gvDim_);
            genForce_.setZero(gvDim_);
            frictionTorque_.setZero(gvDim_);
            jointFrictions_.setZero(nJoints_);
            jointDampings_.setZero(nJoints_);
            segway_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));

            if (visualizable_) {
                server_ = std::make_unique<raisim::RaisimServer>(&world_);
                server_->launchServer(serverPort_);
                server_->focusOn(segway_);
                if (scanVisualize_) {
                    /// the paper's colours: blue where the scan reads trail, red where it does not
                    scans_ = server_->addInstancedVisuals("scan points", raisim::Shape::Box, {0.04, 0.04, 0.04}, {0, 0.3, 1, 1}, {1, 0, 0, 1});
                    scans_->resize(RaiboController::scanN_);
                }
            }
        }

        ~ENVIRONMENT() { if (server_) server_->killServer(); }
        void init() { }
        void close() { }
        void setSimulationTimeStep(double dt) {
            world_.setTimeStep(dt);
            controller_.setSimDt(dt);
            simulation_dt_ = dt;
        }
        void setControlTimeStep(double dt) {
            controller_.setConDt(dt);
            control_dt_ = dt;
        }
        void turnOffVisualization() { server_->hibernate(); }
        void turnOnVisualization() { server_->wakeup(); }
        void startRecordingVideo(const std::string &videoName) { server_->startRecordingVideo(videoName); }
        void stopRecordingVideo() { server_->stopRecordingVideo(); }
        const std::vector<std::string> &getStepDataTag() { return controller_.getStepDataTag(); }
        const Eigen::VectorXd &getStepData() { return controller_.getStepData(); }
        void setSeed(int seed) { gen_.seed(seed); }

        /// one rounding for every env, so the ranges tile the env ids exactly
        static std::array<int, terrainTypeNum_> terrainEnvCounts(const std::array<double, terrainTypeNum_> &weights, int numEnvs) {
            double weightSum = 0.0;
            for (double w : weights) weightSum += w;
            RSFATAL_IF(weightSum <= 0.0, "terrain.types must give at least one terrain a positive weight")
            std::array<int, terrainTypeNum_> counts{};
            double acc = 0.0;
            int bound = 0;
            for (int t = 0; t < terrainTypeNum_; ++t) {
                acc += weights[t];
                const int next = t == terrainTypeNum_ - 1 ? numEnvs : int(acc / weightSum * numEnvs + 0.5);
                counts[t] = next - bound;
                bound = next;
            }
            return counts;
        }

        static std::array<double, terrainTypeNum_> readTerrainWeights(const Yaml::Node &types) {
            RSFATAL_IF(!types.IsMap(), "terrain.types must map each terrain to its share of the envs")
            std::array<double, terrainTypeNum_> weights{};
            std::array<bool, terrainTypeNum_> listed{};
            for (auto it = types.Begin(); it != types.End(); it++) {
                const int type = int(Terrain::fromName((*it).first));
                weights[type] = (*it).second.template As<double>();
                listed[type] = true;
                RSFATAL_IF(!std::isfinite(weights[type]) || weights[type] < 0.0, "terrain.types." << (*it).first << " must be a finite nonnegative number")
            }
            for (int type = 0; type < terrainTypeNum_; type++)
                RSFATAL_IF(!listed[type], "terrain.types has no weight for " << Terrain::name(Terrain::GroundType(type)))
            return weights;
        }

        void readRandomizationCfg(const Yaml::Node &cfg) {
            READ_YAML(bool, dynamicsRandomization_, cfg["dynamics"])
            READ_YAML(bool, observationNoise_, cfg["observation_noise"])
            READ_YAML(double, frictionMin_, cfg["friction_min"])
            READ_YAML(double, frictionMax_, cfg["friction_max"])
            READ_YAML(double, restitutionMin_, cfg["restitution_min"])
            READ_YAML(double, restitutionMax_, cfg["restitution_max"])
            READ_YAML(double, restitutionThreshold_, cfg["restitution_threshold"])
            READ_YAML(double, massRatioMin_, cfg["mass_ratio_min"])
            READ_YAML(double, massRatioMax_, cfg["mass_ratio_max"])
            READ_YAML(double, comRange_, cfg["com_range"])
            READ_YAML(double, pushVelocity_, cfg["push_velocity"])
            READ_YAML(double, pushIntervalMin_, cfg["push_interval_min"])
            READ_YAML(double, pushIntervalMax_, cfg["push_interval_max"])
            READ_YAML(double, externalForce_, cfg["external_force"])
            READ_YAML(double, externalTorque_, cfg["external_torque"])
            READ_YAML(double, resetHeightMax_, cfg["reset_height_max"])
            READ_YAML(double, resetRoll_, cfg["reset_roll"])
            READ_YAML(double, resetSpeedMax_, cfg["reset_speed_max"])
            for (int j = 0; j < 3; j++) {
                const char *name[3] = {"hfe", "kfe", "wheel"};
                const std::string friction = std::string("joint_friction_") + name[j], damping = std::string("joint_damping_") + name[j];
                READ_YAML(double, jointFrictionMin_[j], cfg[friction + "_min"])
                READ_YAML(double, jointFrictionMax_[j], cfg[friction + "_max"])
                READ_YAML(double, jointDampingMin_[j], cfg[damping + "_min"])
                READ_YAML(double, jointDampingMax_[j], cfg[damping + "_max"])
            }
            RSFATAL_IF(frictionMax_ < frictionMin_ || restitutionMax_ < restitutionMin_ || massRatioMax_ < massRatioMin_ || pushIntervalMax_ < pushIntervalMin_,
                       "randomization ranges must be ordered")
        }

        void reset() {
            /// a reset before the first step, as at startup, ends no episode
            if (episodeActive_ && episodeTime_ > 0.0) closeEpisode();
            if (!heightMap_ || patchStale_ || episodesOnPatch_ >= episodesPerPatch_) buildTerrain();
            episodesOnPatch_++;
            randomizeDynamics();
            spawn();

            episodeActive_ = true;
            reachedFinal_ = false;
            episodeTime_ = timeToFinal_ = distanceToFinal_ = 0.0;
        }

        /// the paper's curriculum: reaching the final zone promotes, anything else demotes, and the top level sends the env back to a random one
        void closeEpisode() {
            const auto cause = controller_.failCause();
            outcomes_[EPISODES] += 1.0;
            if (reachedFinal_) {
                outcomes_[SUCCESSES] += 1.0;
                outcomes_[TIME_SUM] += timeToFinal_;
            }
            if (cause != RaiboController::FAIL_NONE) outcomes_[FAILURES + cause] += 1.0;
            else if (!reachedFinal_) outcomes_[TIMEOUTS] += 1.0;
            const double timeDriven = reachedFinal_ ? timeToFinal_ : episodeTime_;
            if (timeDriven > 0.0) outcomes_[SPEED_SUM] += distanceToFinal_ / timeDriven;
            episodeActive_ = false;

            if (controller_.testMode_) return;
            const int before = level_;
            level_ = std::max(0, level_ + (reachedFinal_ ? 1 : -1));
            if (level_ >= levels_) level_ = std::min(int(uniDist_(gen_) * levels_), levels_ - 1);
            patchStale_ = patchStale_ || level_ != before;
        }

        [[nodiscard]] double difficulty() const { return controller_.testMode_ ? testDifficulty_ : double(level_) / (levels_ - 1); }

        void buildTerrain() {
            if (server_) server_->lockVisualizationServerMutex();
            if (heightMap_) world_.removeObject(heightMap_);
            heightMap_ = terrainGenerator_.generateTerrain(&world_, groundType_, difficulty(), gen_, randomizeTerrain_);
            episodeLength_ = Terrain::isParkour(groundType_) ? terrainGenerator_.pathLength / parkourPace_ : maxTime_;
            /// painting costs as much as building the patch, so training skips it
            if (visualizable_ || controller_.testMode_) heightMap_->setColor(terrainGenerator_.colors());
            if (server_) server_->unlockVisualizationServerMutex();
            patchStale_ = false;
            episodesOnPatch_ = 0;
        }

        /// table S5 of the paper, drawn per episode since a few hundred envs do not cover the ranges at startup; evaluation runs the middle of every range
        void randomizeDynamics() {
            const bool random = dynamicsRandomization_ && !controller_.testMode_;
            const auto draw = [&](double lo, double hi) { return random ? lo + (hi - lo) * uniDist_(gen_) : 0.5 * (lo + hi); };

            /// dynamic friction first and the static one above it, so the pairs do not pile up on static = dynamic
            const double dynamicFriction = draw(frictionMin_, frictionMax_);
            const double staticFriction = random ? dynamicFriction + (frictionMax_ - dynamicFriction) * uniDist_(gen_) : dynamicFriction;
            const double restitution = draw(restitutionMin_, restitutionMax_);
            world_.setDefaultMaterial(dynamicFriction, restitution, restitutionThreshold_, staticFriction, staticFrictionVelocity_);
            for (const char *wheel : {"L_FOOT_MATERIAL", "R_FOOT_MATERIAL"})
                world_.setMaterialPairProp(wheel, "default", dynamicFriction, restitution, restitutionThreshold_, staticFriction, staticFrictionVelocity_);

            auto torso = segway_->getLink("Segway_TORSO");
            raisim::Vec<3> com = nominalCoM_;
            for (int k = 0; k < 3; k++) com[k] += random ? comRange_ * (2.0 * uniDist_(gen_) - 1.0) : 0.0;
            torso.setWeight(nominalMass_ * draw(massRatioMin_, massRatioMax_));
            torso.setComPositionInParentFrame(com);
            segway_->updateMassInfo();

            Eigen::Vector3d friction, damping;
            for (int j = 0; j < 3; j++) {
                friction[j] = draw(jointFrictionMin_[j], jointFrictionMax_[j]);
                damping[j] = draw(jointDampingMin_[j], jointDampingMax_[j]);
            }
            jointFrictions_ << friction, friction;
            jointDampings_ << damping, damping;

            if (emMor_) segway_->setBusVoltage(random ? draw(busVoltageMin_, busVoltageMax_) : busVoltageMin_);

            for (int k = 0; k < 3; k++) {
                externalForceW_[k] = random ? externalForce_ * (2.0 * uniDist_(gen_) - 1.0) : 0.0;
                externalTorqueW_[k] = random ? externalTorque_ * (2.0 * uniDist_(gen_) - 1.0) : 0.0;
            }
            nextPush_ = random ? draw(pushIntervalMin_, pushIntervalMax_) : std::numeric_limits<double>::infinity();
        }

        /// on the start zone, heading down the trail, dropped from a little above the ground with some forward speed
        void spawn() {
            const bool random = dynamicsRandomization_ && !controller_.testMode_;
            const auto symmetric = [&](double range) { return random ? range * (2.0 * uniDist_(gen_) - 1.0) : 0.0; };
            const double yaw = terrainGenerator_.spawn[2], c = std::cos(yaw), s = std::sin(yaw);
            const double along = symmetric(terrainGenerator_.spawnJitter[0]), across = symmetric(terrainGenerator_.spawnJitter[1]);
            const double roll = symmetric(resetRoll_);

            gc_init_.setZero();
            gc_init_[0] = terrainGenerator_.spawn[0] + c * along - s * across;
            gc_init_[1] = terrainGenerator_.spawn[1] + s * along + c * across;
            /// yaw about world z, then roll about the heading
            gc_init_.segment(3, 4) << std::cos(yaw / 2) * std::cos(roll / 2), std::cos(yaw / 2) * std::sin(roll / 2),
                                      std::sin(yaw / 2) * std::sin(roll / 2), std::sin(yaw / 2) * std::cos(roll / 2);
            gc_init_.tail(nJoints_) = controller_.nominalJointConfig_;
            segway_->setGeneralizedCoordinate(gc_init_);
            gc_init_[2] = wheelsOnGroundShift() + (random ? resetHeightMax_ * uniDist_(gen_) : 0.0);

            const double speed = random ? resetSpeedMax_ * uniDist_(gen_) : 0.0;
            gv_init_.setZero();
            gv_init_.head(2) << c * speed, s * speed;

            segway_->setState(gc_init_, gv_init_);
            /// the solver's warm start matches contacts by object pair and position, so it would carry over from the last episode
            world_.resetContactSolverWarmStart();
            /// RaiSim keeps applied torques until they are set again, and the first state update reads them back
            segway_->setGeneralizedForce(Eigen::VectorXd::Zero(gvDim_));
            if (emMor_) segway_->setActuatorTorques(Eigen::VectorXd::Zero(nJoints_));
            controller_.reset(gen_, uniDist_, observationNoise_ && !controller_.testMode_);
            controller_.updateStateVariables(terrainGenerator_);
        }

        /// how far to lift the base so that the lowest point of either tire just touches the terrain
        [[nodiscard]] double wheelsOnGroundShift() {
            double shift = -1e20;
            const char *wheelBodyName[2] = {"Segway_L_WHEEL", "Segway_R_WHEEL"};
            const double wheelAxisOffset[2] = {wheelDistance_, -wheelDistance_};
            constexpr int nRimSamples = 72;
            for (int i = 0; i < 2; i++) {
                const size_t wheelBodyIdx = segway_->getBodyIdx(wheelBodyName[i]);
                raisim::Mat<3, 3> rot;
                raisim::Vec<3> pos;
                segway_->getBodyPose(wheelBodyIdx, rot, pos);
                /// world -z expressed in the rim plane (the cylinder axis is body y), so only the lower half is walked
                const double phiDown = std::atan2(-rot[8], -rot[2]);
                for (int side = -1; side <= 1; side += 2) {
                    for (int k = 0; k < nRimSamples; k++) {
                        const double phi = phiDown + M_PI * (double(k) / (nRimSamples - 1) - 0.5);
                        raisim::Vec<3> rimInBody{wheelRadius_ * std::cos(phi), wheelAxisOffset[i] + side * 0.5 * wheelThickness_,
                                                 wheelRadius_ * std::sin(phi)}, rimInWorld;
                        segway_->getPosition(wheelBodyIdx, rimInBody, rimInWorld);
                        shift = std::max(shift, terrainGenerator_.heightAt(rimInWorld[0], rimInWorld[1]) - rimInWorld[2]);
                    }
                }
            }
            return shift;
        }

        /// parsed once; the wheel masses load as 1 kg so that the URDF's wheel COMs come back unrounded
        void loadRobot() {
            std::vector<raisim::World::ParameterContainer> params;
            for (const std::string side : {"L", "R"})
                for (const auto &[name, value] : {std::pair<std::string, std::string>{"_wheel_radius", "0.254"}, {"_wheel_distance", "0.09745"},
                                                  {"_wheel_length", "0.052"}, {"_wheel_mass", "1"}, {"_wheel_inertia", "0.102"},
                                                  {"_footpos_x", "0"}, {"_footpos_y", "0"}, {"_footpos_z", "-0.32"}})
                    params.push_back({side + name, value});
            segway_ = world_.addArticulatedSystem(resourceDir_ + "/Raiway/urdf/raiway_param_20inch_new.urdf", params);
            segway_->setName("robot");
            segway_->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);
            if (emMor_) {
                segway_->setActuators(makeActuators());
                morLower_.resize(segway_->getNumberOfActuators());
                morUpper_.resize(segway_->getNumberOfActuators());
            }

            for (const char *wheel : {"Segway_L_WHEEL", "Segway_R_WHEEL"}) {
                const size_t body = segway_->getBodyIdx(wheel);
                const raisim::Vec<3> com = segway_->getBodyCOM_B()[body];
                segway_->getMass()[body] = wheelMass_;
                segway_->getBodyCOM_B()[body] = com;
            }
            segway_->updateMassInfo();

            auto torso = segway_->getLink("Segway_TORSO");
            nominalMass_ = torso.getWeight();
            nominalCoM_ = torso.getComPositionInParentFrame();
        }

        /// `em_mor: False` keeps the URDF's 78 Nm effort clip
        void readActuatorCfg(const Yaml::Node &cfg) {
            READ_YAML(bool, emMor_, cfg["actuator"]["em_mor"])
            READ_YAML(double, gearRatio_, cfg["actuator"]["gear_ratio"])
            READ_YAML(double, motorTorqueConstant_, cfg["actuator"]["torque_constant"])
            READ_YAML(double, motorTerminalResistance_, cfg["actuator"]["terminal_resistance"])
            READ_YAML(double, busVoltageMin_, cfg["actuator"]["bus_voltage_min"])
            READ_YAML(double, busVoltageMax_, cfg["actuator"]["bus_voltage_max"])
        }

        /// FOC reaches a line-to-line peak of the bus voltage: the DC-equivalent motor has Kt = 2/sqrt(3) x the phase-amplitude Kt, Kv = 1/Kt and R = R_TT
        std::vector<raisim::ActuatorDefinition> makeActuators() const {
            raisim::DcMotorParameters motor;
            motor.torqueConstant = 2.0 / std::sqrt(3.0) * motorTorqueConstant_;
            motor.velocityConstant = 1.0 / motor.torqueConstant;
            motor.resistance = motorTerminalResistance_;
            motor.busVoltage = busVoltageMin_;
            std::vector<raisim::ActuatorDefinition> actuators;
            const auto &joints = segway_->getMovableJointNames();
            const raisim::VecDyn &effort = segway_->getActuationUpperLimits();
            /// every joint has one DOF, so actuator i drives joint i after ROOT
            for (size_t i = 1; i < joints.size(); i++) {
                raisim::ActuatorDefinition actuator;
                actuator.joint = joints[i];
                actuator.model = "ILM115x25";
                actuator.gearRatio = gearRatio_;
                actuator.motor = motor;
                /// the drive's 45 A current limit, past which the motor saturates, is the URDF effort at the joint
                actuator.motor.peakTorque = effort[5 + i] / gearRatio_;
                actuators.push_back(actuator);
            }
            return actuators;
        }

        /// the PD law of the robot's drives, clipped to the motor's operating region, against the joints' friction
        void applyTorque() {
            const Eigen::VectorXd jointPos = segway_->getGeneralizedCoordinate().e().tail(nJoints_);
            const Eigen::VectorXd jointVel = segway_->getGeneralizedVelocity().e().tail(nJoints_);
            const Eigen::VectorXd requested = controller_.jointPgain_.tail(nJoints_).cwiseProduct(controller_.jointPosTarget_ - jointPos)
                                            + controller_.jointDgain_.tail(nJoints_).cwiseProduct(controller_.jointVelTarget_ - jointVel);
            /// Coulomb friction smoothed over 0.1 rad/s, so it does not chatter at standstill under the explicit step, plus viscous damping
            for (int i = 0; i < nJoints_; i++)
                frictionTorque_[6 + i] = -jointFrictions_[i] * std::tanh(jointVel[i] / 0.1) - jointDampings_[i] * jointVel[i];
            controller_.requestedTorque_ = requested;
            if (emMor_) {
                segway_->getActuatorTorqueBounds(morLower_, morUpper_);
                controller_.morExcess_ = (requested - morUpper_.e()).cwiseMax(0.0).sum() + (morLower_.e() - requested).cwiseMax(0.0).sum();
                /// the EM-MOR clips only actuator torques, so the friction stays a generalized force
                segway_->setActuatorTorques(requested);
                segway_->setGeneralizedForce(frictionTorque_);
            } else {
                /// the effort limit clips the drive's torque before the friction acts on the joint
                controller_.jointTorque_ = requested.cwiseMax(segway_->getActuationLowerLimits().e().tail(nJoints_))
                                                    .cwiseMin(segway_->getActuationUpperLimits().e().tail(nJoints_));
                genForce_ = frictionTorque_;
                genForce_.tail(nJoints_) += controller_.jointTorque_;
                segway_->setGeneralizedForce(genForce_);
            }
        }

        /// an instantaneous change of the base twist, in the base frame
        void push() {
            Eigen::VectorXd gv = segway_->getGeneralizedVelocity().e();
            const Eigen::Vector3d kick(pushVelocity_ * (2.0 * uniDist_(gen_) - 1.0), pushVelocity_ * (2.0 * uniDist_(gen_) - 1.0), 0.0);
            gv.head(3) += controller_.baseRot_.e() * kick;
            segway_->setGeneralizedVelocity(gv);
            nextPush_ = episodeTime_ + pushIntervalMin_ + (pushIntervalMax_ - pushIntervalMin_) * uniDist_(gen_);
        }

        double step(const Eigen::Ref<EigenVec> &action, bool visualize) {
            controller_.advance(action);
            if (episodeTime_ >= nextPush_) push();

            const int simSteps = int(control_dt_ / simulation_dt_ + 1e-10);
            int stepped = 0;
            while (stepped < simSteps) {
                subStep();
                stepped++;
                if (controller_.failCause() != RaiboController::FAIL_NONE) break;
            }

            episodeTime_ += control_dt_;
            if (!reachedFinal_) {
                distanceToFinal_ += controller_.forwardSpeed() * control_dt_;
                if (controller_.inFinalZone()) {
                    reachedFinal_ = true;
                    timeToFinal_ = episodeTime_;
                }
            }
            return controller_.getReward(controller_.failCause() != RaiboController::FAIL_NONE, stepped);
        }

        void subStep() {
            if (server_) server_->lockVisualizationServerMutex();
            applyTorque();
            /// RaiSim clears external forces after every integration
            segway_->setExternalForce(0, externalForceW_);
            segway_->setExternalTorque(0, externalTorqueW_);
            controller_.rememberWheels();
            world_.integrate();
            if (server_) server_->unlockVisualizationServerMutex();
            controller_.updateStateVariables(terrainGenerator_);
            /// what each drive applied over the step, clipped to its EM-MOR
            if (emMor_)
                for (int i = 0; i < nJoints_; i++) controller_.jointTorque_[i] = gearRatio_ * segway_->getActuatorStates()[i].motorTorque;
            controller_.accumulateStyleCosts();
        }

        void observe(Eigen::Ref<EigenVec> ob, Eigen::Ref<EigenVec> valueOb) {
            controller_.updateObservation(observationNoise_ && !controller_.testMode_, (episodeLength_ - episodeTime_) / maxTime_,
                                          terrainGenerator_, gen_, normDist_, uniDist_);
            ob = controller_.getObservation().cast<float>();
            valueOb = controller_.getValueObservation().cast<float>();
            if (scans_) {
                for (int k = 0; k < RaiboController::scanN_; k++) {
                    scans_->setPosition(k, controller_.scanPoint_[k]);
                    scans_->setColorWeight(k, controller_.scanOnTrail_[k] ? 0.f : 1.f);
                }
            }
        }

        /// a failure ends the episode with no terminal reward: what it loses is the reward of the rest of the episode
        bool isTerminalState(float &terminalReward) {
            terminalReward = 0.f;
            return controller_.failCause() != RaiboController::FAIL_NONE;
        }

        /// the time limit, or stand_time in the final zone: either is a cut the value bootstraps over, so standing longer teaches nothing more
        [[nodiscard]] bool isTimeout() const { return episodeTime_ >= episodeLength_ - 1e-9 || (reachedFinal_ && episodeTime_ - timeToFinal_ >= standTime_ - 1e-9); }

        std::array<double, outcomeColumns_> takeEpisodeOutcomes() {
            const auto taken = outcomes_;
            outcomes_.fill(0.0);
            return taken;
        }

        /// for a renderer in the same process, such as raiway_render
        [[nodiscard]] std::uintptr_t getWorldAddress() { return reinterpret_cast<std::uintptr_t>(&world_); }
        [[nodiscard]] int getTerrainType() const { return int(groundType_); }
        [[nodiscard]] int getLevel() const { return level_; }
        [[nodiscard]] int getLevels() const { return levels_; }
        void setLevel(int level) {
            RSFATAL_IF(level < 0 || level >= levels_, "terrain level " << level << " is outside [0, " << levels_ << ")")
            patchStale_ = patchStale_ || level != level_;
            level_ = level;
        }

        /// the tester picks the patch: a terrain type, how hard it is and whether it is randomized; the next reset builds it
        void setTestTerrain(int type, double difficulty, bool randomize) {
            RSFATAL_IF(!controller_.testMode_, "setTestTerrain needs test_mode")
            RSFATAL_IF(type < 0 || type >= terrainTypeNum_ || difficulty < 0.0 || difficulty > 1.0, "test terrain needs a known type and a difficulty in [0, 1]")
            groundType_ = Terrain::GroundType(type);
            testDifficulty_ = difficulty;
            randomizeTerrain_ = randomize;
            patchStale_ = true;
        }
        void setStandOverride(int stand) { controller_.setStandOverride(stand); }

        void getState(Eigen::Ref<EigenVec> gc, Eigen::Ref<EigenVec> gv) {
            gc = controller_.gc_.cast<float>();
            gv = controller_.gv_.cast<float>();
        }
        /// episode time, whether the base is on the trail, in the final zone, has reached it, and why the episode failed (-1: it has not)
        void getEpisodeInfo(Eigen::Ref<EigenVec> info) {
            info << float(episodeTime_), controller_.onTrail() ? 1.f : 0.f, controller_.inFinalZone() ? 1.f : 0.f,
                    reachedFinal_ ? 1.f : 0.f, float(controller_.failCause());
        }
        static constexpr int episodeInfoDim_ = 5;

        /// a slider in the Controls panel of rayrai_tcp_viewer, which the tester sets its scene up from
        size_t addSlider(const std::string &name, double min, double max, double value) { return server_->addSlider(name, min, max, value); }
        [[nodiscard]] double getSlider(size_t index) const { return server_->getSlider(index); }

        static constexpr int getObDim() { return RaiboController::getObDim(); }
        static constexpr int getValueObDim() { return RaiboController::getValueObDim(); }
        static constexpr int getActionDim() { return RaiboController::getActionDim(); }
        static constexpr bool isBooleanOb(int k) { return RaiboController::isBooleanOb(k); }
        [[nodiscard]] Eigen::MatrixXd getActionTargetRange() const { return controller_.getActionTargetRange(); }
        static std::vector<std::string> getActionGroups() { return RaiboController::getActionGroups(); }
        int getGcDim() { return gcDim_; }
        int getGvDim() { return gvDim_; }

        [[nodiscard]] const Terrain &terrain() const { return terrainGenerator_; }
        [[nodiscard]] RaiboController &controller() { return controller_; }
        [[nodiscard]] raisim::World &world() { return world_; }
        [[nodiscard]] raisim::ArticulatedSystem *robot() { return segway_; }
        [[nodiscard]] double episodeTime() const { return episodeTime_; }

    protected:
        std::string resourceDir_;
        bool visualizable_ = false;
        raisim::World world_;
        raisim::ArticulatedSystem *segway_ = nullptr;
        raisim::HeightMap *heightMap_ = nullptr;
        std::unique_ptr<raisim::RaisimServer> server_;
        raisim::InstancedVisuals *scans_ = nullptr;
        int serverPort_ = 8080;
        bool scanVisualize_ = false;

        RaiboController controller_;
        Terrain terrainGenerator_;
        Terrain::GroundType groundType_ = Terrain::GroundType::STAIRS;
        bool randomizeTerrain_ = true, patchStale_ = false;
        int level_ = 0, levels_ = 10, initialLevelMax_ = 0, episodesPerPatch_ = 1, episodesOnPatch_ = 0;
        double testDifficulty_ = 0.0;
        std::array<double, outcomeColumns_> outcomes_{};

        double simulation_dt_ = 0.0025, control_dt_ = 0.01, maxTime_ = 16.0, parkourPace_ = 1.5, standTime_ = 1e9, episodeLength_ = 16.0;
        bool episodeActive_ = false, reachedFinal_ = false;
        double episodeTime_ = 0.0, timeToFinal_ = 0.0, distanceToFinal_ = 0.0;

        int gcDim_ = 0, gvDim_ = 0;
        Eigen::VectorXd gc_init_, gv_init_, genForce_, frictionTorque_, jointFrictions_, jointDampings_;

        bool emMor_ = false;
        raisim::VecDyn morLower_, morUpper_;
        double gearRatio_ = 7.15, motorTorqueConstant_ = 0.281, motorTerminalResistance_ = 0.140, busVoltageMin_ = 56.0, busVoltageMax_ = 63.0;
        static constexpr double wheelRadius_ = 0.254, wheelDistance_ = 0.09745, wheelThickness_ = 0.052, wheelMass_ = 1.46382;
        static constexpr double staticFrictionVelocity_ = 0.01;
        double nominalMass_ = 0.0;
        raisim::Vec<3> nominalCoM_;

        bool dynamicsRandomization_ = true, observationNoise_ = true;
        double frictionMin_ = 0.5, frictionMax_ = 1.2, restitutionMin_ = 0.0, restitutionMax_ = 0.0, restitutionThreshold_ = 0.1;
        double massRatioMin_ = 1.0, massRatioMax_ = 1.0, comRange_ = 0.0;
        double pushVelocity_ = 0.0, pushIntervalMin_ = 2.0, pushIntervalMax_ = 12.0, nextPush_ = std::numeric_limits<double>::infinity();
        double externalForce_ = 0.0, externalTorque_ = 0.0;
        raisim::Vec<3> externalForceW_, externalTorqueW_;
        double resetHeightMax_ = 0.0, resetRoll_ = 0.0, resetSpeedMax_ = 0.0;
        std::array<double, 3> jointFrictionMin_{}, jointFrictionMax_{}, jointDampingMin_{}, jointDampingMax_{};

        std::mt19937 gen_;
        std::normal_distribution<double> normDist_{0.0, 1.0};
        std::uniform_real_distribution<double> uniDist_{0.0, 1.0};
    };

}
