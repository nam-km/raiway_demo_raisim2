"""Export a raiway_parkour_e2e checkpoint to rsc/raiway/policies/<run>/policy.txt for the demo's mixed course.

    python tools/export_e2e.py -w <RUN>/full_N.pt [-l "label"] [--default]

The run's cfg.yaml gives the time steps, the actuator, the materials, the joint losses and the track block; the checkpoint
gives the frozen scan encoder, the actor that reads its latent and, when the actor reads one, the estimator.
The quantities training draws per episode (ground friction, restitution, joint losses) are exported at the middle of their ranges.
Needs numpy, torch and ruamel.yaml (the training conda env).
"""
import argparse
import math
import os
import re
import subprocess

import numpy as np
import torch
from ruamel.yaml import YAML

DEMO = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(DEMO, "rsc/raiway")
# SegwayController's observation: proprioception, the body grid, the tire lines; the estimator's history
PROPRIO, GRID, TIRE_LINES, COMMAND = 28, 212, 32, 2
OB_DIM = PROPRIO + GRID + TIRE_LINES
EST_HEAD, EST_FRAMES, EST_STRIDE = 16, 4, 2
URDF = "rsc/Raiway/urdf/raiway_param_20inch_new.urdf"
# Environment::terrainRandomization at the end of its curriculum: ground friction ~ U(0.4, 1.2), on SLOPE ~ U(max(0.4, 1.3 tan(angle)), 2.0);
# the course keeps its slope at level 1's 35 degrees, so the middle of what the two ranges share is inside every stretch's
FRICTION = 0.5 * (max(0.4, 1.3 * math.tan(math.radians(35.0))) + 1.2)
NOMINAL_WHEELS = {"wheel_radius": 0.254, "wheel_distance": 0.09745, "wheel_length": 0.052, "wheel_mass": 1.46382, "wheel_inertia": 0.102,
                  "footpos_x": 0.0, "footpos_y": 0.0, "footpos_z": -0.320}


def fmt(values):
    return " ".join("%.9g" % v for v in np.asarray(values, dtype=np.float64).ravel())


def fill_template(text):
    """raisim's URDF parameters at Environment::loadRobot's nominal (unrandomized) wheels"""
    params = {side + "_" + k: v for side in "LR" for k, v in NOMINAL_WHEELS.items()}
    value = lambda m: repr(float(params[m.group(1)]))
    text = re.sub(r"\{([^{}]*@@[^{}]*)\}", lambda m: repr(float(eval(re.sub(r"@@(\w+)", value, m.group(1)), {"__builtins__": {}}))), text)
    return re.sub(r"@@(\w+)", value, text)


def training_urdf(run_dir):
    """the URDF template the env loaded, at the run's commit"""
    commit = re.search(r"^commit: (\w+)", open(os.path.join(run_dir, "git_info.txt")).read(), re.M).group(1)
    repo = subprocess.check_output(["git", "-C", run_dir, "rev-parse", "--show-toplevel"], text=True).strip()
    return subprocess.check_output(["git", "-C", repo, "show", "%s:%s" % (commit, URDF)], text=True)


def linears(state, prefix):
    """the Linear layers of an nn.Sequential stored under prefix, in order"""
    index = sorted({int(m.group(1)) for k in state for m in [re.match(re.escape(prefix) + r"(\d+)\.weight$", k)] if m})
    return [(state["%s%d.weight" % (prefix, i)].numpy(), state["%s%d.bias" % (prefix, i)].numpy()) for i in index]


def write_mlp(out, layers):
    out.write("layers %d\n" % len(layers))
    for w, b in layers:
        out.write("linear %d %d\n%s\n%s\n" % (w.shape[1], w.shape[0], fmt(w), fmt(b)))


def joint_losses(randomization):
    """the middle of each joint type's friction and damping range, or none for a run that trained without them"""
    if not randomization["joint_friction_randomization"]:
        return [0.0] * 3, [0.0] * 3
    middle = lambda key: 0.5 * (randomization[key + "_min"] + randomization[key + "_max"])
    return [middle("joint_friction_" + j) for j in ("hfe", "kfe", "wheel")], [middle("joint_damping_" + j) for j in ("hfe", "kfe", "wheel")]


def update_list(out, name, label, default):
    """policies.txt: "default<TAB>name", then "name<TAB>label" per policy in export order"""
    path = os.path.join(out, "policies.txt")
    entries, current = [], None
    if os.path.exists(path):
        for line in open(path).read().splitlines():
            key, _, rest = line.partition("\t")
            if key == "default":
                current = rest
            elif rest and key != name:
                entries.append((key, rest))
    entries.append((name, label))
    if default or current is None:
        current = name
    with open(path, "w") as f:
        f.write("default\t%s\n" % current)
        for key, rest in entries:
            f.write("%s\t%s\n" % (key, rest))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-w", "--weight", required=True, help="<RUN>/full_N.pt")
    parser.add_argument("-l", "--label", help="the page's name for the policy; defaults to the run and checkpoint")
    parser.add_argument("--default", action="store_true", help="make it the policy the page starts with")
    parser.add_argument("-o", "--out", default=OUT)
    args = parser.parse_args()

    run_dir, fname = os.path.split(os.path.realpath(args.weight))
    it = fname.split("_", 1)[1].rsplit(".", 1)[0]
    cfg = YAML().load(open(os.path.join(run_dir, "cfg.yaml")))
    env, arch = cfg["environment"], cfg["architecture"]

    mean = np.loadtxt(os.path.join(run_dir, "mean%s.csv" % it))
    var = np.loadtxt(os.path.join(run_dir, "var%s.csv" % it))
    if mean.size != OB_DIM:
        raise SystemExit("%d observation statistics, the body grid and tire lines make %d" % (mean.size, OB_DIM))
    std = np.sqrt(var + 1e-8)

    ckpt = torch.load(args.weight, map_location="cpu", weights_only=False)
    state = ckpt["actor_architecture_state_dict"]
    encoder, actor = linears(state, "encoder.architecture."), linears(state, "head.MLP.architecture.")
    if not encoder or encoder[0][0].shape[1] != GRID:
        raise SystemExit("the actor has no scan encoder over the %d-point grid" % GRID)
    latent = encoder[-1][0].shape[0] // 2
    est_dim = actor[0][0].shape[1] - (OB_DIM - GRID + latent) - COMMAND
    if est_dim < 0:
        raise SystemExit("the actor reads %d inputs, fewer than its observation, latent and command" % actor[0][0].shape[1])

    urdf = fill_template(training_urdf(run_dir)).replace('filename="raiway_', 'filename="meshes/raiway_')
    efforts = {float(e) for e in re.findall(r'effort="([\d.]+)"', urdf)}
    if len(efforts) != 1:
        raise SystemExit("the training URDF's joints have different efforts %s" % sorted(efforts))
    # the demo's raiway.urdf carries the older policies' 90 Nm effort; the policy file sets the run's
    if re.sub(r'effort="[\d.]+"', "", urdf) != re.sub(r'effort="[\d.]+"', "", open(os.path.join(args.out, "raiway.urdf")).read()):
        raise SystemExit("the training URDF differs from rsc/raiway/raiway.urdf beyond the effort")
    act, res, track = env["actuator"], env["restitution"], env["track"]
    if not act["em_mor"]:
        raise SystemExit("the demo runs the policy with the EM-MOR actuators it trains with; this cfg has em_mor off")
    friction, damping = joint_losses(env["randomization"])

    name = "%s_%s" % (os.path.basename(run_dir), it)
    policy_dir = os.path.join(args.out, "policies", name)
    os.makedirs(policy_dir, exist_ok=True)
    with open(os.path.join(policy_dir, "policy.txt"), "w") as out:
        out.write("raiway_policy 4\n")
        out.write("checkpoint %s/%s\n" % (os.path.basename(run_dir), fname))
        out.write("simulation_dt %s\ncontrol_dt %s\n" % (env["simulation_dt"], env["control_dt"]))
        out.write("ob_dim %d\nest_dim %d\n" % (OB_DIM, est_dim))
        out.write("effort %s\n" % efforts.pop())
        out.write("actuator %s %s %s %s %s\n" % (act["gear_ratio"], act["torque_constant"], act["terminal_resistance"], act["bus_voltage_min"],
                                                 act["bus_voltage_max"]))
        # Environment::setRestitutionCoeff draws the coefficient in [under, upper) and its threshold from U(under, upper), else keeps the defaults
        restitution = (res["coeff_default"], res["threshold_default"])
        if env["randomization"]["restitution_randomization"]:
            restitution = (0.5 * (res["coeff_under_limit"] + res["coeff_upper_limit"]), 0.5 * (res["threshold_under_limit"] + res["threshold_upper_limit"]))
        out.write("material %.9g %.9g %.9g\n" % ((FRICTION,) + restitution))
        out.write("joint_friction %s\njoint_damping %s\n" % (fmt(friction), fmt(damping)))
        out.write("track %s %s %s %s %s %s %s %s\n" % (track["gap_width_min"], track["gap_width_max"], track["box_height_min"], track["box_height_max"],
                                                       track["pit_depth_min"], track["pit_depth_max"], track["pit_depth_full_level"], track["pit_fall_depth"]))
        out.write("ob_mean %s\nob_std %s\n" % (fmt(mean), fmt(std)))
        bound = np.asarray(arch["action_bound"], dtype=np.float64)
        out.write("action_bound %d %s\n" % (bound.size, fmt(bound)))
        out.write("encoder\n")
        write_mlp(out, encoder)
        out.write("actor\n")
        write_mlp(out, actor)
        if not est_dim:
            out.write("estimator 0\n")
        else:
            estimator = linears(ckpt["estimator_architecture_state_dict"], "MLP.architecture.")
            idx = np.tile(np.concatenate((np.arange(EST_HEAD), np.arange(PROPRIO, OB_DIM))), EST_FRAMES)
            if estimator[0][0].shape[1] != idx.size or estimator[-1][0].shape[0] != est_dim:
                raise SystemExit("the estimator maps %d inputs to %d outputs, not %d to %d" % (estimator[0][0].shape[1], estimator[-1][0].shape[0], idx.size, est_dim))
            est_truth_mean = np.loadtxt(os.path.join(run_dir, "est_truth_mean%s.csv" % it))
            est_truth_var = np.loadtxt(os.path.join(run_dir, "est_truth_var%s.csv" % it))
            out.write("estimator %d\nest_history %d %d\n" % (idx.size, EST_FRAMES, EST_STRIDE))
            out.write("est_in_mean %s\nest_in_std %s\n" % (fmt(mean[idx]), fmt(std[idx])))
            write_mlp(out, estimator)
            out.write("est_out_mean %s\nest_out_std %s\n" % (fmt(est_truth_mean), fmt(np.sqrt(est_truth_var + 1e-8))))
    label = args.label or "%s %s" % (os.path.basename(run_dir), fname)
    update_list(args.out, name, label, args.default)
    print("exported %s (latent %d, %s) to %s" % (label, latent, "with the estimator" if est_dim else "no estimator", policy_dir))


if __name__ == "__main__":
    main()
