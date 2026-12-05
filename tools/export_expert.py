"""Export a raiway_parkour_experts expert checkpoint to rsc/raiway/experts/<task>/policy.txt for the demo's parkour course.

    python tools/export_expert.py -w <RUN>/full_N.pt [--env_cfg <cfg.yaml>]

The run's cfg.yaml gives the task and the architecture; an actor trained with --no_est is exported without the
estimator. The environment block (time steps, actuator, materials, goal law, lie-back limits, voxel size) comes from the
same cfg, or from --env_cfg for a checkpoint whose own cfg predates the env it now runs in (the expanded warm starts):
a training cfg.yaml with a tasks block is folded for the task.
Needs numpy, torch and ruamel.yaml (the training conda env).
"""
import argparse
import os
import re
import subprocess

import numpy as np
import torch
from ruamel.yaml import YAML

DEMO = os.path.realpath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(DEMO, "rsc/raiway")
TASKS = ("jumpup", "gap", "jumpdown", "crawl")
PROPRIO, LINE, LINES, COMMAND, EST_OUT = 28, 53, 4, 2, 4


def fmt(values):
    return " ".join("%.9g" % v for v in np.asarray(values, dtype=np.float64).ravel())


NOMINAL_WHEELS = {"wheel_radius": 0.254, "wheel_distance": 0.09745, "wheel_length": 0.052, "wheel_mass": 1.46382, "wheel_inertia": 0.102,
                  "footpos_x": 0.0, "footpos_y": 0.0, "footpos_z": -0.320}


def fill_template(text):
    """raisim's URDF parameters at Environment::buildRobot's nominal (unrandomized) wheels"""
    params = {side + "_" + k: v for side in "LR" for k, v in NOMINAL_WHEELS.items()}
    value = lambda m: repr(float(params[m.group(1)]))
    text = re.sub(r"\{([^{}]*@@[^{}]*)\}", lambda m: repr(float(eval(re.sub(r"@@(\w+)", value, m.group(1)), {"__builtins__": {}}))), text)
    return re.sub(r"@@(\w+)", value, text)


def training_urdf(run_dir, env_cfg, name):
    """the URDF template the env loads: at the run's commit, or in the working tree --env_cfg belongs to"""
    path = "rsc/Raiway/urdf/" + name
    info = os.path.join(run_dir, "git_info.txt")
    if not env_cfg and os.path.exists(info):
        commit = re.search(r"^commit: (\w+)", open(info).read(), re.M).group(1)
        repo = subprocess.check_output(["git", "-C", run_dir, "rev-parse", "--show-toplevel"], text=True).strip()
        return subprocess.check_output(["git", "-C", repo, "show", "%s:%s" % (commit, path)], text=True)
    if not env_cfg:
        raise SystemExit("%s has no git_info.txt to find its URDF at; name the env with --env_cfg" % run_dir)
    repo = subprocess.check_output(["git", "-C", os.path.dirname(os.path.realpath(env_cfg)), "rev-parse", "--show-toplevel"], text=True).strip()
    return open(os.path.join(repo, path)).read()


def fold_task(cfg, task):
    """raisimGymForSegway/helper/task_cfg.py: tasks.<task> folded into environment"""
    env = cfg["environment"]
    tasks = cfg.get("tasks")
    if tasks is None:
        if env["task"] != task:
            raise SystemExit("the env cfg was folded for %s, not %s" % (env["task"], task))
        return env
    for block, values in tasks[task].items():
        if isinstance(values, dict):
            env[block].update(values)
        else:
            env[block] = values
    env["task"] = task
    return env


def linears(state, prefix):
    """the Linear layers of an nn.Sequential stored under prefix, in order"""
    index = sorted({int(m.group(1)) for k in state for m in [re.match(re.escape(prefix) + r"(\d+)\.weight$", k)] if m})
    return [(state["%s%d.weight" % (prefix, i)].numpy(), state["%s%d.bias" % (prefix, i)].numpy()) for i in index]


def write_mlp(out, layers):
    out.write("layers %d\n" % len(layers))
    for w, b in layers:
        out.write("linear %d %d\n%s\n%s\n" % (w.shape[1], w.shape[0], fmt(w), fmt(b)))


def pooled(mean, var, sd_floor):
    """VectorizedEnvironment::poolObStatistics: each scan layer's point along the line shares one mean and variance over the 4 lines"""
    mean, var = mean.copy(), var.copy()
    for layer in range(2):
        start = PROPRIO + layer * LINES * LINE
        for j in range(LINE):
            idx = start + j + LINE * np.arange(LINES)
            m = mean[idx].mean()
            v = max((var[idx] + mean[idx] ** 2).mean() - m * m, sd_floor ** 2)
            mean[idx], var[idx] = m, v
    return mean, var


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("-w", "--weight", required=True, help="<RUN>/full_N.pt")
    parser.add_argument("--env_cfg", help="cfg.yaml of the env the expert runs in; defaults to the run's")
    parser.add_argument("-o", "--out", default=OUT)
    args = parser.parse_args()

    run_dir, fname = os.path.split(os.path.realpath(args.weight))
    it = fname.split("_", 1)[1].rsplit(".", 1)[0]
    run_cfg = YAML().load(open(os.path.join(run_dir, "cfg.yaml")))
    task = run_cfg["environment"]["task"]
    if task not in TASKS:
        raise SystemExit("task %s is none of %s" % (task, TASKS))
    env = fold_task(YAML().load(open(args.env_cfg)), task) if args.env_cfg else run_cfg["environment"]
    arch = run_cfg["architecture"]

    ob_dim = PROPRIO + 2 * LINES * LINE + COMMAND
    mean = np.loadtxt(os.path.join(run_dir, "mean%s.csv" % it))
    var = np.loadtxt(os.path.join(run_dir, "var%s.csv" % it))
    if mean.size != ob_dim:
        raise SystemExit("%d observation statistics, the two-layer voxel scan has %d" % (mean.size, ob_dim))
    mean, var = pooled(mean, var, env["scan"]["voxel_size"])
    std = np.sqrt(var + 1e-8)

    ckpt = torch.load(args.weight, map_location="cpu", weights_only=False)
    actor = linears(ckpt["actor_architecture_state_dict"], "MLP.architecture.")
    est_dim = actor[0][0].shape[1] - ob_dim
    if est_dim not in (0, EST_OUT):
        raise SystemExit("the actor reads %d inputs, neither %d obs nor them + %d estimates" % (actor[0][0].shape[1], ob_dim, EST_OUT))
    est_frames, est_stride = 6, 2
    if est_dim:
        estimator = linears(ckpt["estimator_architecture_state_dict"], "MLP.architecture.")
        if estimator[0][0].shape[1] != est_frames * PROPRIO:
            raise SystemExit("the estimator reads %d inputs, not %d frames of %d" % (estimator[0][0].shape[1], est_frames, PROPRIO))
        est_truth_mean = np.loadtxt(os.path.join(run_dir, "est_truth_mean%s.csv" % it))
        est_truth_var = np.loadtxt(os.path.join(run_dir, "est_truth_var%s.csv" % it))

    # the demo's raiway.urdf carries the older policies' 90 Nm effort; the experts' differs only there and loadPolicy sets it
    urdf = fill_template(training_urdf(run_dir, args.env_cfg, env["urdf"])).replace('filename="raiway_', 'filename="meshes/raiway_')
    efforts = {float(e) for e in re.findall(r'effort="([\d.]+)"', urdf)}
    if len(efforts) != 1:
        raise SystemExit("the training URDF's joints have different efforts %s" % sorted(efforts))
    effort = efforts.pop()
    demo_urdf = open(os.path.join(DEMO, "rsc/raiway/raiway.urdf")).read()
    if re.sub(r'effort="[\d.]+"', "", urdf) != re.sub(r'effort="[\d.]+"', "", demo_urdf):
        raise SystemExit("the training URDF differs from rsc/raiway/raiway.urdf beyond the effort")
    act, res, goal, jump = env["actuator"], env["restitution"], env["goal"], env["jump"]
    if not act["em_mor"]:
        raise SystemExit("the demo runs the experts with the EM-MOR actuators they train with; this cfg has em_mor off")
    policy_dir = os.path.join(args.out, "experts", task)
    os.makedirs(policy_dir, exist_ok=True)
    with open(os.path.join(policy_dir, "policy.txt"), "w") as out:
        out.write("raiway_policy 3\n")
        out.write("checkpoint %s/%s\n" % (os.path.basename(run_dir), fname))
        out.write("simulation_dt %s\ncontrol_dt %s\n" % (env["simulation_dt"], env["control_dt"]))
        out.write("ob_dim %d\nscan_type 4\nest_dim %d\n" % (ob_dim, est_dim))
        out.write("task %s\n" % task)
        out.write("effort %s\n" % effort)
        out.write("actuator %s %s %s %s %s\n" % (act["gear_ratio"], act["torque_constant"], act["terminal_resistance"], act["bus_voltage_min"],
                                                 act["bus_voltage_max"]))
        out.write("material 0.8 %s %s\n" % (res["coeff_default"], res["threshold_default"]))
        out.write("goal %s %s %s %s %s %s %s\n" % (goal["ref_horizon"], goal["yaw_gain"], goal["max_yaw_rate"], goal["arrive_radius"],
                                                   goal["arrive_exit_radius"], goal["test_ahead"], goal["test_speed"]))
        out.write("lie_back %d %s %s\n" % (int(jump["lie_back"]), jump["roll_limit"], jump["upright_min"]))
        out.write("ob_mean %s\nob_std %s\n" % (fmt(mean), fmt(std)))
        bound = np.asarray(arch["action_bound"], dtype=np.float64)
        out.write("action_bound %d %s\n" % (bound.size, fmt(bound)))
        out.write("actor\n")
        write_mlp(out, actor)
        if not est_dim:
            out.write("estimator 0\n")
        else:
            idx = np.tile(np.arange(PROPRIO), est_frames)
            out.write("estimator %d\nest_history %d %d\n" % (idx.size, est_frames, est_stride))
            out.write("est_in_mean %s\nest_in_std %s\n" % (fmt(mean[idx]), fmt(std[idx])))
            write_mlp(out, estimator)
            out.write("est_out_mean %s\nest_out_std %s\n" % (fmt(est_truth_mean), fmt(np.sqrt(est_truth_var + 1e-8))))
    print("exported %s %s (%s, %s) to %s" % (task, fname, os.path.basename(run_dir), "with the estimator" if est_dim else "no estimator", policy_dir))


if __name__ == "__main__":
    main()
