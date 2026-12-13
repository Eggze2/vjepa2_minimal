"""Offline representation and action audits with independent MuJoCo replay branches."""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
from statistics import mean

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch

from franka_demo.objects import OBJECTS
from franka_demo.physics import Scene
from franka_demo.robot import STEP_SECONDS, command
from vjepa2.planning import goal_energy
from vjepa2.world_model import VJEPA2AC


STATE = mj.mjtState.mjSTATE_INTEGRATION
# Object start and destination XY in metres for the matched action probes.
PROBE_LAYOUTS = {
    "A": ((0.49, -0.09), (0.49, 0.09)),
    "B": ((0.47, -0.07), (0.53, 0.07)),
    "C": ((0.51, 0.075), (0.46, -0.085)),
}
TARGETS = {"hover": "grasp", "approach": "grasp", "grasp": "lifted",
           "lifted": "carry", "empty_lift": "carry"}


def measurements(scene):
    left, right = scene.finger_contacts
    return dict(state=scene.state().tolist(), aperture_m=scene.gripper_width,
                object_xyz_m=scene.cube.tolist(), bottom_m=scene.cube_bottom,
                left=left, right=right, held=left and right, table=scene.table_contact)


def reference_states(scene, directory):
    """Record physical poses for encoder comparisons and resets. No object teleportation."""
    frames = {}
    source, target = scene.source_xy, scene.target_xy
    z = OBJECTS[scene.kind].grasp_z

    def capture(name):
        snapshot = np.empty(mj.mj_stateSize(scene.model, STATE))
        mj.mj_getState(scene.model, scene.data, snapshot, STATE)
        np.save(directory / f"{name}.npy", snapshot)
        rgb = scene.rgb()
        Image.fromarray(rgb).save(directory / f"{name}.png")
        frames[name] = snapshot, rgb, measurements(scene)

    scene.move([*source, .145], 0, .9)
    scene.hold(0, .4)
    capture("hover")
    scene.move([*source, z], 0, 1)
    scene.hold(0, .4)
    capture("approach")
    scene.hold(1, .8)
    capture("grasp")
    scene.move([*source, .145], 1, 1.1)
    scene.hold(1, .4)
    capture("lifted")
    scene.move([*target, .145], 1, 1.3)
    scene.hold(1, .4)
    capture("carry")

    # Return to the open-hand branch. Close beside the object, then reproduce
    # the loaded hand's measured aperture at the lift pose with an empty hand.
    scene.restore(frames["hover"][0])
    beside = source - [.08, 0]
    scene.move([*beside, .145], 0, .7)
    scene.move([*beside, z], 0, 1)
    scene.hold(1, .8)
    capture("empty_closed")
    scene.move([*beside, .145], 1, 1)
    fraction = frames["lifted"][2]["state"][6]
    scene.move([*source, .145], fraction, .7)
    # The unloaded pads open differently from loaded ones at the same joint angle.
    # Match the physical aperture for this offline image only.
    for _ in range(3):
        fraction += (scene.gripper_width - frames["lifted"][2]["aperture_m"]) / .085
        scene.hold(fraction, .6)
    capture("empty_lift")
    return frames


def encoder_audit(frames, features):
    names = list(frames)
    observations = {name: frames[name][2] for name in names}
    all_features = torch.cat(list(features.values())).float()
    distances = {name: dict(zip(names, goal_energy(z.float(), all_features).tolist()))
                 for name, z in features.items()}
    held, empty = observations["lifted"], observations["empty_lift"]
    return dict(observations=observations, l1=distances,
                lifted_empty_l1=distances["lifted"]["empty_lift"],
                open_closed_l1=distances["approach"]["grasp"],
                lift_tcp_difference_mm=float(np.linalg.norm(
                    np.subtract(held["state"][:3], empty["state"][:3])) * 1000),
                lift_aperture_difference_mm=1000 * abs(held["aperture_m"] - empty["aperture_m"]))


def candidates(start, state):
    """Match commands within direction pairs. A loaded gripper needs closing pressure."""
    opened, closed = -min(.75, float(state[6])), min(.75, 1 - float(state[6]))
    grip = closed if start in ("lifted", "empty_lift", "grasp") else opened
    actions = {"zero": np.zeros(7)}
    pairs = {}

    def add(name, delta, axis=0, step=0):
        action = np.zeros(7)
        action[axis], action[6] = step, delta
        actions[name] = action

    add("close", closed)
    if start in ("lifted", "empty_lift", "grasp"):
        add("open", opened)
        pairs["gripper"] = ("close", "open")
    else:
        pairs["gripper"] = ("close", "zero")

    # Do not drive the tool through the table in low start states.
    if start in ("hover", "lifted", "empty_lift"):
        for axis, key in enumerate("xyz"):
            add(key + "-", grip, axis, -.04)
            add(key + "+", grip, axis, .04)
            pairs[key] = (key + "-", key + "+")
        if grip == closed:
            add("y_open", opened, 1, .04)
            pairs["transport"] = ("y+", "y_open")
        else:
            add("y_close", closed, 1, .04)
            pairs["transport"] = ("y_close", "y+")
    else:
        add("lift_open", opened, 2, .04)
        add("lift_close", closed, 2, .04)
        pairs["lift"] = ("lift_close", "lift_open")
    return actions, pairs


def compare_pairs(pairs, predicted, actual, keys):
    """Use each rendered outcome as target, once per direction of a binary test."""
    rows = []
    for contrast, pair in pairs.items():
        for label, other in (pair, pair[::-1]):
            costs = goal_energy(torch.stack([predicted[label], predicted[other]]), actual[label][None])
            correct, alternative = costs.tolist()
            rows.append(dict(**keys, contrast=contrast, target=label, alternative=other,
                             matched_l1=correct, alternative_l1=alternative,
                             actual_pair_l1=goal_energy(actual[label][None], actual[other][None]).item(),
                             correct=correct < alternative, tie=correct == alternative))
    return rows


def replay(scene, model, directory, frames, features, keys):
    start = keys["start"]
    snapshot, _, metadata = frames[start]
    state = np.array(metadata["state"], dtype=np.float32)
    actions, pairs = candidates(start, state)
    commands = torch.tensor(np.stack(list(actions.values())), dtype=torch.float32)
    latent = torch.cat([model.predict(features[start], state, chunk) for chunk in commands.split(8)])
    predicted = dict(zip(actions, latent.float()))
    goal = features[TARGETS[start]].float()
    actual, rows = {}, []
    for i, (name, action) in enumerate(actions.items()):
        scene.restore(snapshot)
        xyz, closedness = command(state, action)
        scene.move(xyz, closedness, STEP_SECONDS, lambda _: None)
        stem = f"{start}_{name}"
        rgb = scene.rgb()
        Image.fromarray(rgb).save(directory / f"{stem}.png")
        np.save(directory / f"{stem}.predicted.npy", latent[i].cpu().numpy())
        actual[name] = model.encode(rgb).float()[0]
        observation = measurements(scene)
        rows.append(dict(**keys, action=name, target=TARGETS[start], delta=action.tolist(),
                         target_closedness=closedness, **observation,
                         prediction_l1=goal_energy(predicted[name][None], actual[name][None]).item(),
                         predicted_goal_l1=goal_energy(predicted[name][None], goal).item(),
                         observed_goal_l1=goal_energy(actual[name][None], goal).item()))

    p = [row["predicted_goal_l1"] for row in rows]
    a = [row["observed_goal_l1"] for row in rows]
    best = int(np.argmin(p))
    ranking = dict(**keys, target=TARGETS[start], spearman=float(spearmanr(p, a).statistic),
                   predicted_best=rows[best]["action"], observed_best=rows[np.argmin(a)]["action"],
                   best_agreement=a[best] == min(a), regret_l1=a[best] - min(a))
    return rows, compare_pairs(pairs, predicted, actual, keys), ranking


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def audit(model, camera, out):
    encoder, actions, directions, rankings = {}, [], [], []
    for kind in ("cube", "box", "cup"):
        for layout, (source, target) in PROBE_LAYOUTS.items():
            tag = f"{kind}-{layout}"
            directory = out / tag
            directory.mkdir(parents=True)
            with closing(Scene(source, target, kind=kind, gripper="robotiq", camera_azimuth=camera)) as scene:
                frames = reference_states(scene, directory)
                features = {name: model.encode(rgb) for name, (_, rgb, _) in frames.items()}
                encoder[tag] = encoder_audit(frames, features)
                for start in TARGETS:
                    keys = dict(kind=kind, layout=layout, start=start)
                    rows, tests, ranking = replay(scene, model, directory, frames, features, keys)
                    actions.extend(rows)
                    directions.extend(tests)
                    rankings.append(ranking)
            print(tag, "complete", flush=True)

    scores = {}
    for key in sorted({r["contrast"] for r in directions}):
        rows = [r for r in directions if r["contrast"] == key]
        scores[key] = dict(correct=sum(r["correct"] for r in rows), total=len(rows),
                           ties=sum(r["tie"] for r in rows))
    summary = dict(camera=camera, gripper="robotiq", step_seconds=STEP_SECONDS,
                   encoder=encoder, rankings=rankings, directional_accuracy=scores,
                   mean_prediction_l1=mean(r["prediction_l1"] for r in actions),
                   mean_spearman=mean(r["spearman"] for r in rankings),
                   best_agreement=sum(r["best_agreement"] for r in rankings),
                   ranking_sets=len(rankings), actions=len(actions))
    write_csv(out / "actions.csv", actions)
    write_csv(out / "directions.csv", directions)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("encoder", "rankings")}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=-45)
    parser.add_argument("--out", type=Path, default=Path("runs/interaction"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    audit(VJEPA2AC(), args.camera, args.out)


if __name__ == "__main__":
    main()
