"""Generate offline training data with the Franka arm and Robotiq hand."""

import argparse
import json
from pathlib import Path

import numpy as np

from franka_demo.objects import OBJECTS
from franka_demo.physics import Scene


STEP_SECONDS = 0.4


def collect(directory, rng, image_size):
    sign = rng.choice([-1, 1])
    source = np.array([rng.uniform(.46, .52), sign * rng.uniform(.06, .105)])
    target = np.array([rng.uniform(.46, .52), -sign * rng.uniform(.06, .105)])
    lift = rng.uniform(.135, .166)
    kind = str(rng.choice(tuple(OBJECTS)))
    grasp_z = OBJECTS[kind].grasp_z
    scene = Scene(source, target, render_size=image_size, kind=kind)
    try:
        frames = [scene.rgb()]
        states = [scene.state()]
        times = [scene.time]
        actions = []

        # Each subdivision is one issued command and one measured transition.
        # The free cube moves only through the MuJoCo dynamics and finger contacts.
        targets = [
            (source, .145, False, 3), (source, grasp_z, False, 4),
            (source, grasp_z, True, 2), (source, lift, True, 5),
            (target, lift, True, 6), (target, grasp_z + .002, True, 4),
            (target, grasp_z + .002, False, 2), (target, .16, False, 4),
        ]
        for xy, z, closed, subdivisions in targets:
            waypoints = np.linspace(scene.tcp, np.r_[xy, z], subdivisions + 1)[1:]
            for xyz in waypoints:
                before = states[-1]
                # The arm servo maintains a fixed orientation throughout.
                command = np.r_[xyz - before[:3], np.zeros(3), float(closed) - before[6]]
                actions.append(command.astype(np.float32))
                scene.move(xyz, closed, STEP_SECONDS)
                frames.append(scene.rgb())
                states.append(scene.state())
                times.append(scene.time)

        directory.mkdir(parents=True, exist_ok=True)
        for name, array in (
            ("rgb", frames), ("actions", actions), ("states", states), ("time_s", times),
        ):
            np.save(directory / f"{name}.npy", np.asarray(array), allow_pickle=False)
        return {
            "trajectory_id": directory.name,
            "video": f"{directory.name}/rgb.npy",
            "states": f"{directory.name}/states.npy",
            "actions": f"{directory.name}/actions.npy",
            "time_s": f"{directory.name}/time_s.npy",
            "object": kind,
            "source_xy_m": source.tolist(),
            "target_xy_m": target.tolist(),
        }
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--val-fraction", type=float, default=.2)
    parser.add_argument("--seed", type=int, default=61011)
    args = parser.parse_args()
    if args.episodes < 2 or not 0 < args.val_fraction < 1:
        parser.error("Choose at least two trajectories and a validation fraction between 0 and 1.")
    rng = np.random.default_rng(args.seed)
    n_val = np.clip(round(args.episodes * args.val_fraction), 1, args.episodes - 1)
    val_ids = set(rng.permutation(args.episodes)[:n_val])
    rows = {"train": [], "val": []}
    for i in range(args.episodes):
        split = "val" if i in val_ids else "train"
        row = collect(args.out / f"trajectory-{i:04d}", rng, args.image_size)
        rows[split].append(row)
        print(f"{row['trajectory_id']}  {split}", flush=True)
    for name, entries in rows.items():
        manifest = args.out / f"{name}.jsonl"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in entries))
        print(f"{manifest}: {len(entries)} trajectories", flush=True)


if __name__ == "__main__":
    main()
