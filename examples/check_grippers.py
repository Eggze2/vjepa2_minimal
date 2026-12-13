"""CPU-only mechanics controls. These scripted motions are excluded from visual trials."""

import argparse
from contextlib import closing
import csv
from itertools import product
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from franka_demo.objects import OBJECTS
from franka_demo.physics import CAPTURE_HZ, START_XYZ, Scene
from franka_demo.robot import HIGH, LOW, STEP_SECONDS, command


def measure(scene):
    state = scene.state()
    left, right = scene.finger_contacts
    return dict(time_s=scene.time, tcp_x_m=state[0], tcp_y_m=state[1], tcp_z_m=state[2],
                measured_closedness=state[6], width_mm=scene.gripper_width * 1000,
                left_contact=left, right_contact=right, table_contact=scene.table_contact,
                bottom_mm=scene.cube_bottom * 1000, cube_x_m=scene.cube[0],
                cube_y_m=scene.cube[1], cube_z_m=scene.cube[2])


def move(scene, frames, actions, phase, xyz, grip, duration=STEP_SECONDS):
    """Record the command, all samples during motion and the measured endpoint."""
    initial = scene.state()
    target = np.asarray(xyz)
    cmd = dict(step=len(actions) + 1, phase=phase, duration_s=duration,
               start_x_m=initial[0], start_y_m=initial[1], start_z_m=initial[2],
               start_closedness=initial[6], goal_x_m=target[0], goal_y_m=target[1],
               goal_z_m=target[2], goal_closedness=grip)

    def capture(current):
        frames.append({**cmd, **measure(current)})

    scene.move(target, grip, duration, capture)
    error = np.linalg.norm(scene.tcp - target) * 1000
    actions.append({**cmd, **measure(scene), "tracking_error_mm": error})


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def probe_hand(gripper, out):
    """Check all IK corners and the mapping from target drive to actual finger separation."""
    frames, actions = [], []
    with closing(Scene(gripper=gripper)) as scene:
        solutions = []
        for xyz in product(*zip(LOW[:3], HIGH[:3])):
            joints = scene._ik(xyz, scene.data.qpos[:7])
            solutions.append(dict(xyz_m=np.asarray(xyz).tolist(), joints_rad=joints.tolist()))
        for g in (0., .25, .50, .75, 1., 1., .75, .50, .25, 0.):
            move(scene, frames, actions, "aperture", START_XYZ, g)

    save(out / f"{gripper}-aperture-frames.csv", frames)
    save(out / f"{gripper}-aperture-actions.csv", actions)
    return dict(gripper=gripper, ik_corners=solutions,
                command=[a["goal_closedness"] for a in actions],
                measured=[float(a["measured_closedness"]) for a in actions],
                width_mm=[a["width_mm"] for a in actions],
                max_tracking_error_mm=max(a["tracking_error_mm"] for a in actions))


def probe_grasp(gripper, kind, out):
    """Compare zero measured-state deltas to unchanged actuator targets after the same lift."""
    frames, actions = [], []
    prefix = f"{gripper}-{kind}"
    results = []
    with closing(Scene(gripper=gripper, kind=kind)) as scene:
        approach = [*scene.source_xy, .14]
        grasp = [*scene.source_xy, OBJECTS[kind].grasp_z]
        lift = [*scene.source_xy, .145]
        for phase, target, grip, seconds in (
            ("approach", approach, 0, .9), ("descend", grasp, 0, 1.0),
            ("close", grasp, 1, .8), ("lift", lift, 1, 1.1), ("settle", lift, 1, .4),
        ):
            move(scene, frames, actions, phase, target, grip, seconds)
        save(out / f"{prefix}-setup-frames.csv", frames)
        save(out / f"{prefix}-setup-actions.csv", actions)
        acquired = all(scene.finger_contacts) and scene.cube_bottom >= .05
        spec = mj.mjtState.mjSTATE_INTEGRATION
        snapshot = np.empty(mj.mj_stateSize(scene.model, spec))
        mj.mj_getState(scene.model, scene.data, snapshot, spec)
        for mode in ("retain_target", "zero_delta"):
            scene.restore(snapshot)
            frames, actions = [], []
            initial_height = scene.cube_bottom * 1000
            for _ in range(10):
                xyz, grip = ((lift, 1.) if mode == "retain_target"
                             else command(scene.state(), np.zeros(7)))
                move(scene, frames, actions, mode, xyz, grip)

            loss = next((f for f in frames if not (f["left_contact"] and f["right_contact"])), None)
            height = scene.cube_bottom * 1000
            held = all(scene.finger_contacts) and height >= 50
            move(scene, frames, actions, "release", scene.tcp, 0., .8)
            empty = scene.table_contact and not any(scene.finger_contacts)
            save(out / f"{prefix}-{mode}-frames.csv", frames)
            save(out / f"{prefix}-{mode}-actions.csv", actions)
            results.append(dict(
                gripper=gripper, kind=kind, mode=mode, acquired=acquired,
                initial_bottom_mm=initial_height, final_hold_bottom_mm=height,
                first_contact_loss_s=loss["time_s"] if loss else None,
                held_after_10=held, on_table_after_open=empty,
                max_tracking_error_mm=max(a["tracking_error_mm"] for a in actions),
            ))
            print(prefix, mode, "acquired", acquired, "held", held, "released", empty)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/study/mechanics"))
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    hands = ("panda", "robotiq")
    report = dict(
        experiment="Scripted gripper mechanics only", mujoco=mj.__version__,
        capture_hz=CAPTURE_HZ, step_seconds=STEP_SECONDS, hold_steps=10,
        aperture=[probe_hand(hand, args.out) for hand in hands],
        holds=[test for hand in hands for kind in OBJECTS
               for test in probe_grasp(hand, kind, args.out)],
    )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
