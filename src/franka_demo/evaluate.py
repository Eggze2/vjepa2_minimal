"""Score a robot task offline from measured poses, contacts and velocities."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .tasks import SCHEDULES

MIN_LIFT_M = 0.05
TARGET_TOLERANCE_M = 0.02
MAX_GRASP_DRIFT_M = 0.005
DISTANCE_EPS_M = 1e-12  # Include decimal CSV values exactly on a geometric boundary.
RETREAT_CLEARANCE_M = 0.06
SETTLE_S = 0.5
TIME_EPS_S = 1e-8
MAX_SETTLED_SPEED_M_S = 0.01
MAX_SETTLED_ANGULAR_SPEED_RAD_S = 0.15


def _window(time, index):
    """Include the sample at or just before the start of the inspection window."""
    start = np.searchsorted(time, time[index] - SETTLE_S + TIME_EPS_S, side="right") - 1
    return slice(max(start, 0), index + 1)


def _grasp_checkpoint(rows, index, time, tcp, obj, contact, closed, started_on_table):
    """Measure finger contact and relative motion up to one observation."""
    tail = _window(time, index)
    duration = float(time[index] - time[tail.start])
    relative = tcp[tail] - obj[tail]
    drift = np.linalg.norm(relative[:, None] - relative[None, :], axis=2).max()
    row = rows[index]
    checks = {
        "started_on_table": bool(started_on_table),
        "sustained_bilateral_contact": duration >= SETTLE_S - TIME_EPS_S and bool(contact[tail].all()),
        "stable_relative_position": bool(drift <= MAX_GRASP_DRIFT_M + DISTANCE_EPS_M),
    }
    return {
        "time_s": float(time[index]),
        "window_s": duration,
        "tcp_z_mm": float(tcp[index, 2] * 1000),
        "object_z_mm": float(obj[index, 2] * 1000),
        "tcp_minus_object_xyz_mm": (relative[-1] * 1000).tolist(),
        "tcp_to_object_xy_mm": float(np.linalg.norm(relative[-1, :2]) * 1000),
        "tcp_to_initial_object_xy_mm": float(np.linalg.norm(tcp[index, :2] - obj[0, :2]) * 1000),
        "gripper_width_mm": float(row["gripper_width_m"]) * 1000,
        "target_closedness": float(row["target_closedness"]),
        "cmd_closed": bool(closed[index]),
        "bilateral_contact": bool(contact[index]),
        "relative_drift_mm": float(drift * 1000),
        "checks": checks,
        "success": all(checks.values()),
    }


def assess(trace_path, task="pick-place", reach_goal=None):
    """Score only the trace. An explicit reach goal is the target TCP XYZ in metres."""
    if task not in SCHEDULES:
        raise ValueError(f"Unknown task {task!r}")
    if task == "reach" and reach_goal is None:
        raise ValueError("The reach task requires a target TCP position in metres")
    with Path(trace_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def values(name):
        return np.array([float(row[name]) for row in rows])

    def flags(name):
        return np.array([row[name].lower() in {"true", "1"} for row in rows])

    def positions(body, axes):
        return np.column_stack([values(f"{body}_{axis}") for axis in axes])

    time = values("time_s")
    tcp = positions("tcp", "xyz")
    report = {"task": task, "duration_s": float(time[-1] - time[0]), "sample_count": len(rows),
              "wall_duration_s": float(rows[-1]["wall_s"]) - float(rows[0]["wall_s"])}

    if task == "reach":
        goal = np.asarray(reach_goal, dtype=float)
        error = np.linalg.norm(tcp - goal, axis=1)
        checks = {"tcp_within_target": error[-1] <= TARGET_TOLERANCE_M + DISTANCE_EPS_M}
        report.update(initial_tcp_xyz_m=tcp[0].tolist(), final_tcp_xyz_m=tcp[-1].tolist(),
                      target_tcp_xyz_m=goal.tolist(), error_measure="tcp_to_goal_xyz")
    else:
        cube = positions("cube", "xyz")
        target = positions("target", "xy")
        bottom = values("cube_bottom_z_m")
        lift = bottom - bottom[0]
        left, right, closed = (flags(name) for name in ("left_contact", "right_contact", "cmd_closed"))
        # A wide object can be held with less than half of the gripper stroke.
        held = left & right
        on_table = flags("table_contact")
        xy_delta = cube[:, :2] - target
        error = np.linalg.norm(xy_delta, axis=1)
        report.update(source_xy_m=cube[0, :2].tolist(), target_xy_m=target[-1].tolist(),
                      final_xy_m=cube[-1, :2].tolist(), error_measure="cube_to_target_xy",
                      final_bottom_height_mm=float(bottom[-1] * 1000),
                      final_lift_from_start_mm=float(lift[-1] * 1000),
                      peak_lift_while_held_mm=float(np.where(held, lift, 0).max() * 1000),
                      initial_bilateral_grip=bool(held[0]), final_bilateral_grip=bool(held[-1]),
                      ever_bilateral_grip=bool(held.any()), final_cmd_closed=bool(closed[-1]))
        if task == "grasp":
            xy_delta = tcp[:, :2] - cube[0, :2]
            error = np.linalg.norm(xy_delta, axis=1)
            report.update(error_measure="tcp_to_initial_cube_xy", target_xy_m=cube[0, :2].tolist(),
                          final_xy_m=tcp[-1, :2].tolist(), initial_tcp_xyz_m=tcp[0].tolist(),
                          final_tcp_xyz_m=tcp[-1].tolist(), final_cube_xyz_m=cube[-1].tolist())

            def checkpoint(index):
                return _grasp_checkpoint(rows, index, time, tcp, cube, held, closed, on_table[0])

            step_four = [i for i, row in enumerate(rows)
                         if row["action_index"] == "4" and row["phase"] != "settle"]
            final = checkpoint(len(rows) - 1)
            checks = final["checks"]
            transient = held.any() and not checks["sustained_bilateral_contact"]
            report.update(step_4=checkpoint(step_four[-1]) if step_four else None, final=final,
                          ever_finger_contact=bool((left | right).any()),
                          transient_bilateral_contact=bool(transient))
        elif task == "carry":
            # A carry trial may begin already lifted. Clearance is measured from the tabletop at z=0.
            checks = {"started_in_bilateral_grip": held[0], "final_bilateral_grip": held[-1],
                      "final_lift_from_table": not on_table[-1] and bottom[-1] >= MIN_LIFT_M - DISTANCE_EPS_M,
                      "within_target": error[-1] <= TARGET_TOLERANCE_M + DISTANCE_EPS_M}
        else:
            clearance = tcp[-1, 2] - float(rows[-1]["cube_top_z_m"])
            tail = _window(time, len(rows) - 1)
            speed = values("speed_m_s")[tail].max()
            spin = values("angular_speed_rad_s")[tail].max()
            released = (~closed[tail] & ~left[tail] & ~right[tail]).all()
            settled = (time[-1] - time[0] >= SETTLE_S - TIME_EPS_S and on_table[tail].all()
                       and speed <= MAX_SETTLED_SPEED_M_S and spin <= MAX_SETTLED_ANGULAR_SPEED_RAD_S)
            checks = {"lifted_in_bilateral_grip": (held & (lift >= MIN_LIFT_M - DISTANCE_EPS_M)).any(),
                      "released_and_clear": released and clearance >= RETREAT_CLEARANCE_M - DISTANCE_EPS_M,
                      "settled_on_table": settled, "within_target": error[-1] <= TARGET_TOLERANCE_M + DISTANCE_EPS_M}
            report.update(final_tcp_clearance_mm=float(clearance * 1000),
                          settled_window_s=float(time[-1] - time[tail][0]),
                          max_settled_speed_mm_s=float(speed * 1000), max_settled_spin_rad_s=float(spin))
        report["final_error_xy_mm"] = (xy_delta[-1] * 1000).tolist()

    report.update(initial_error_mm=float(error[0] * 1000), min_error_mm=float(error.min() * 1000),
                  final_error_mm=float(error[-1] * 1000),
                  checks={name: bool(value) for name, value in checks.items()}, success=bool(all(checks.values())))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--task", choices=SCHEDULES, default="pick-place")
    parser.add_argument("--reach-goal", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="Target TCP in metres for --task reach")
    args = parser.parse_args()
    if args.task == "reach" and args.reach_goal is None:
        parser.error("--task reach requires --reach-goal X Y Z")
    print(json.dumps(assess(args.trace, args.task, args.reach_goal), indent=2))


if __name__ == "__main__":
    main()
