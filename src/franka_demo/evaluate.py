"""Score the physical trace after the gripper has released the cube."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MIN_LIFT_M = 0.05
TARGET_TOLERANCE_M = 0.02
RETREAT_CLEARANCE_M = 0.06
SETTLE_S = 0.5
MAX_SETTLED_SPEED_M_S = 0.01
MAX_SETTLED_ANGULAR_SPEED_RAD_S = 0.15


def assess(trace_path):
    with Path(trace_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def values(name):
        return np.array([float(row[name]) for row in rows])

    def flags(name):
        return np.array([row[name].lower() in {"true", "1"} for row in rows])

    time = values("time_s")
    left = flags("left_contact")
    right = flags("right_contact")
    closed = flags("cmd_closed")
    bottom = values("cube_bottom_z_m")
    center_z = values("cube_z")
    lift = bottom - bottom[0]
    bilateral = left & right & closed
    lifted = bilateral & (lift >= MIN_LIFT_M)
    held_height = np.where(bilateral, lift, 0).max()

    # A rotated cube is centrally symmetric, so the top is as far above its
    # center as the lowest corner is below it.
    top = 2 * center_z - bottom
    clearance = values("tcp_z")[-1] - top[-1]
    error_x = values("cube_x") - values("target_x")
    error_y = values("cube_y") - values("target_y")
    error_xy = np.hypot(error_x, error_y)
    # Include the last sample at or before the start of the half-second window.
    t0 = np.searchsorted(time, time[-1] - SETTLE_S + 1e-8, side="right") - 1
    tail = slice(max(t0, 0), None)
    speed = values("speed_m_s")[tail]
    spin = values("angular_speed_rad_s")[tail]
    released = np.all(~closed[tail] & ~left[tail] & ~right[tail])
    on_table = np.all(flags("table_contact")[tail])
    stationary = bool(
        time[-1] - time[0] >= SETTLE_S
        and speed.max() <= MAX_SETTLED_SPEED_M_S
        and spin.max() <= MAX_SETTLED_ANGULAR_SPEED_RAD_S
    )
    checks = {
        "lifted_in_bilateral_grip": bool(lifted.any()),
        "released_and_clear": bool(released and clearance >= RETREAT_CLEARANCE_M),
        "settled_on_table": bool(on_table and stationary),
        "within_target": bool(error_xy[-1] <= TARGET_TOLERANCE_M),
    }
    cube_y = values("cube_y")
    toward_target = np.sign(float(rows[-1]["target_y"]) - cube_y[0])
    model_lift = np.array(
        [r["phase"] == "lift" and r["source"] == "vjepa_cem" for r in rows]
    )
    model_transfer = np.array(
        [r["phase"] == "transfer" and r["source"] == "vjepa_cem" for r in rows]
    )
    dy = np.diff(cube_y, prepend=cube_y[0])

    return {
        "success": all(checks.values()),
        "checks": checks,
        "source_xy_m": [float(rows[0]["cube_x"]), float(rows[0]["cube_y"])],
        "target_xy_m": [float(rows[-1]["target_x"]), float(rows[-1]["target_y"])],
        "final_xy_m": [float(rows[-1]["cube_x"]), float(rows[-1]["cube_y"])],
        "final_error_xy_mm": [float(error_x[-1] * 1000), float(error_y[-1] * 1000)],
        "final_error_mm": float(error_xy[-1] * 1000),
        "peak_lift_while_held_mm": float(held_height * 1000),
        "peak_lift_during_visual_lift_mm": float(
            np.where(model_lift & bilateral, lift, 0).max() * 1000
        ),
        "signed_visual_transfer_toward_target_y_mm": float(
            toward_target * dy[model_transfer].sum() * 1000
        ),
        "final_tcp_clearance_mm": float(clearance * 1000),
        "settled_window_s": float(time[-1] - time[tail][0]),
        "max_settled_speed_mm_s": float(speed.max() * 1000),
        "max_settled_spin_rad_s": float(spin.max()),
        "duration_s": float(time[-1] - time[0]),
        "sample_count": len(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    print(json.dumps(assess(args.trace), indent=2))


if __name__ == "__main__":
    main()
