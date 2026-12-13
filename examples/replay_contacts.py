"""Replay completed Franka trials on CPU and inspect contacts at every physics step.

The supplementary 500 Hz measurements leave the registered 20 Hz scores intact.
"""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from franka_demo.evaluate import DISTANCE_EPS_M, MAX_GRASP_DRIFT_M, SETTLE_S
from franka_demo.physics import Scene
from franka_demo.protocol import Setup
from franka_demo.robot import STEP_SECONDS, command


CONTACTS = ("left", "right", "table")


class ReplayScene(Scene):
    """Observe integration steps without changing the state used by the next step."""

    interval = None  # Exclude initial positioning and any restoration of the carry pose.

    def start_recording(self):
        self.rows = []
        self.scratch = mj.MjData(self.model)
        self.table = self.model.geom("table").id
        self.interval = 0
        self.record()

    def step(self):
        super().step()
        if self.interval is not None:
            self.record()

    def record(self):
        model, state = self.model, self.scratch
        mj.mj_copyData(state, model, self.data)
        mj.mj_forward(model, state)

        # Keep geometric contact and positive normal force as separate measurements.
        left, right = self.hand.fingers
        pad = {left: "left", right: "right"}
        loads = {name: [] for name in CONTACTS}
        wrench = np.empty(6)
        for i, contact in enumerate(state.contact):
            first, second = model.geom_bodyid[contact.geom]
            if contact.dist > 0 or self._cube_body not in (first, second):
                continue
            other = second if first == self._cube_body else first
            name = "table" if self.table in contact.geom else pad.get(other)
            if name:
                mj.mj_contactForce(model, state, i, wrench)
                loads[name].append(wrench[0])

        row = dict(time_s=round(len(self.rows) * model.opt.timestep, 9), interval=self.interval)
        for name, pos in (("tcp", state.site_xpos[self._site]), ("object", state.xpos[self._cube_body])):
            for axis, value in zip("xyz", pos):
                row[f"{name}_{axis}_mm"] = float(value) * 1000
        row["width_mm"] = self.hand.width(state) * 1000
        row.update({name: int(bool(values)) for name, values in loads.items()})
        row.update({f"{name}_normal_N": float(sum(values)) for name, values in loads.items()})
        self.rows.append(row)


def check_trace(frames, trace):
    """Match the original sampled contact flags, poses, aperture and duration."""
    errors = []
    for row, frame in zip(frames, trace, strict=True):
        if abs(row["time_s"] - float(frame["time_s"])) >= 1e-6:
            raise ValueError(f"Trace clock differs at {row['time_s']} s")
        for field in CONTACTS:
            if row[field] != int(frame[f"{field}_contact"]):
                raise ValueError(f"{field} contact differs at {row['time_s']} s")
        for src, dst in (("tcp", "tcp"), ("cube", "object")):
            for axis in "xyz":
                errors.append(abs(row[f"{dst}_{axis}_mm"] - 1000 * float(frame[f"{src}_{axis}"])))
        errors.append(abs(row["width_mm"] - 1000 * float(frame["gripper_width_m"])))
    if max(errors) >= 1e-6:
        raise ValueError("Replayed positions or gripper width differ from the trace")
    return max(errors)


def final_window(rows, dt):
    """Include both endpoints of the final half-second, 251 samples at 500 Hz."""
    window = rows[-(1 + round(SETTLE_S / dt)):]
    relative = np.array([[r[f"tcp_{a}_mm"] - r[f"object_{a}_mm"] for a in "xyz"] for r in window])
    drift = np.linalg.norm(relative[:, None] - relative[None, :], axis=2).max()
    return dict(
        samples=len(window),
        bilateral_samples=sum(r["left"] and r["right"] for r in window),
        both_normal_forces_positive_samples=sum(
            r["left_normal_N"] > 0 and r["right_normal_N"] > 0 for r in window
        ),
        supported_samples=sum(r["table_normal_N"] > 0 for r in window),
        max_relative_drift_mm=float(drift),
        mean_normal_load_N={
            name: float(np.mean([r[f"{name}_normal_N"] for r in window])) for name in CONTACTS
        },
    )


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(root, item, output):
    name = item["name"]
    folder = root / "trials" / name
    setup = Setup(**item["setup"])
    with (folder / "trace.csv").open(newline="") as stream:
        trace = list(csv.DictReader(stream))
    if trace[-1]["phase"] != "settle":
        raise ValueError(f"{name} has no final settling interval")

    # Preserve the original 20 Hz forward passes performed by Scene.move.
    frames = []

    def on_frame(scene):
        frames.append(scene.rows[-1])

    with closing(ReplayScene(**setup.scene_args())) as scene:
        if item["task"] == "carry":
            scene.restore(np.load(root / "references" / setup.name / "held.npy"))
        scene.start_recording()
        on_frame(scene)
        with (folder / "actions.jsonl").open() as stream:
            for count, decision in enumerate(map(json.loads, stream), 1):
                scene.interval = decision["index"]
                state = np.array(decision["state"], dtype=np.float32)
                if not np.array_equal(state, scene.state()):
                    raise ValueError(f"{name} hand state differs before step {scene.interval}")
                xyz, closed = command(state, np.asarray(decision["action"]))
                scene.move(xyz, closed, STEP_SECONDS, on_frame)
        scene.interval = "settle"
        scene.hold(closed, STEP_SECONDS, on_frame)
        rows = scene.rows
        dt = scene.model.opt.timestep

    report = dict(
        name=name,
        replayed_actions=count,
        physics_hz=round(1 / dt),
        includes_settling=True,
        samples=len(rows),
        matched_20hz_samples=len(trace),
        max_position_or_aperture_error_mm=check_trace(frames, trace),
        first_bilateral_s=next((r["time_s"] for r in rows if r["left"] and r["right"]), None),
        no_table_contact_samples=sum(not r["table"] for r in rows),
        last_half_second=final_window(rows, dt),
    )
    write_csv(output / f"{name}.csv", rows)
    (output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def summary_row(item, success, report):
    window = report["last_half_second"]
    stable = None
    if item["task"] == "grasp":
        stable = (window["samples"] == window["bilateral_samples"]
                  and window["max_relative_drift_mm"] <= 1000 * (MAX_GRASP_DRIFT_M + DISTANCE_EPS_M))
    return dict(
        name=item["name"],
        registered_success=success,
        checked_20hz_samples=report["matched_20hz_samples"],
        max_replay_error_mm=report["max_position_or_aperture_error_mm"],
        first_bilateral_s=report["first_bilateral_s"],
        final_window_samples=window["samples"],
        two_contacts=window["bilateral_samples"],
        both_loaded=window["both_normal_forces_positive_samples"],
        table_loaded=window["supported_samples"],
        relative_drift_mm=window["max_relative_drift_mm"],
        contact_and_drift_500hz_for_grasp=stable,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    parser.add_argument("--output", type=Path, help="Defaults to <root>/replay-500hz")
    args = parser.parse_args()
    output = args.output or args.root / "replay-500hz"
    output.mkdir(exist_ok=True, parents=True)
    records = []
    for item in json.loads((args.root / "manifest.json").read_text())["items"]:
        path = args.root / "trials" / item["name"] / "summary.json"
        if path.exists():
            success = json.loads(path.read_text())["evaluation"]["success"]
            report = replay(args.root, item, output)
            records.append(summary_row(item, success, report))
    if records:
        write_csv(output / "summary.tmp", records)
        (output / "summary.tmp").replace(output / "summary.csv")
    print(f"Physics replay complete for {len(records)} scored trials.")


if __name__ == "__main__":
    main()
