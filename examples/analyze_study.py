"""Classify observed physical outcomes after trials. No information is sent to the planner."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np


def observed_outcome(task, score):
    """Report one primary observation and keep the original checks alongside it."""
    if score["success"]:
        return "Passed all checks"
    checks = score["checks"]
    if task == "reach":
        if score["min_error_mm"] <= 20:
            return "Entered the 20 mm region but finished outside it"
        return "Never entered the 20 mm region"
    if task == "grasp":
        if not score["ever_finger_contact"]:
            return "No finger touched the object"
        if not score["ever_bilateral_grip"]:
            return "No simultaneous two-finger contact"
        if not checks["sustained_bilateral_contact"]:
            return "Two-finger contact did not last through the final window"
        return "Relative motion exceeded 5 mm" if not checks["stable_relative_position"] else "Invalid start"
    if task == "carry":
        if not score["initial_bilateral_grip"]:
            return "Initial grip missing"
        if not score["final_bilateral_grip"]:
            return "Started held and ended without two-finger contact"
        if not checks["final_lift_from_table"]:
            return "Ended below the required carrying height"
        return "Held at end but outside the destination"
    if not score["ever_bilateral_grip"]:
        return "No simultaneous two-finger contact"
    if not checks["lifted_in_bilateral_grip"]:
        return "Two-finger contact without a 50 mm lift"
    if not checks["within_target"]:
        return "Lifted but did not finish within 20 mm"
    if not checks["released_and_clear"]:
        return "Lifted and reached destination but failed release or clearance"
    return "Failed final settling check"


def trial_row(root, item):
    folder = root / "trials" / item["name"]
    data = json.loads((folder / "summary.json").read_text())
    score = data["evaluation"]
    with (folder / "trace.csv").open(newline="") as stream:
        trace = list(csv.DictReader(stream))
    contacts = np.array([[int(r["left_contact"]), int(r["right_contact"])] for r in trace])
    held = contacts.all(axis=1)
    first = np.flatnonzero(held)
    tcp, obj = (np.array([[float(r[f"{part}_{axis}"]) for axis in "xyz"] for r in trace])
                for part in ("tcp", "cube"))
    fourth = max(i for i, row in enumerate(trace) if row["action_index"] == "4" and row["phase"] != "settle")
    failed = [key for key, value in score["checks"].items() if not value]
    return dict(name=item["name"], task=item["task"], object=item["setup"]["kind"],
                success=score["success"], final_error_mm=score["final_error_mm"],
                observation=observed_outcome(item["task"], score), failed_checks=failed,
                first_bilateral_s=float(trace[first[0]]["time_s"]) if len(first) else None,
                held_end_step4=bool(held[fourth]), step4_tcp_z_mm=float(tcp[fourth, 2] * 1000),
                step4_xy_to_object_mm=float(np.linalg.norm(tcp[fourth, :2] - obj[fourth, :2]) * 1000),
                final_xy_to_object_mm=float(np.linalg.norm(tcp[-1, :2] - obj[-1, :2]) * 1000),
                min_tcp_height_mm=float(tcp[:, 2].min() * 1000), mean_plan_s=data["planning_seconds"] / data["decisions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    root = parser.parse_args().root
    plan = json.loads((root / "manifest.json").read_text())["items"]
    rows = [trial_row(root, item) for item in plan if (root / "trials" / item["name"] / "summary.json").is_file()]
    outcomes = Counter((r["task"], r["observation"]) for r in rows if not r["success"])
    text = ["# Franka study findings", "",
            f"{len(rows)} of {len(plan)} registered trials have scores. Pending trials are excluded.", "",
            "[Dashboard](index.html) · [Per-trial evidence](observations.json) · [Scores](results.csv)", "",
            "| Task | Object | Passed / scored | Mean final error | Mean planning |",
            "|---|---|---:|---:|---:|"]
    for task in ("reach", "grasp", "carry", "pick-place"):
        for kind in (("all",) if task == "reach" else ("box", "cup", "cube")):
            group = [r for r in rows if r["task"] == task and (kind == "all" or r["object"] == kind)]
            if group:
                passed = sum(r["success"] for r in group)
                text.append(f"| {task} | {kind} | {passed} / {len(group)} | "
                            f"{mean(r['final_error_mm'] for r in group):.2f} mm | "
                            f"{mean(r['mean_plan_s'] for r in group):.2f} s |")
    text += ["", "Reach uses 3D TCP error. Grasp uses horizontal TCP error relative to the initial object position. "
             "Carry and placement use final horizontal object error. Every physical check is reported separately.",
             "", "## Observed failure patterns", ""]
    for (task, finding), count in sorted(outcomes.items()):
        text.append(f"- {task} · {finding} ({count})")
    if not outcomes:
        text.append("No failures have been scored so far.")
    places = [r for r in rows if r["task"] == "pick-place"]
    if places:
        held = sum(r["held_end_step4"] for r in places)
        text += ["", f"At the scheduled switch to the transport image, {held}/{len(places)} placement trials "
                 "had contact on both sides. The controller does not observe this measurement."]
    text += ["", "## Limits on interpretation", "",
             "A single observed failure can violate several checks. The list assigns one primary observation "
             "to each failure. The JSON retains all unmet checks. Grasp and placement share their first goal "
             "and seed. Their initial movements are paired observations.",
             "", "This study tests one frozen checkpoint, viewpoint and simulator configuration. "
             "It cannot distinguish insufficient training from visual domain shift, prediction errors, "
             "the choice of goal distance, actuator behavior or limits of one-step planning on its own."]
    for name, result in (("observations.json", json.dumps(rows, indent=2, allow_nan=False)), ("findings.md", "\n".join(text))):
        temp = root / (name + ".tmp")
        temp.write_text(result + "\n")
        temp.replace(root / name)


if __name__ == "__main__":
    main()
