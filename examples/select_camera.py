"""Choose one policy camera on held-out reaches, independently of object manipulation."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch

from franka_demo.controller import VisualPlanner, BUDGETS
from franka_demo.evaluate import assess
from franka_demo.physics import Scene, START_XYZ
from franka_demo.recording import Recorder
from franka_demo.run import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/study/camera"))
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(2)
    planner = VisualPlanner(search=BUDGETS["quick"])
    # The same three target displacements, scene and random draws across cameras.
    angles = [-30, -45, -65]
    results = []
    for angle in angles:
        for axis, delta in zip("xyz", -.09 * np.eye(3)):
            target = START_XYZ + delta
            trial = args.out / f"az{angle}-{axis}"
            trial.mkdir()
            kwargs = dict(camera_azimuth=angle, gripper="robotiq")
            with closing(Scene(**kwargs)) as demo:
                demo.move(target, 0, 1.4)
                demo.hold(0, .4)
                assert np.linalg.norm(demo.tcp - target) < .001
                Image.fromarray(demo.rgb()).save(trial / "reach.png")
            torch.manual_seed(74109)
            trace = trial / "trace.csv"
            with closing(Scene(**kwargs)) as scene, Recorder(None, trace_path=trace) as rec:
                with (trial / "actions.jsonl").open("w") as stream:
                    execute(scene, planner, "reach", trial, trial, rec, stream)
                Image.fromarray(scene.rgb()).save(trial / "final.png")
            score = assess(trace, "reach", target.tolist())
            results.append(dict(angle=angle, axis=axis, **score))
            print(angle, axis, score["final_error_mm"], flush=True)
    errors = {a: mean(r["final_error_mm"] for r in results if r["angle"] == a) for a in angles}
    report = dict(azimuth=min(errors, key=errors.get), mean_xyz_error_mm=errors,
                  seed=74109, budget="quick", trials=results)
    (args.out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(errors)


if __name__ == "__main__":
    main()
