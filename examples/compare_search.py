"""Compare CEM settings from the same observation, then replay each selected action offline."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from franka_demo.controller import BUDGETS, VisualPlanner
from franka_demo.goals import load_goal
from franka_demo.physics import Scene
from franka_demo.protocol import load_manifest, Setup
from franka_demo.robot import command, STEP_SECONDS
from vjepa2.planning import goal_energy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/study"))
    args = parser.parse_args()
    root = args.study
    item = next(i for i in load_manifest(root)["items"] if i["name"] == "01-cube-grasp")
    setup = Setup(**item["setup"])
    out = root / "search"
    out.mkdir()
    torch.set_num_threads(2)
    planner = VisualPlanner()
    goal = planner.encode_goal(load_goal(root / "references" / setup.name, "grasp"))
    seed = 74111
    results = []
    settings = {"quick-50mm": replace(BUDGETS["quick"], max_step=.05), **BUDGETS}
    for name, cfg in settings.items():
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        planner.search = cfg
        with closing(Scene(**setup.scene_args())) as scene:
            rgb, state = scene.rgb(), scene.state()
            Image.fromarray(rgb).save(out / f"{name}-initial.png")
            decision = planner.choose(rgb, state, goal)
            (out / f"{name}-candidates.json").write_text(json.dumps(decision.pop("rounds")))
            xyz, closedness = command(state, np.asarray(decision["action"]))
            scene.move(xyz, closedness, STEP_SECONDS, lambda _: None)
            after = scene.rgb()
            Image.fromarray(after).save(out / f"{name}-outcome.png")
            actual = planner.model.encode(after)
            row = dict(name=name, seed=seed, search=asdict(cfg), **decision,
                       observed_l1=goal_energy(actual.float(), goal.float()).item(),
                       before=state.tolist(), after=scene.state().tolist(),
                       peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20)
            results.append(row)
            print(name, row["mean_energy"], row["observed_l1"], row["plan_seconds"], flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
