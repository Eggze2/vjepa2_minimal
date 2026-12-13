"""Run a registered visual MPC study and publish results after every decision."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path

import torch

from .controller import BUDGETS, VisualPlanner
from .protocol import Setup, load_manifest, sha256
from .run import run_trial
from .study_report import write_report


class MovieQueue:
    """Encode the previous trial on CPU during the next search."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.last = None

    def wait(self):
        if self.last is not None:
            self.last.result()

    def submit(self, encode):
        self.wait()
        self.last = self.pool.submit(encode)


@contextmanager
def exports():
    queue = MovieQueue()
    with queue.pool:
        yield queue
        queue.wait()


def update(root, manifest, completed, state, trial=None, decision=0):
    steps = sum(count for _, count in trial["schedule"]) if trial else 0
    status = dict(state=state, trial=trial["name"] if trial else None,
                  completed=completed, total=len(manifest["items"]), decision=decision, steps=steps,
                  updated_utc=datetime.now(timezone.utc).isoformat())
    temp = root / "status.tmp"
    temp.write_text(json.dumps(status, indent=2) + "\n")
    temp.replace(root / "status.json")
    write_report(root, manifest)


def run_study(root, manifest, selected=None):
    torch.set_num_threads(2)
    items = manifest["items"]
    pending = [trial for trial in items if not (root / "trials" / trial["name"] / "summary.json").exists()]
    completed = len(items) - len(pending)
    if selected:
        pending = [trial for trial in pending if trial["name"] == selected]
    if pending:
        planner = VisualPlanner(search=BUDGETS["paper"])
        print("GPU", torch.cuda.get_device_name(), "manifest", sha256(root / "manifest.json"), flush=True)
    with exports() as movies:
        for trial in pending:
            setup = Setup(**trial["setup"])
            output = root / "trials" / trial["name"]
            if output.exists():
                # Keep partial traces from an interrupted attempt separate from scored runs.
                archive = root / "interrupted" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                archive.mkdir(parents=True)
                output.rename(archive / trial["name"])

            def progress(index):
                update(root, manifest, completed, "running", trial, index)

            progress(0)
            run_trial(planner, trial["task"], setup.name, settings=setup.scene_args(),
                      goals=root / "references" / setup.name, output=output, seed=trial["seed"],
                      reach_goal=setup.reach_xyz, progress=progress, movie_pool=movies)
            completed += 1
        update(root, manifest, completed, "exporting")
    update(root, manifest, completed, "complete" if completed == len(items) else "partial")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trial", help="Run one registered trial, e.g. 01-box-grasp")
    mode.add_argument("--report", action="store_true", help="Refresh local reports without running the model")
    args = parser.parse_args()
    manifest = load_manifest(args.root)
    if args.report:
        write_report(args.root, manifest)
    else:
        if args.trial and args.trial not in {item["name"] for item in manifest["items"]}:
            parser.error(f"Unknown trial {args.trial!r}. See {args.root / 'manifest.json'}.")
        run_study(args.root, manifest, args.trial)


if __name__ == "__main__":
    main()
