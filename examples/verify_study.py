"""Audit a frozen Franka study offline, including any completed subset.

This verifies logged energies and CEM reduction without rerunning the neural
network. Paired action differences are measured, not assumed to be zero.
"""

import argparse
from collections import Counter, defaultdict
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
from PIL import Image

from franka_demo.evaluate import assess
from franka_demo.protocol import Setup, load_manifest, sha256
from franka_demo.robot import HIGH, LOW, STEP_SECONDS


CONTROL = [0, 1, 2, 6]
MOMENTUM = np.array([.25, .25, .25, .15])
EPS = 1e-6
FPS = 20


def check(condition, message):
    if not condition:
        raise ValueError(message)


class ReportLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("href", "src"):
                url = urlsplit(value)
                if url.path and not url.scheme:
                    self.files.add(unquote(url.path))


def validate_actions(actions, state, max_step):
    check(np.isfinite(actions).all(), "Nonfinite action")
    check((actions[:, 3:6] == 0).all(), "Rotation command")
    check(np.abs(actions[:, :3]).max() <= max_step + EPS, "Translation exceeds step limit")
    check(np.abs(actions[:, 6]).max() <= .75 + EPS, "Gripper delta exceeds limit")
    targets = state[CONTROL] + actions[:, CONTROL]
    check((targets >= LOW - EPS).all() and (targets <= HIGH + EPS).all(), "Workspace or gripper limit")


def verify_cem(decision, search):
    """Bound the selected mean under all possible tie breaks at the elite cutoff."""
    n, k = search["samples"], search["elites"]
    state = np.array(decision["state"])
    check(state.shape == (7,) and np.isfinite(state).all(), "Hand state")
    check(len(decision["rounds"]) == search["rounds"], "CEM round count")
    bounds = np.zeros((2, 4))
    ties = 0
    for record in decision["rounds"]:
        samples = np.array(record["actions"])
        energies = np.array(record["energies"])
        check(samples.shape == (n, 7), "CEM candidate shape")
        check(energies.shape == (n,) and np.isfinite(energies).all() and energies.min() >= 0,
              "Invalid candidate energies")
        validate_actions(samples, state, search["max_step"])
        cutoff = np.partition(energies, k - 1)[k - 1]
        lower = samples[energies < cutoff][:, CONTROL]
        equal = np.sort(samples[energies == cutoff][:, CONTROL], axis=0)
        slots = k - len(lower)
        ties += int(len(equal) > slots)
        extremes = np.stack((equal[:slots].sum(0), equal[-slots:].sum(0)))
        elites = (lower.sum(0) + extremes) / k
        bounds = MOMENTUM * bounds + (1 - MOMENTUM) * elites

    chosen = np.asarray(decision["action"])
    check(chosen.shape == (7,), "Selected action shape")
    validate_actions(chosen[None], state, search["max_step"])
    check(np.isfinite(decision["mean_energy"]) and decision["mean_energy"] >= 0, "Invalid final energy")
    check(abs(chosen[6]) >= .25 or chosen[6] == 0, "Gripper deadband")
    # Include zero if the possible mean interval intersects the gripper deadband.
    if bounds[0, 3] < .25 + EPS and bounds[1, 3] > -.25 - EPS:
        bounds[0, 3] = min(bounds[0, 3], 0)
        bounds[1, 3] = max(bounds[1, 3], 0)
    check(((chosen[CONTROL] >= bounds[0] - EPS) & (chosen[CONTROL] <= bounds[1] + EPS)).all(),
          "Action is inconsistent with the logged CEM elite means")
    expected = np.clip(state[6] + chosen[6], 0, 1)
    check(abs(expected - decision["target_closedness"]) <= EPS, "Gripper target")
    return ties


def verify_frames(folder, item, setup, references, count):
    names = {f"obs-{i:02}.png" for i in range(1, count + 1)}
    check({f.name for f in folder.glob("obs-*.png")} == names, "Observation sequence")
    for filename in names | {"final.png"}:
        with Image.open(folder / filename) as image:
            check(image.mode == "RGB" and image.size == (256, 256), filename)
            image.verify()
    check(len(list(folder.glob("goal-*.png"))) == len(item["schedule"]), "Goal count")
    for i, (goal, _) in enumerate(item["schedule"], 1):
        digest = references[f"{setup.name}/{goal}.png"]
        check(sha256(folder / f"goal-{i}.png") == digest, f"Reference mismatch for {goal}")


def verify_video(folder, summary, trace_length):
    path = folder / "video_audit.json"
    if not path.exists():
        return False
    audit = json.loads(path.read_text())
    expected = {"simulation": trace_length, "wall_clock": int(np.ceil(summary["wall_seconds"] * FPS)) + 1}
    for clock, frames in expected.items():
        data = audit[clock]
        name = clock.replace("_", "-") + ".mp4"
        check(data["video"] == name and sha256(folder / name) == data["sha256"], f"Checksum for {name}")
        check(data["fps"] == FPS and data["frames"] == frames, f"Frame count for {name}")
        check(0 <= data["max_pts_error_s"] <= 1e-5, f"Presentation timestamps for {name}")
    return True


def verify_trial(folder, item, manifest):
    summary = json.loads((folder / "summary.json").read_text())
    setup = Setup(**item["setup"])
    for key in ("task", "schedule", "seed"):
        check(summary[key] == item[key], f"Registered {key}")
    check(summary["settings"] == setup.scene_args() and summary["case"] == setup.name, "Scene parameters")
    check(summary["policy"] == "visual" and summary["search"] == manifest["search"], "Search settings")
    schedule = [goal for goal, n in item["schedule"] for _ in range(n)]
    count = len(schedule)
    check(summary["decisions"] == count, "Decision count")
    verify_frames(folder, item, setup, manifest["references"], count)
    trace_path = folder / "trace.csv"
    score = assess(trace_path, item["task"], setup.reach_xyz)
    check(score == summary["evaluation"], "Recomputed score differs from summary")
    with trace_path.open(newline="") as stream:
        trace = list(csv.DictReader(stream))
    stride = round(STEP_SECONDS * FPS)
    check(len(trace) == 1 + (count + 1) * stride, "Trace frame count")
    times = np.array([float(row["time_s"]) for row in trace])
    check(np.allclose(times, np.arange(len(trace)) / FPS, atol=EPS, rtol=0), "Simulation clock")
    check(np.all(np.diff([float(row["wall_s"]) for row in trace]) >= 0), "Wall clock")
    check(abs(score["duration_s"] - summary["simulation_seconds"]) <= EPS and
          abs(score["wall_duration_s"] - summary["wall_seconds"]) <= EPS, "Summary timing")
    prefix = []
    tied_rounds = 0
    with (folder / "actions.jsonl").open() as stream:
        for i, (goal, line) in enumerate(zip(schedule, stream, strict=True), 1):
            step = json.loads(line)
            check((step["index"], step["goal"], step["source"]) == (i, goal, "vjepa_cem"), f"Step {i} identity")
            before = trace[(i - 1) * stride]
            measured = [float(before[f"tcp_{a}"]) for a in "xyz"]
            check(np.allclose(step["state"][:3], measured, atol=EPS, rtol=0), f"Step {i} TCP state")
            segment = trace[(i - 1) * stride + 1:i * stride + 1]
            check(all(int(row["action_index"]) == i and
                      abs(float(row["target_closedness"]) - step["target_closedness"]) <= EPS
                      for row in segment), f"Step {i} actuator trace")
            tied_rounds += verify_cem(step, summary["search"])
            if i <= 4 and item["task"] in ("grasp", "pick-place"):
                prefix.append((np.array(step["state"]), np.array(step["rounds"][0]["actions"]),
                               np.array(step["action"]), sha256(folder / f"obs-{i:02}.png")))
    video = verify_video(folder, summary, len(trace))
    rounds = count * summary["search"]["rounds"]
    counts = dict(trials=1, successes=int(score["success"]), decisions=count, observations=count,
                  goal_images=len(item["schedule"]), trace_frames=len(trace), rounds=rounds,
                  candidates=rounds * summary["search"]["samples"], tied_elite_rounds=tied_rounds,
                  videos=2 * int(video))
    return counts, prefix


def compare_pair(case, pair):
    """Report each of the four shared grasp steps even if earlier actions diverge."""
    steps = []
    for i, (a, b) in enumerate(zip(pair["grasp"], pair["pick-place"], strict=True), 1):
        delta = b[2] - a[2]
        steps.append(dict(step=i, same_observation=a[3] == b[3], same_state=np.array_equal(a[0], b[0]),
                          same_first_round=np.array_equal(a[1], b[1]),
                          max_candidate_delta=np.abs(b[1] - a[1]).max().tolist(),
                          same_action=np.array_equal(a[2], b[2]), action_delta=delta.tolist(),
                          translation_delta_mm=(delta[:3] * 1000).tolist()))
    return dict(case=case, same_initial_candidates=steps[0]["same_first_round"],
                same_four_actions=all(s["same_action"] for s in steps), steps=steps)


def verify(root):
    manifest = load_manifest(root)
    counts = Counter(trials=0, successes=0, decisions=0, observations=0, goal_images=0,
                     trace_frames=0, rounds=0, candidates=0, tied_elite_rounds=0, videos=0)
    paired = defaultdict(dict)
    unscored, pending_videos, errors = [], [], {}
    for item in manifest["items"]:
        name = item["name"]
        folder = root / "trials" / name
        if not (folder / "summary.json").exists():
            unscored.append(name)
            continue
        try:
            stats, prefix = verify_trial(folder, item, manifest)
        except (ValueError, KeyError, OSError, TypeError) as error:
            errors[name] = str(error)
            continue
        counts.update(stats)
        if not stats["videos"]:
            pending_videos.append(name)
        if prefix:
            paired[Setup(**item["setup"]).name][item["task"]] = prefix
    pairs = [compare_pair(case, pair) for case, pair in paired.items() if len(pair) == 2]
    counts.update(pairs=len(pairs), matched_initial_candidates=sum(p["same_initial_candidates"] for p in pairs),
                  matched_four_actions=sum(p["same_four_actions"] for p in pairs))
    links = ReportLinks()
    links.feed((root / "index.html").read_text())
    missing = sorted(file for file in links.files if not (root / file).is_file())
    return dict(verified=not errors and not missing, registered=len(manifest["items"]),
                scope="Completed trial data and available audits. Unscored trials and pending videos are excluded.",
                energy_check="Nonnegative finite L1 values and CEM reduction. No model re-inference.",
                paired_delta="Pick-place minus grasp, XYZ in metres, Euler radians, then gripper closedness.",
                manifest_sha256=sha256(root / "manifest.json"), references=len(manifest["references"]),
                counts=dict(counts), links_checked=len(links.files), missing_links=missing, errors=errors,
                unscored=unscored, pending_videos=pending_videos, pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/study"))
    args = parser.parse_args()
    result = verify(args.root)
    (args.root / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["counts"]))
    print(f'{len(result["unscored"])} unscored trials, {len(result["pending_videos"])} pending movie pairs')
    if not result["verified"]:
        raise SystemExit(f'Study audit failed. Inspect {args.root / "verification.json"}')


if __name__ == "__main__":
    main()
