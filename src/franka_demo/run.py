"""Evaluate image-conditioned Franka control in MuJoCo, one decision at a time."""

from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
import json
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from .evaluate import assess
from .goals import load_goal
from .physics import Scene
from .recording import Recorder
from .robot import STEP_SECONDS, command
from .tasks import SCHEDULES


def capture(recorder, scene, phase, source, closedness, index):
    """Only the observer logs privileged measurements. They never enter the policy."""
    left, right = scene.finger_contacts
    bottom, top = scene.object_bounds
    recorder.capture(
        scene.time, scene.view(768) if recorder.has_video else None,
        phase, source, scene.cube, scene.target_xy, scene.tcp,
        cmd_closed=closedness >= 0.5, left_contact=left, right_contact=right,
        cube_velocity=scene.cube_velocity, cube_angular_velocity=scene.cube_angular_velocity,
        gripper_width_m=scene.gripper_width, table_contact=scene.table_contact,
        cube_bottom_z_m=bottom, cube_top_z_m=top, target_closedness=closedness, action_index=index,
    )


def execute(scene, planner, task, goals, output, recorder, actions, progress=None):
    """A fixed budget determines image changes. No state-dependent stage switches."""
    index = 0
    closedness = 1.0 if task == "carry" else 0.0
    source = "vjepa_cem"
    capture(recorder, scene, "initial", "hold", closedness, index)
    planning = []
    for stage, (name, steps) in enumerate(SCHEDULES[task], 1):
        image = load_goal(goals, name)
        Image.fromarray(image).save(output / f"goal-{stage}.png")
        goal = planner.encode_goal(image)
        for _ in range(steps):
            index += 1
            start = perf_counter()
            rgb, state = scene.rgb(), scene.state()
            Image.fromarray(rgb).save(output / f"obs-{index:02}.png")
            decision = planner.choose(rgb, state, goal)
            xyz, closedness = command(state, np.asarray(decision["action"]))
            before = scene.time
            scene.move(xyz, closedness, STEP_SECONDS, lambda s: capture(
                recorder, s, f"goal_{stage}", source, closedness, index))
            elapsed = perf_counter() - start
            record = dict(index=index, goal=name, state=state.tolist(), source=source,
                          target_closedness=closedness, sim_start_s=before, sim_end_s=scene.time,
                          cycle_seconds=elapsed, **decision)
            actions.write(json.dumps(record, allow_nan=False) + "\n")
            actions.flush()
            planning.append(decision["plan_seconds"])
            if progress is not None:
                progress(index)
            print(f"{index:02} {name}  action {np.round(decision['action'], 3)}  "
                  f"plan {planning[-1]:.2f}s  cycle {elapsed:.2f}s", flush=True)

    # Keep the last actuator targets unchanged for the physical settling check.
    scene.hold(closedness, STEP_SECONDS, lambda s: capture(
        recorder, s, "settle", "hold", closedness, index))
    return planning


def run_trial(planner, task, case, *, settings, goals, output, seed,
              reach_goal, progress=None, movie_pool=None):
    """Run one closed loop. Goal positions are available only to the offline scorer."""
    output.mkdir(parents=True)
    print(output.name, flush=True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()

    movie = output / "simulation.mp4"
    trace = output / "trace.csv"
    with closing(Scene(**settings)) as scene:
        if task == "carry":
            scene.restore(np.load(goals / "held.npy"))
        with Recorder(movie, trace_path=trace, fps=20, movie_pool=movie_pool) as recorder, \
                (output / "actions.jsonl").open("w") as log:
            planning = execute(scene, planner, task, goals, output, recorder, log, progress)
        Image.fromarray(scene.rgb()).save(output / "final.png")

    report = dict(task=task, case=case, seed=seed, policy="visual", settings=settings,
                  mujoco_version=version("mujoco"), schedule=SCHEDULES[task],
                  initial_condition="held" if task == "carry" else "table",
                  decisions=len(planning), simulation_seconds=scene.time,
                  wall_seconds=recorder.last_wall_s, planning_seconds=sum(planning),
                  evaluation=assess(trace, task, reach_goal))
    report.update(search=asdict(planner.search), weights=planner.model.weights_path.name,
                  gpu=torch.cuda.get_device_name(), peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    score = report["evaluation"]
    print(output.name, "PASS" if score["success"] else "FAIL", f"{score['final_error_mm']:.2f} mm", flush=True)
    return report
