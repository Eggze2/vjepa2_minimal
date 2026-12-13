"""One continuous dynamic pick-and-place trial with signed visual CEM lift and carry."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from .controller import DEFAULT_WEIGHTS, VisualPlanner
from .evaluate import assess
from .physics import Scene, GRASP_Z
from .recording import Recorder


CAMERA_AZIMUTH = -45.0
LIFT_WAYPOINTS_Z = (0.08, 0.145)
MAX_DELTA = 0.045
WORKSPACE_Z = (0.023, 0.23)
WORKSPACE_Y = (-0.19, 0.19)
FORMAL_CASES = (
    ("A", (0.49, -0.09), (0.49, 0.09), 74101),
    ("B", (0.47, -0.07), (0.53, 0.07), 74102),
    ("C", (0.51, 0.075), (0.46, -0.085), 74103),
)


def measured(scene):
    return dict(
        time_s=scene.time,
        tcp_xyz_m=scene.tcp.tolist(),
        cube_xyz_m=scene.cube.tolist(),
        cube_bottom_z_m=scene.cube_bottom,
        finger_contacts=list(scene.finger_contacts),
    )


class Trial:
    def __init__(self, scene, planner, recorder, output, actions):
        self.s = scene
        self.planner = planner
        self.recorder = recorder
        self.out = output
        self.actions = actions
        self.index = 0
        self.notes = []

    def capture(self, phase, source, closed):
        s = self.s
        self.recorder.capture(
            s.time,
            s.view(768) if self.recorder.has_video else None,
            phase,
            source,
            s.cube,
            s.target_xy,
            s.tcp,
            cmd_closed=closed,
            left_contact=s.finger_contacts[0],
            right_contact=s.finger_contacts[1],
            cube_velocity=s.cube_velocity,
            cube_angular_velocity=s.cube_angular_velocity,
            gripper_width_m=s.gripper_width,
            table_contact=s.table_contact,
            cube_bottom_z_m=s.cube_bottom,
            action_index=self.index,
        )

    def act(
        self,
        phase,
        source,
        closed,
        duration,
        destination=None,
        *,
        proposal=None,
        reason="",
    ):
        self.index += 1
        s = self.s
        record = dict(
            index=self.index,
            phase=phase,
            source=source,
            closed=closed,
            destination_xyz_m=None if destination is None else list(destination),
            duration_s=duration,
            before=measured(s),
            reason=reason,
        )
        if proposal is not None:
            record["cem"] = proposal
        callback = lambda _: self.capture(phase, source, closed)
        if duration:
            if destination is None:
                s.hold(closed, duration, callback)
            else:
                s.move(destination, closed, duration, callback)
        record["after"] = measured(s)
        self.actions.write(json.dumps(record) + "\n")
        self.actions.flush()
        if proposal:
            print(
                f"{phase} {proposal['axis']} {proposal['delta_m']:+.3f}m {reason} TCP {s.tcp.round(3)}",
                flush=True,
            )

    def target_photo(self, name, tcp, cube):
        rgb = self.s.goal_rgb(tcp, True, cube)
        Image.fromarray(rgb).save(self.out / (name + ".png"))
        return self.planner.encode_goal(rgb)

    def visual_axis(
        self, phase, axis, target_value, goal, goal_name, tolerance, budget
    ):
        s = self.s
        bound = WORKSPACE_Z if axis == 2 else WORKSPACE_Y
        consecutive_no_progress = 0
        for iteration in range(budget):
            before = s.tcp.copy()
            old_error = abs(target_value - before[axis])
            if old_error <= tolerance:
                return "within_tolerance"
            rgb = s.rgb()
            Image.fromarray(rgb).save(self.out / f"obs-{self.index + 1:02d}.png")
            plan = self.planner.choose(rgb, s.state(), goal, axis, MAX_DELTA)
            plan.update(goal_image=goal_name + ".png", iteration=iteration + 1)
            dest = before.copy()
            dest[axis] = np.clip(before[axis] + plan["delta_m"], *bound)
            if abs(dest[axis] - before[axis]) < 0.001:
                self.act(
                    phase,
                    "vjepa_cem",
                    True,
                    0.0,
                    proposal=plan,
                    reason="rejected_submillimetre_or_workspace",
                )
                consecutive_no_progress += 1
            else:
                self.act(
                    phase,
                    "vjepa_cem",
                    True,
                    0.65,
                    dest,
                    proposal=plan,
                    reason="signed_CEM_command",
                )
                if not all(s.finger_contacts):
                    return "lost_bilateral_grip"
                new_error = abs(target_value - s.tcp[axis])
                if new_error <= tolerance:
                    return "within_tolerance"
                consecutive_no_progress = (
                    consecutive_no_progress + 1 if new_error > old_error - 0.002 else 0
                )
            if consecutive_no_progress == 2:
                return "two_no_progress"
        return "step_budget"

    def execute(self):
        s = self.s
        self.capture("initial", "hold", False)
        Image.fromarray(s.rgb()).save(self.out / "start.png")
        source = s.source_xy
        # Known source/target geometry defines task photos and the millimetre-scale pickup.
        lift_targets = []
        for i, z in enumerate(LIFT_WAYPOINTS_Z):
            name = f"lift-goal-{i + 1}"
            goal = self.target_photo(name, np.r_[source, z], np.r_[source, z - 0.0043])
            lift_targets.append((z, name, goal))
        self.act("approach", "geometry", False, 0.9, np.r_[source, 0.14])
        self.act("descend", "geometry", False, 1.0, np.r_[source, GRASP_Z])
        self.act("grasp", "gripper", True, 0.8)
        if not all(s.finger_contacts):
            return "grasp_failed"
        for z, name, goal in lift_targets:
            stop = self.visual_axis("lift", 2, z, goal, name, 0.014, 6)
            self.notes.append(dict(phase="lift", goal=name, stop=stop))
            if stop != "within_tolerance":
                return "visual_lift_" + stop
        if not all(s.finger_contacts) or s.cube_bottom < 0.05:
            return "lift_clearance_failed"

        # Two image subgoals split the dominant Y displacement in half. The image
        # stays at the source X; the separately attributed XY correction follows.
        tcp0, cube0 = s.tcp.copy(), s.cube.copy()
        goal_y = s.target_xy[1] + (tcp0[1] - cube0[1])
        for i, y in enumerate(((tcp0[1] + goal_y) * 0.5, goal_y)):
            tcp, cube = tcp0.copy(), cube0.copy()
            tcp[1] = y
            cube[1] += y - tcp0[1]
            name = f"transfer-goal-{i + 1}"
            goal = self.target_photo(name, tcp, cube)
            stop = self.visual_axis("transfer", 1, y, goal, name, 0.018, 6)
            self.notes.append(dict(phase="transfer", goal=name, stop=stop))
            if stop == "lost_bilateral_grip":
                return "lost_block_during_transfer"
            if stop != "within_tolerance":
                break
        # Use the known placement center and current offset from grasp to block.
        adjustment = s.target_xy - s.cube[:2]
        aligned = s.tcp.copy()
        aligned[:2] += adjustment
        self.act(
            "transfer", "geometry", True, 0.95, aligned, reason="remaining_XY_alignment"
        )
        self.act("place", "geometry", True, 0.95, np.r_[aligned[:2], GRASP_Z + 0.002])
        self.act("release", "gripper", False, 0.6)
        self.act("retreat", "geometry", False, 1.0, np.r_[aligned[:2], 0.16])
        self.act("settle", "hold", False, 0.65)
        return "completed"


def run_trial(planner, source, target, seed, out, *, video=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    scene = Scene(source, target, camera_azimuth=CAMERA_AZIMUTH)
    try:
        with (
            (out / "actions.jsonl").open("w") as actions,
            Recorder(
                out / "pick-place.mp4" if video else None,
                trace_path=out / "trace.csv",
                fps=20,
            ) as recorder,
        ):
            trial = Trial(scene, planner, recorder, out, actions)
            outcome = trial.execute()
            Image.fromarray(scene.rgb()).save(out / "final.png")
        report = dict(
            outcome=outcome,
            mujoco_version=version("mujoco"),
            seed=seed,
            source_xy_m=list(source),
            target_xy_m=list(target),
            stage_stops=trial.notes,
            action_count=trial.index,
            model=f"Frozen V-JEPA 2-AC, {planner.model.encoder.embed_dim}-dimensional visual features",
            checkpoint=str(planner.model.weights_path),
            crop_size=planner.model.crop_size,
            precision=str(planner.model.dtype),
            planner=dict(
                cem="vjepa2.planning.cross_entropy_method",
                cost="normalized terminal patch L1",
                horizon=1,
                candidates=planner.samples,
                elites=planner.elites,
                rounds=planner.rounds,
                max_absolute_delta_m=MAX_DELTA,
                camera_azimuth_deg=CAMERA_AZIMUTH,
                axes={"lift": "z", "transfer": "y"},
                goal_imaging="rendered in independent static MjData",
            ),
            geometry="Known cube starting XY, 2 vertical and 2 horizontal stage photos, exact XY alignment, place/retreat via servo IK. Bilateral contact gates lift and transport.",
            simulation_seconds=scene.time,
            wall_seconds=time.perf_counter() - start,
            peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            evaluation=assess(out / "trace.csv"),
        )
        e = report["evaluation"]
        dy = abs(target[1] - source[1]) * 1000.0
        report["required_y_displacement_mm"] = dy
        report["signed_visual_y_fraction"] = (
            e["signed_visual_transfer_toward_target_y_mm"] / dy if dy > 1e-6 else None
        )
        (out / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(out.name, outcome, e, flush=True)
        return report
    finally:
        scene.close()


def main(default_output=Path("runs/franka")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=float, nargs=2, default=FORMAL_CASES[0][1])
    parser.add_argument("--target", type=float, nargs=2, default=FORMAL_CASES[0][2])
    parser.add_argument("--seed", type=int, default=FORMAL_CASES[0][3])
    parser.add_argument(
        "--out", type=Path, default=default_output
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--suite", action="store_true", help="Run A, B and C; --video records A."
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    planner = VisualPlanner(args.weights)
    if args.suite:
        for i, (name, source, target, seed) in enumerate(FORMAL_CASES):
            run_trial(
                planner,
                source,
                target,
                seed,
                args.out / name,
                video=args.video and i == 0,
            )
    else:
        run_trial(
            planner, args.source, args.target, args.seed, args.out, video=args.video
        )


if __name__ == "__main__":
    main()
