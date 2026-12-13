import csv
import json

import pytest

from franka_demo.study_report import write_report


def plan(root):
    items = [
        dict(task=task, setup={"kind": kind}, seed=100 + i, name=f"{i:02}-{kind}-{task}",
             schedule=[[task, 4 if task == "reach" else 8]])
        for i, (task, kind) in enumerate([("reach", "box"), ("reach", "cup"), ("grasp", "box")])
    ]
    manifest = dict(items=items, search=dict(samples=800, rounds=10, elites=10),
                    planning_horizon=1, score="full patch L1")
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def completed(root, item, score):
    path = root / "trials" / item["name"]
    path.mkdir(parents=True)
    summary = dict(decisions=item["schedule"][0][1], planning_seconds=400, wall_seconds=412,
                   simulation_seconds=3.25, evaluation=score)
    (path / "summary.json").write_text(json.dumps(summary))
    return path


def test_pending_running_and_partial_traces_are_not_scored(tmp_path):
    manifest = plan(tmp_path)
    pending = write_report(tmp_path, manifest)
    assert pending["totals"]["success_rate"] is None
    assert pending["totals"]["pending"] == 3
    assert pending["groups"][0]["total"] == 2 and pending["groups"][0]["object"] == "all"
    first, second, _ = manifest["items"]
    current = dict(state="running", trial=first["name"], decision=3, steps=4, completed=0, total=3)
    (tmp_path / "status.json").write_text(json.dumps(current))
    partial = tmp_path / "trials" / second["name"]
    partial.mkdir(parents=True)
    (partial / "actions.jsonl").write_text("unfinished")
    data = write_report(tmp_path, manifest)
    assert [t["state"] for t in data["trials"]] == ["running", "unscored", "pending"]
    assert data["totals"]["decisions"] == 3
    assert data["totals"]["completed"] == data["totals"]["failed"] == 0
    assert "3 / 4 decisions" in (tmp_path / "index.html").read_text()


def test_reach_signs_rates_links_and_deferred_video(tmp_path):
    manifest = plan(tmp_path)
    first, second, _ = manifest["items"]
    score = dict(initial_error_mm=50, min_error_mm=0, final_error_mm=10,
                 success=True, target_tcp_xyz_m=[.4, .1, .2], final_tcp_xyz_m=[.394, .108, .2],
                 checks={"tcp_within_target": True})
    path = completed(tmp_path, first, score)
    completed(tmp_path, second, score | dict(final_error_mm=30, final_tcp_xyz_m=[.4, .1, .17],
                                            success=False, checks={"tcp_within_target": False}))
    for f in ("simulation.mp4", "trace.csv", "actions.jsonl", "goal-1.png", "obs-01.png", "final.png"):
        (path / f).touch()
    data = write_report(tmp_path, manifest)
    assert data["groups"][0]["mean_final_error_mm"] == 20
    assert data["groups"][0]["success_rate"] == .5
    assert data["totals"]["videos_ready"] == 0
    page = (tmp_path / "index.html").read_text()
    assert "simulation.mp4" not in page
    assert 'href="trials/00-box-reach/goal-1.png"' in page
    assert data["trials"][0]["dx_mm"] == pytest.approx(-6)
    assert data["trials"][0]["dy_mm"] == pytest.approx(8)
    assert data["trials"][1]["dz_mm"] == pytest.approx(-30)
    assert data["trials"][1]["failed_checks"] == "tcp_within_target"
    (path / "wall-clock.mp4").touch()
    (path / "video_audit.json").write_text("{}")
    write_report(tmp_path, manifest)
    assert json.loads((tmp_path / "results.json").read_text())["totals"]["videos_ready"] == 1
    assert 'href="trials/00-box-reach/wall-clock.mp4"' in (tmp_path / "index.html").read_text()
    with (tmp_path / "results.csv").open() as stream:
        assert [row["success"] for row in csv.DictReader(stream)] == ["True", "False", ""]


def test_grasp_inspection_reports_contact_checks_and_two_checkpoints(tmp_path):
    manifest = plan(tmp_path)
    score = dict(success=False, initial_error_mm=60, min_error_mm=3, final_error_mm=5,
                 final_error_xy_mm=[-4, 3], ever_bilateral_grip=False,
                 checks={"stable_relative_position": True, "sustained_bilateral_contact": False},
                 step_4=dict(success=False, tcp_to_initial_object_xy_mm=34, tcp_z_mm=123),
                 final=dict(tcp_z_mm=55, gripper_width_mm=2, relative_drift_mm=1))
    completed(tmp_path, manifest["items"][-1], score)
    result = write_report(tmp_path, manifest)
    assert result["totals"]["failed"] == 1
    attempt = result["trials"][-1]
    assert attempt["dz_mm"] is None and attempt["step_4_z_mm"] == 123
    assert attempt["final_tcp_z_mm"] == 55 and attempt["mean_plan_s"] == 50
    html = (tmp_path / "index.html").read_text()
    assert "No sample recorded simultaneous contact at both fingers" in html
    assert "Step 4" in html and "34.0 mm" in html
