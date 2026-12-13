"""Scientific controls for the registered paper-budget evaluation."""

import json
from collections import Counter

import numpy as np
import pytest

from franka_demo.controller import BUDGETS
from franka_demo.protocol import trials, load_manifest, manifest
from franka_demo.robot import LOW, HIGH
from franka_demo.tasks import SCHEDULES


def test_preregistered_protocol():
    jobs = list(trials(-65))
    assert len(set((s.name, task) for s, task, _ in jobs)) == len(jobs) == 100
    cells = Counter((task, s.kind if task != "reach" else "all") for s, task, _ in jobs)
    assert len(cells) == 10 and set(cells.values()) == {10}
    assert SCHEDULES["grasp"] == (("grasp", 8),)
    assert SCHEDULES["pick-place"] == (("grasp", 4), ("carry", 10), ("place", 4))
    paired = {(s.name, task): seed for s, task, seed in jobs}
    for setup, task, seed in jobs:
        assert setup.camera == -65 and setup.gripper == "robotiq"
        assert paired[setup.name, "pick-place"] == seed == paired[setup.name, "grasp"]
        for xyz in (setup.start_xyz, setup.reach_xyz):
            assert np.all(LOW[:3] <= xyz) and np.all(xyz <= HIGH[:3])
    search = BUDGETS["paper"]
    assert (search.samples, search.rounds, search.elites, search.max_step) == (800, 10, 10, .075)


def test_reference_changes_invalidate_manifest(tmp_path):
    refs = tmp_path / "references"
    file = refs / "01-box" / "grasp.png"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"first")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest(-45, refs)))
    assert load_manifest(tmp_path)["items"][0]["setup"]["camera"] == -45
    file.write_bytes(b"second")
    with pytest.raises(ValueError, match="references"):
        load_manifest(tmp_path)


def test_one_trial_and_resume_use_the_same_manifest(tmp_path, monkeypatch):
    from franka_demo import study

    plan = manifest(-65, tmp_path / "references")
    plan["items"] = plan["items"][:2]
    (tmp_path / "manifest.json").write_text(json.dumps(plan))
    events = []
    monkeypatch.setattr(study.torch.cuda, "get_device_name", lambda: "CPU fixture")
    monkeypatch.setattr(study, "VisualPlanner", lambda search: search)
    monkeypatch.setattr(study, "write_report", lambda *args: None)

    def simulate(search, task, case, *, output, seed, progress, **kwargs):
        assert search == BUDGETS["paper"]
        events.append((case, task, seed))
        output.mkdir(parents=True)
        progress(sum(n for _, n in SCHEDULES[task]))
        (output / "summary.json").write_text("{}")

    monkeypatch.setattr(study, "run_trial", simulate)
    study.run_study(tmp_path, plan, selected="01-box-grasp")
    assert events == [("01-box", "grasp", 85201)]
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "partial" and status["completed"] == 1

    study.run_study(tmp_path, plan)
    assert events == [("01-box", "grasp", 85201), ("01-box", "reach", 85201)]
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["state"] == "complete" and status["completed"] == 2
