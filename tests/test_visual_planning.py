"""Exercise the RGB -> latent search -> actuator boundary without CUDA or weights."""

import io
import json

import numpy as np
import pytest
from PIL import Image
import torch

from franka_demo import controller, run
from franka_demo.goals import load_goal
from franka_demo.robot import HIGH, LOW, STEP_SECONDS, command
from franka_demo.tasks import SCHEDULES


class TranslationModel:
    """A transparent action-to-token mapping for testing CEM and image conditioning."""

    def encode(self, image):
        return torch.as_tensor(image).float().reshape(1, 1, 4)

    def predict(self, observation, state, actions):
        assert len(actions) <= 8
        return observation + actions[:, None, [0, 1, 2, 6]]


def test_cem_decisions_depend_on_rgb_goals_and_observations(monkeypatch):
    monkeypatch.setattr(controller, "VJEPA2AC", lambda weights: TranslationModel())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    planner = controller.VisualPlanner(search=controller.Search(128, 4, 8))
    state = np.array([0.49, 0, 0.18, -np.pi, 0, 0, 0.5], dtype=np.float32)
    goal = np.array([-.05, .05, -.05, .5], dtype=np.float32)
    zero = np.zeros(4, dtype=np.float32)

    def choose(image, target):
        torch.manual_seed(12)
        return planner.choose(image, state, planner.encode_goal(target))

    positive = choose(zero, goal)
    negative = choose(zero, -goal)
    assert positive["rounds"][0]["actions"] == negative["rounds"][0]["actions"]
    for decision, sign in ((positive, 1), (negative, -1)):
        assert len(decision["rounds"]) == 4
        for draws in decision["rounds"]:
            actions = np.asarray(draws["actions"])
            assert actions.shape == (128, 7)
            assert np.all(actions[:, 3:6] == 0)
            controls = actions[:, [0, 1, 2, 6]]
            assert np.all(np.ptp(controls, axis=0) > 0)
            expected = np.abs(controls - sign * goal).mean(axis=1)
            np.testing.assert_allclose(draws["energies"], expected, atol=1e-7)
        assert np.all(np.asarray(decision["action"])[[0, 1, 2, 6]] * goal * sign > 0)
        assert decision["mean_energy"] < np.mean(np.abs(goal))
    # Even at an exact match the sampled distribution can have a nonzero mean.
    # A zero-delta override would hide it.
    assert np.linalg.norm(choose(goal, goal)["action"]) > 0


def test_candidate_bounds_respect_workspace_and_gripper(monkeypatch):
    monkeypatch.setattr(controller, "VJEPA2AC", lambda weights: TranslationModel())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    planner = controller.VisualPlanner()
    state = np.array([.589, -.219, .021, -np.pi, 0, 0, .995], dtype=np.float32)
    decision = planner.choose(np.zeros(4), state, planner.encode_goal([.1, -.1, -.1, 1]))
    for draws in decision["rounds"]:
        controls = np.array(draws["actions"])[:, [0, 1, 2, 6]]
        destinations = controls + state[[0, 1, 2, 6]]
        assert (destinations <= HIGH + 1e-7).all()
        assert (destinations >= LOW - 1e-7).all()
        assert np.max(np.abs(controls[:, :3])) <= .075001


class RobotWithoutObjectState:
    """Deliberately has no cube, goal pose, contacts, simulator or privileged API."""

    def __init__(self):
        self.time = 0.0
        self.moves = []

    def state(self):
        return np.array([.47, -.03, .15, -np.pi, 0, 0, .3], dtype=np.float32)

    def rgb(self):
        return np.full((16, 16, 3), len(self.moves) + 1, np.uint8)

    def move(self, xyz, grip, seconds, callback):
        self.moves.append((xyz, grip, seconds))
        self.time += seconds

    def hold(self, grip, seconds, callback):
        assert grip == self.moves[-1][1]
        self.time += seconds


@pytest.mark.parametrize("task", SCHEDULES)
def test_execution_passes_through_all_actions_without_object_state(tmp_path, monkeypatch, task):
    monkeypatch.setattr(run, "capture", lambda *args: None)  # Disconnect the observer.
    robot = RobotWithoutObjectState()
    calls = []

    class Planner:
        def encode_goal(self, image):
            calls.append(image)
            return image

        def choose(self, rgb, state, goal):
            assert goal is calls[-1]
            assert np.all(rgb == (len(robot.moves) + 1))
            np.testing.assert_array_equal(state, robot.state())
            return {"action": [.01, -.02, .03, 0, 0, 0, .4], "plan_seconds": 0.0}

    stream = io.StringIO()
    for index, (name, _) in enumerate(SCHEDULES[task]):
        Image.new("RGB", (16, 16), (0, 0, index)).save(tmp_path / f"{name}.png")
    run.execute(robot, Planner(), task, tmp_path, tmp_path, None, stream)
    log = list(map(json.loads, stream.getvalue().splitlines()))
    assert [row["goal"] for row in log] == [g for g, count in SCHEDULES[task] for _ in range(count)]
    assert len(robot.moves) == len(log)
    assert len(calls) == len(SCHEDULES[task])
    for img, (name, _) in zip(calls, SCHEDULES[task]):
        np.testing.assert_array_equal(img, load_goal(tmp_path, name))
    for xyz, grip, seconds in robot.moves:
        np.testing.assert_allclose(xyz, [.48, -.05, .18], atol=1e-7)
        assert grip == pytest.approx(.7)
        assert seconds == STEP_SECONDS


def test_zero_delta_is_relative_to_measured_closedness():
    state = np.array([.49, 0, .15, -np.pi, 0, 0, .51], np.float32)
    xyz, grip = command(state, np.zeros(7))
    np.testing.assert_array_equal(xyz, state[:3])
    assert grip == pytest.approx(.51)
