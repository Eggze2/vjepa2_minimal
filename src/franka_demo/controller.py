"""One-step visual MPC. Only RGB arrays and robot proprioception cross this boundary."""

from dataclasses import dataclass
import time

import torch

from vjepa2.planning import cross_entropy_method, goal_energy
from vjepa2.world_model import DEFAULT_WEIGHTS, VJEPA2AC

from .robot import MAX_STEP, action_bounds


@dataclass(frozen=True)
class Search:
    samples: int
    rounds: int
    elites: int
    batch: int = 8
    max_step: float = MAX_STEP


BUDGETS = {
    "quick": Search(64, 3, 5),
    "standard": Search(256, 5, 10),
    "paper": Search(800, 10, 10),
}


class VisualPlanner:
    def __init__(self, weights=DEFAULT_WEIGHTS, search=BUDGETS["paper"]):
        self.model = VJEPA2AC(weights=weights)
        self.search = search

    def encode_goal(self, image):
        return self.model.encode(image)

    @torch.inference_mode()
    def choose(self, rgb, state, goal):
        """Rank feasible XYZ and gripper deltas solely by predicted patch L1."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        z = self.model.encode(rgb)
        pose = torch.as_tensor(state, device=z.device).view(1, 1, 7)
        bounds = tuple(torch.as_tensor(x, device=z.device) for x in action_bounds(state))
        history = []

        def forecast(frames, commands, poses):
            actions = commands[:, 0]
            history.append({"actions": actions.cpu().tolist()})
            predictions = [
                self.model.predict(z, state, chunk)
                for chunk in actions.split(self.search.batch)
            ]
            return torch.cat(predictions)[:, None], poses + commands

        def objective(predicted, desired):
            # Score in chunks too. A full FP32 copy of 800 grids would exceed VRAM.
            target = desired[:1].float()
            scores = torch.cat([
                goal_energy(chunk.float(), target)
                for chunk in predicted.split(self.search.batch)
            ])
            history[-1]["energies"] = scores.cpu().tolist()
            return scores

        mean = cross_entropy_method(
            z[:, None], pose, goal[:, None], forecast, rollout=1,
            samples=self.search.samples, topk=self.search.elites,
            cem_steps=self.search.rounds, maxnorm=self.search.max_step,
            bounds=bounds, objective=objective,
        )[0, 0]
        # The mean is executed unconditionally. Its predicted cost is logged for offline analysis.
        predicted = self.model.predict(z, state, mean[None])
        return {
            "action": mean.cpu().tolist(),
            "mean_energy": goal_energy(predicted.float(), goal.float()).item(),
            "rounds": history,
            "plan_seconds": time.perf_counter() - start,
        }
