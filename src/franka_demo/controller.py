"""One-step visual planning on a signed Cartesian axis using frozen V-JEPA 2-AC."""

import time

import numpy as np
import torch

from vjepa2.planning import cross_entropy_method, goal_energy
from vjepa2.world_model import DEFAULT_WEIGHTS, VJEPA2AC


class VisualPlanner:
    def __init__(self, weights=DEFAULT_WEIGHTS, *, candidates=32, elites=5, rounds=3):
        self.model = VJEPA2AC(weights=weights)
        self.samples, self.elites, self.rounds = candidates, elites, rounds

    def encode_goal(self, image):
        return self.model.encode(image)

    @torch.inference_mode()
    def choose(self, rgb, state, goal, axis, max_delta):
        """Inputs are RGB, proprioception and goal tokens. Sample positive and negative deltas."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        z = self.model.encode(rgb)
        pose = torch.as_tensor(state, device=z.device).view(1, 1, 7)
        round_scores, round_samples = [], []

        def forecast(_frames, commands, poses):
            round_samples.append(commands[:, -1, axis].cpu().float().tolist())
            parts = [
                self.model.predict(z, state, chunk[:, 0]) for chunk in commands.split(8)
            ]
            return torch.cat(parts)[:, None], poses + commands

        def objective(predicted, desired):
            values = goal_energy(predicted.float(), desired.float())
            round_scores.append(values.cpu().tolist())
            return values

        # Sample [x, y, z, gripper] with only this phase's translation axis free.
        fixed = {a: 0.0 for a in range(4) if a != axis}
        best = cross_entropy_method(
            z[:, None],
            pose,
            goal[:, None],
            forecast,
            rollout=1,
            samples=self.samples,
            topk=self.elites,
            cem_steps=self.rounds,
            maxnorm=max_delta,
            axis=fixed,
            objective=objective,
            momentum_mean=0.15,
            momentum_std=0.75,
            momentum_mean_gripper=0.15,
            momentum_std_gripper=0.15,
        )[0, 0]
        action = best.float().cpu().numpy()
        test = np.stack((np.zeros(7, np.float32), action))
        forecasts = self.model.predict(z, state, test)
        pair = goal_energy(forecasts.float(), goal.float()).cpu().tolist()
        return dict(
            axis="xyz"[axis],
            action_7d=action.tolist(),
            delta_m=float(action[axis]),
            max_abs_delta_m=max_delta,
            noop_energy=pair[0],
            selected_energy=pair[1],
            candidate_deltas_m=round_samples,
            candidate_energies=round_scores,
            plan_seconds=time.perf_counter() - start,
        )
