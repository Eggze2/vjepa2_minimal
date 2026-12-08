"""Equation (5) and the one-step CEM search used in the tabletop experiments."""

import torch


def goal_energy(predicted_features, goal_features):
    """One L1 score per candidate. Averaging over a fixed grid preserves the ranking."""
    return (predicted_features - goal_features).abs().flatten(1).mean(dim=1)


@torch.no_grad()
def plan_one_move(predictor, current, hand_state, goal, *, samples=800, elites=10, rounds=10):
    """Choose one 7D command for one scene. Inputs: [1,R,C,D], [1,7], [1,R,C,D].

    Call again with a fresh observation after executing a move for closed-loop MPC.
    """
    if current.ndim != 4 or current.size(0) != 1 or goal.shape != current.shape or hand_state.shape != (1, 7):
        raise ValueError("Expected one current grid, an equally sized goal grid and one hand state.")
    if not (2 <= elites <= samples) or rounds < 1:
        raise ValueError("CEM needs at least two elites, enough samples and at least one round.")

    # The released planner varies xyz translation and gripper opening; wrist rotation stays fixed.
    mean = current.new_zeros(4)
    spread = current.new_tensor([0.075, 0.075, 0.075, 1.0])
    bounds = current.new_tensor([0.075, 0.075, 0.075, 0.75])
    mean_inertia = current.new_tensor([0.25, 0.25, 0.25, 0.15])
    spread_inertia = current.new_tensor([0.95, 0.95, 0.95, 0.15])
    z = current.unsqueeze(1).expand(samples, -1, -1, -1, -1)
    state = hand_state.unsqueeze(1).expand(samples, -1, -1)

    for _ in range(rounds):
        noise = torch.randn(samples, 4, device=mean.device, dtype=mean.dtype)
        proposals = (mean + spread * noise).clamp(min=-bounds, max=bounds)
        actions = current.new_zeros(samples, 1, 7)
        actions[:, 0, :3] = proposals[:, :3]
        actions[:, 0, 6] = proposals[:, 3]

        predicted = predictor(z, actions, state)[:, 0]
        scores = goal_energy(predicted, goal)
        best = proposals[scores.topk(elites, largest=False).indices]
        mean = mean_inertia * mean + (1 - mean_inertia) * best.mean(dim=0)
        spread = spread_inertia * spread + (1 - spread_inertia) * best.std(dim=0)

    command = current.new_zeros(1, 7)
    command[0, :3] = mean[:3]
    command[0, 6] = torch.where(mean[3].abs() < 0.25, 0.0, mean[3])
    return command
