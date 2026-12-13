"""Goal-conditioned visual planning for V-JEPA 2-AC.

Implements the sampling and pose conventions of Meta's V-JEPA 2 notebook
(`notebooks/utils/mpc_utils.py`, Copyright Meta Platforms, Inc. and
affiliates, MIT license, https://github.com/facebookresearch/vjepa2).
"""

import logging

import numpy as np
from scipy.spatial.transform import Rotation
import torch


def goal_energy(predicted, goal):
    """Mean absolute error per candidate across all normalized patch features."""
    return (predicted.flatten(1) - goal.flatten(1)).abs().mean(dim=1)


def cross_entropy_method(
    context_frame, context_pose, goal_frame, world_model, rollout=1,
    cem_steps=100, momentum_mean=0.25, momentum_std=0.95,
    momentum_mean_gripper=0.15, momentum_std_gripper=0.15,
    samples=100, topk=10, verbose=False, maxnorm=0.05, axis=None,
    objective=goal_energy, close_gripper=None,
):
    """Plan a [1, rollout, 7] sequence using terminal visual energy.

    The world model takes frame, action and pose histories in that order.
    Each call returns one new frame and one new pose per candidate, both
    with a singleton time dimension. Fixed axes index the sampled controls
    [dx, dy, dz, delta_closedness]. The three rotation controls stay zero.
    """
    fixed = {} if axis is None else axis
    device = context_frame.device
    mean = torch.zeros((rollout, 4), device=device)
    std = torch.ones_like(mean)
    std[:, :3] *= maxnorm
    for index, value in fixed.items():
        mean[:, index] = value

    def momentum_weights(position, gripper):
        # Form both coefficients before converting to the sampling dtype.
        old = mean.new_tensor([position] * 3 + [gripper])
        new = mean.new_tensor([1 - position] * 3 + [1 - gripper])
        return old, new

    old_mean, new_mean = momentum_weights(momentum_mean, momentum_mean_gripper)
    old_std, new_std = momentum_weights(momentum_std, momentum_std_gripper)
    initial_frames = context_frame.expand(samples, -1, -1, -1)
    initial_poses = context_pose.expand(samples, -1, -1)
    target = goal_frame.flatten(1).expand(samples, -1)
    controls = [0, 1, 2, 6]

    for iteration in range(cem_steps):
        frames, poses = initial_frames, initial_poses
        path = []
        for step in range(rollout):
            # One draw of four scalars per candidate also advances the RNG for
            # fixed axes. Keeping this order makes seeded experiments repeatable.
            draw = torch.randn(samples, 4, device=device) * std[step] + mean[step]
            draw[:, :3].clamp_(-maxnorm, maxnorm)
            draw[:, 3].clamp_(-0.75, 0.75)
            for index, value in fixed.items():
                draw[:, index] = value
            command = draw.new_zeros((samples, 7))
            command[:, controls] = draw
            if close_gripper is not None and step >= close_gripper:
                command[:, 6] = 1
            path.append(command)
            actions = torch.stack(path, dim=1)
            forecast, next_pose = world_model(frames, actions, poses)
            if step + 1 < rollout:
                frames = torch.cat((frames, forecast), dim=1)
                poses = torch.cat((poses, next_pose), dim=1)

        costs = objective(forecast[:, -1].flatten(1), target)
        elites = actions[costs.topk(topk, largest=False).indices]
        mean = elites.mean(dim=0)[:, controls] * new_mean + mean * old_mean
        std = elites.std(dim=0)[:, controls] * new_std + std * old_std
        if verbose:
            logging.getLogger(__name__).info("CEM round %d, mean %s", iteration + 1, mean)

    plan = mean.new_zeros((1, rollout, 7))
    plan[0, :, :3] = mean[:, :3]
    plan[0, :, 6] = mean[:, 3].masked_fill(mean[:, 3].abs() < 0.25, 0)
    return plan


def apply_action_to_pose(pose, action):
    """Integrate world-frame XYZ and extrinsic xyz Euler deltas on [B,1,7] poses."""
    start = pose[:, 0].detach().cpu().numpy()
    delta = action[:, 0].detach().cpu().numpy()
    rotation = Rotation.from_euler("xyz", start[:, 3:6]).as_matrix()
    increment = Rotation.from_euler("xyz", delta[:, 3:6]).as_matrix()
    angles = Rotation.from_matrix(increment @ rotation).as_euler("xyz")
    result = np.column_stack((
        start[:, :3] + delta[:, :3],
        angles,
        np.clip(start[:, 6] + delta[:, 6], 0, 1),
    ))
    return torch.as_tensor(result, dtype=pose.dtype, device=pose.device)[:, None]


def relative_pose_action(start, end):
    """Return a seven-element CPU tensor encoding the world-frame pose change."""
    start = torch.as_tensor(start).detach().cpu().numpy()
    end = torch.as_tensor(end).detach().cpu().numpy()
    rotations = Rotation.from_euler("xyz", [start[3:6], end[3:6]]).as_matrix()
    angles = Rotation.from_matrix(rotations[1] @ rotations[0].T).as_euler("xyz")
    return torch.from_numpy(np.r_[end[:3] - start[:3], angles, end[6] - start[6]])
