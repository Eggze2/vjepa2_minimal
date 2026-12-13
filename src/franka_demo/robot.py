"""Fixed-orientation Cartesian action space shared by every task and baseline."""

import numpy as np


# Generic robot workspace in base-frame metres, followed by finger closedness.
LOW = np.array([0.35, -0.22, 0.020, 0.0], dtype=np.float32)
HIGH = np.array([0.59, 0.22, 0.28, 1.0], dtype=np.float32)
MAX_STEP = 0.075
STEP_SECONDS = 0.65


def action_bounds(state):
    current = state[[0, 1, 2, 6]]
    return LOW - current, HIGH - current


def command(state, action):
    """Apply the proposed translation and finger delta with no scene feedback."""
    return state[:3] + action[:3], float(np.clip(state[6] + action[6], 0, 1))
