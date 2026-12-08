"""Stage 2: V-JEPA 2-AC. Predict the next visual features from a proposed move."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from transformer import Transformer, grid_positions
from vjepa2 import VideoEncoder


class ActionConditionedPredictor(nn.Module):
    """P_phi: [action, hand state, visual patches] at every time step."""

    def __init__(self, encoder_width=96, width=96, depth=2, heads=4):
        super().__init__()
        self.action_encoder = nn.Linear(7, width)
        self.state_encoder = nn.Linear(7, width)
        self.patch_projection = nn.Linear(encoder_width, width)
        self.transformer = Transformer(width, depth, heads)
        self.output_projection = nn.Linear(width, encoder_width)

    def forward(self, z, actions, states):
        """[B,T,rows,cols,D] and two [B,T,7] inputs -> T next-frame forecasts."""
        batch, steps, rows, cols, _ = z.shape
        if actions.shape != (batch, steps, 7) or states.shape != actions.shape:
            raise ValueError("Each input frame needs one 7D action and one 7D state.")

        # Use the same width for the two robot tokens and every patch token.
        action = self.action_encoder(actions).unsqueeze(2)
        state = self.state_encoder(states).unsqueeze(2)
        patches = self.patch_projection(z.flatten(2, 3))
        tokens = torch.cat((action, state, patches), dim=2).flatten(1, 2)

        # Patches have (time,row,column). Robot tokens have time only.
        patch_positions = grid_positions(steps, rows, cols, z.device).reshape(steps, rows * cols, 3).float()
        patch_positions[..., 2] *= rows / cols  # AC uses the row grid as its spatial reference.
        robot_positions = patch_positions.new_full((steps, 2, 3), -1)
        robot_positions[:, :, 0] = torch.arange(steps, device=z.device)[:, None]
        positions = torch.cat((robot_positions, patch_positions), dim=1).flatten(0, 1)
        time = positions[:, 0]
        allowed = time[:, None] >= time[None, :]  # query can read its own step and earlier steps
        positions = positions.unsqueeze(0).expand(batch, -1, -1)
        hidden = self.transformer(tokens, positions, allowed=allowed)

        # Only patch outputs become forecasts. The released AC recipe normalizes each patch.
        hidden = hidden.reshape(batch, steps, 2 + rows * cols, -1)[:, :, 2:]
        prediction = self.output_projection(hidden).reshape(batch, steps, rows, cols, -1)
        return F.layer_norm(prediction, (prediction.shape[-1],))


class VJEPA2AC(nn.Module):
    """A fixed Stage-1 target encoder E and a new trainable predictor P_phi."""

    def __init__(self, target_encoder: VideoEncoder, width=96, depth=2, heads=4):
        super().__init__()
        self.encoder = deepcopy(target_encoder).requires_grad_(False).eval()
        self.predictor = ActionConditionedPredictor(target_encoder.width, width, depth, heads)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode_frames(self, video):
        """Encode x_k independently: repeat one image to fill the encoder's tubelet."""
        batch, channels, frames, height, width = video.shape
        patch = self.encoder.patch_size
        if height % patch or width % patch:
            raise ValueError("Frame height and width must be multiples of patch_size.")
        images = video.transpose(1, 2).reshape(batch * frames, channels, height, width)
        pairs = images.unsqueeze(2).expand(-1, -1, self.encoder.tubelet_size, -1, -1)
        features = self.encoder(pairs)
        features = F.layer_norm(features, (features.shape[-1],))
        return features.reshape(batch, frames, height // patch, width // patch, -1)

    def training_losses(self, video, actions, states, *, rollout_supervision="paper"):
        """Return Eq. (2) and Eq. (3); add them with weight one for Eq. (4).

        video: [B,3,T,H,W], states: [B,T,7], actions: [B,T-1,7].
        A state is (position, orientation, gripper). An action is their change
        over one interval, with orientation expressed as a relative rotation.
        """
        z = self.encode_frames(video)
        if z.size(1) < 3 or states.shape != (z.size(0), z.size(1), 7):
            raise ValueError("Two-step training needs at least three frames and a 7D state per frame.")

        # Eq. (2): a block-causal pass predicts every transition from real history.
        teacher_forced = self.predictor(z[:, :-1], actions, states[:, :-1])
        teacher_forcing_loss = F.l1_loss(teacher_forced, z[:, 1:])

        # Eq. (3): start at z1, reuse its forecast z_hat2. Gradients flow through both calls.
        first_forecast = teacher_forced[:, :1]
        history = torch.cat((z[:, :1], first_forecast), dim=1)
        second_forecast = self.predictor(history, actions[:, :2], states[:, :2])[:, -1:]
        rollout_loss = F.l1_loss(second_forecast, z[:, 2:3])

        # The released train.py scores both rollout outputs. The paper scores the endpoint.
        if rollout_supervision == "code":
            rollout_loss = (F.l1_loss(first_forecast, z[:, 1:2]) + rollout_loss) / 2
        elif rollout_supervision != "paper":
            raise ValueError("rollout_supervision must be 'paper' or 'code'.")
        return teacher_forcing_loss, rollout_loss
