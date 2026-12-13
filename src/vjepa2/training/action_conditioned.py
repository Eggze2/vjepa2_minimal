"""Frozen per-frame visual targets for V-JEPA 2 action-conditioned post-training."""

import torch
from torch import nn
from torch.nn import functional as F


class ActionConditionedTraining(nn.Module):
    def __init__(self, encoder, predictor, auto_steps=2):
        super().__init__()
        self.encoder = encoder.requires_grad_(False)
        self.predictor = predictor
        self.auto_steps = auto_steps

    @torch.no_grad()
    def encode_frames(self, frames):
        """Encode each observation independently by repeating it for one full tubelet."""
        batch, _, steps, _, _ = frames.shape
        images = frames.transpose(1, 2).flatten(0, 1)
        clips = images.unsqueeze(2).expand(-1, -1, self.encoder.tubelet_size, -1, -1)
        tokens = self.encoder(clips)
        tokens = F.layer_norm(tokens, (tokens.size(-1),))
        return tokens.unflatten(0, (batch, steps))

    def predict(self, history, actions, states):
        tokens = self.predictor(history.flatten(1, 2), actions, states)
        tokens = F.layer_norm(tokens, (tokens.size(-1),))
        return tokens.unflatten(1, (actions.size(1), -1))

    def forward(self, frames, actions, states):
        """action[t] and state[t] condition the prediction of frame[t+1]."""
        target = self.encode_frames(frames)
        one_step = self.predict(target[:, :-1], actions, states[:, :-1])
        tf_loss = F.l1_loss(one_step, target[:, 1:])

        # A causal predictor's first teacher-forced output depends only on frame 0.
        # Keep that prediction attached while the model rolls its own latents forward.
        horizon = min(self.auto_steps, actions.size(1))
        history = torch.cat((target[:, :1], one_step[:, :1]), dim=1)
        for step in range(1, horizon):
            prediction = self.predict(history, actions[:, :step+1], states[:, :step+1])
            history = torch.cat((history, prediction[:, -1:]), dim=1)
        ar_loss = F.l1_loss(history[:, 1:], target[:, 1:horizon+1])
        return {"loss": tf_loss + ar_loss, "teacher_forcing_loss": tf_loss, "rollout_loss": ar_loss}
