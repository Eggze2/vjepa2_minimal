"""V-JEPA 2-AC next-frame patch predictor for seven-dimensional robot controls."""

import torch
from torch import nn

from .transformer import (
    RotaryAttention, TransformerBlock, initialize_transformer, rotary_axis_width, run_blocks,
    rotary_frequencies, rotate, rotate_grid,
)


class ActionConditionedAttention(RotaryAttention):
    """Robot tokens carry time coordinates. Image patches carry time, row and column."""

    def forward(self, tokens, steps, robot_table, patch_tables, visible):
        frames = tokens.unflatten(1, (steps, -1))
        time_width = robot_table[0].size(-1)

        def rotate_time(x):
            return torch.cat((rotate(x[..., :time_width], robot_table), x[..., time_width:]), dim=-1)

        def robot_qkv(x):
            q, k, v = self.project_qkv(x)
            return rotate_time(q), rotate_time(k), v

        actions = robot_qkv(frames[:, :, 0])
        states = robot_qkv(frames[:, :, 1])
        q, k, v = self.project_qkv(frames[:, :, 2:].flatten(1, 2))
        patches = rotate_grid(q, patch_tables), rotate_grid(k, patch_tables), v

        # Reconstruct each frame in the same order used by its residual stream.
        def interleave(action, state, patch):
            per_frame = (action.unsqueeze(3), state.unsqueeze(3), patch.unflatten(2, (steps, -1)))
            return torch.cat(per_frame, dim=3).flatten(2, 3)

        q, k, v = (interleave(a, s, p) for a, s, p in zip(actions, states, patches))
        return self.attend(q, k, v, visible)


class ActionConditionedPredictor(nn.Module):
    """Predict next visual tokens from a causal history of frames, controls and poses.

    The released Franka checkpoint takes 256 patches of width 1408 per frame.
    Call with tokens [B,T*256,1408], actions [B,T,7] and states [B,T,7].
    The output has the same shape as tokens. Each output frame corresponds to
    the predicted result of the action at that frame.
    """

    def __init__(
        self, embed_dim=1408, predictor_embed_dim=1024, depth=24, num_heads=16,
        grid_size=16, action_embed_dim=7, use_activation_checkpointing=False,
    ):
        super().__init__()
        self.use_activation_checkpointing = use_activation_checkpointing
        self.axis_width = rotary_axis_width(predictor_embed_dim, num_heads)
        self.grid_size = grid_size
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        self.action_encoder = nn.Linear(action_embed_dim, predictor_embed_dim)
        self.state_encoder = nn.Linear(action_embed_dim, predictor_embed_dim)
        # Included in the released state dict even when no camera extrinsics are used.
        self.extrinsics_encoder = nn.Linear(action_embed_dim - 1, predictor_embed_dim)
        self.predictor_blocks = nn.ModuleList(
            TransformerBlock(predictor_embed_dim, 4 * predictor_embed_dim,
                             ActionConditionedAttention(predictor_embed_dim, num_heads))
            for _ in range(depth)
        )
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim, eps=1e-6)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim)
        initialize_transformer(self, self.predictor_blocks)

    def forward(self, tokens, actions, states):
        steps = actions.size(1)
        patch_count = self.grid_size**2
        patches = self.predictor_embed(tokens).unflatten(1, (steps, patch_count))
        sequence = torch.cat((self.action_encoder(actions).unsqueeze(2),
                              self.state_encoder(states).unsqueeze(2), patches), dim=2).flatten(1, 2)

        t = torch.arange(steps, device=tokens.device)
        xy = torch.arange(self.grid_size, device=tokens.device)
        coordinates = torch.meshgrid(t, xy, xy, indexing="ij")
        patch_tables = tuple(rotary_frequencies(c.flatten().float(), self.axis_width, patches.dtype)
                             for c in coordinates)
        robot_table = rotary_frequencies(t, self.axis_width, patches.dtype)

        # SDPA accepts True for visible keys. All tokens in a frame see one another.
        frame_id = t.repeat_interleave(patch_count + 2)
        visible = frame_id[:, None] >= frame_id[None, :]
        sequence = run_blocks(self.predictor_blocks, sequence, steps, robot_table, patch_tables, visible,
                           checkpoint_activations=self.use_activation_checkpointing)
        visual = sequence.unflatten(1, (steps, patch_count + 2))[:, :, 2:].flatten(1, 2)
        return self.predictor_proj(self.predictor_norm(visual))
