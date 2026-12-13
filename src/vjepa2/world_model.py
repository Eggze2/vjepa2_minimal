"""Frozen V-JEPA 2-AC inference used by goal-conditioned planning."""

import os
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from .checkpoints import module_weights, read_architecture
from .data.preprocessing import preprocess_video
from .models import ActionConditionedPredictor, VisionEncoder


DEFAULT_WEIGHTS = Path(os.environ.get("VJEPA2_WEIGHTS", "~/.cache/vjepa2/official-vjepa2-ac")).expanduser()


class VJEPA2AC:
    """Load a ViT-g/16 directory or an exported AC or JEPA-WMs checkpoint."""

    def __init__(self, device="cuda", weights=DEFAULT_WEIGHTS):
        path = Path(weights)
        self.weights_path = path.resolve()
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        config = read_architecture(path) if path.is_file() else {}
        self.crop_size = config.get("crop_size", 256)
        self.unit_range = config.get("unit_range", False)
        self.tubelet_size = config.get("encoder", {}).get("tubelet_size", 2)
        with torch.device("meta"):
            self.encoder = VisionEncoder(**config.get("encoder", {}))
            self.predictor = ActionConditionedPredictor(**config.get("predictor", {}))

        exported = load_file(str(path)) if path.is_file() else None
        for name, module in (("encoder", self.encoder), ("predictor", self.predictor)):
            state = (module_weights(exported, name) if exported is not None
                     else load_file(str(path / f"{name}.fp16.safetensors")))
            module.load_state_dict(state, strict=True, assign=True)
            module.eval().requires_grad_(False).to(self.device, self.dtype)

    @torch.inference_mode()
    def encode(self, rgb):
        """Encode one RGB image as [1, patches, features]."""
        clip = preprocess_video(np.asarray(rgb)[None], self.crop_size, unit_range=self.unit_range)
        clip = clip.unsqueeze(0).repeat(1, 1, self.tubelet_size, 1, 1).to(self.device, self.dtype)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            tokens = self.encoder(clip)
        return F.layer_norm(tokens, (tokens.shape[-1],))

    @torch.inference_mode()
    def predict_history(self, z, actions, poses=None):
        """Predict the next patch grid given [batch,time,patches,features] and 7D controls."""
        commands = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        states = None
        if self.predictor.use_proprio:
            states = torch.as_tensor(poses, device=self.device, dtype=self.dtype)
        tokens = z.flatten(1, 2).to(self.device, self.dtype)
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            predictions = self.predictor(tokens, commands, states)
        next_frame = predictions[:, -z.size(2):]
        return F.layer_norm(next_frame, (next_frame.shape[-1],))[:, None]

    @torch.inference_mode()
    def predict(self, z, pose, actions):
        """Predict one future patch grid for each candidate 7D action."""
        commands = torch.as_tensor(actions).reshape(-1, 1, 7)
        states = None
        if self.predictor.use_proprio:
            states = torch.as_tensor(pose).reshape(-1, 1, 7).expand(len(commands), -1, -1)
        history = z[:, None].expand(len(commands), -1, -1, -1)
        return self.predict_history(history, commands, states)[:, 0]
