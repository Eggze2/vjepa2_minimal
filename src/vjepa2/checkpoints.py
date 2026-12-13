"""Export the EMA encoder for post-training and the learned world model for inference."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def save_inference_weights(path, architecture, encoder, predictor=None):
    modules = {"encoder": encoder}
    if predictor is not None:
        modules["predictor"] = predictor
    # Hand the EMA teacher to AC training at its original precision. The combined
    # world model is an inference artifact and uses FP16.
    dtype = torch.float16 if predictor is not None else next(encoder.parameters()).dtype
    tensors = {
        f"{name}.{key}": value.detach().to(device="cpu", dtype=dtype).contiguous()
        for name, module in modules.items()
        for key, value in module.state_dict().items()
    }
    temporary = path.with_suffix(".tmp")
    save_file(tensors, str(temporary), metadata={"architecture": json.dumps(architecture)})
    temporary.replace(path)


def read_architecture(path):
    with safe_open(str(path), framework="pt") as weights:
        return json.loads(weights.metadata()["architecture"])


def module_weights(state, name):
    prefix = f"{name}."
    return {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}


def load_encoder_weights(encoder, path):
    """Accept an exported target encoder or Meta's converted encoder weights."""
    path = Path(path)
    if path.is_dir():
        path = path / "encoder.fp16.safetensors"
    state = load_file(str(path))
    encoder.load_state_dict(module_weights(state, "encoder") if "encoder.patch_embed.proj.weight" in state else state)
