"""Convert Meta's released vjepa2-ac-vitg.pt to FP16 inference weights on CPU."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import save_file
import torch

from vjepa2.models import ActionConditionedPredictor, VisionEncoder


def validated_state(model, source):
    """Apply the wrapper-name cleanup in Meta's src/hub/backbones.py."""
    state = {}
    for key, tensor in source.items():
        name = key.replace("module.", "").replace("backbone.", "")
        if name in state:
            raise ValueError(f"Duplicate parameter after removing wrapper names: {key}")
        if not tensor.is_floating_point():
            raise ValueError(f"Expected a floating-point parameter for {key}, got {tensor.dtype}")
        state[name] = tensor
    # Assigning references to a meta model checks every key and shape without
    # allocating another ViT-g/16 or copying its FP32 parameters.
    model.load_state_dict(state, strict=True, assign=True)
    return state


def convert(checkpoint, output):
    source = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    with torch.device("meta"):
        encoder = VisionEncoder()
        predictor = ActionConditionedPredictor()
    states = {
        "encoder": validated_state(encoder, source["encoder"]),
        "predictor": validated_state(predictor, source["predictor"]),
    }

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        for name, state in states.items():
            tensors = {key: value.to(torch.float16).contiguous() for key, value in state.items()}
            path = Path(temp) / f"{name}.fp16.safetensors"
            save_file(tensors, str(path))
            print(f"{path.name}: {len(tensors)} tensors, {path.stat().st_size:,} bytes", flush=True)
            del tensors
        for path in Path(temp).iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local copy of Meta's vjepa2-ac-vitg.pt")
    parser.add_argument("--output", type=Path, default=Path.home() / ".cache/vjepa2/official-vjepa2-ac")
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
