"""Export JEPA-WMs' retrained V-JEPA 2-AC DROID model for local inference."""

import argparse
from pathlib import Path

import torch

from .checkpoints import save_inference_weights
from .models import ActionConditionedPredictor, VisionEncoder


def load_module(module, path, key, prefix):
    """Load only the selected module from a memory-mapped training checkpoint."""
    checkpoint = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    weights = {k.removeprefix(prefix): v for k, v in checkpoint[key].items()}
    module.load_state_dict(weights, strict=True, assign=True)


def convert(encoder_path, predictor_path, output):
    """Pair the ViT-g/16 pretraining encoder with the action-only DROID predictor."""
    architecture = {
        "encoder": {"use_sdpa": False},
        "predictor": {"use_proprio": False},
        "unit_range": True,
        "crop_size": 256,
    }
    with torch.device("meta"):
        encoder = VisionEncoder(**architecture["encoder"])
        predictor = ActionConditionedPredictor(**architecture["predictor"])

    load_module(encoder, encoder_path, "encoder", "module.backbone.")
    load_module(predictor, predictor_path, "predictor", "module.")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_inference_weights(output, architecture, encoder, predictor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, required=True, help="Meta's vitg.pt")
    parser.add_argument("--predictor", type=Path, required=True, help="JEPA-WMs vjepa2_ac_droid.pth.tar")
    parser.add_argument("--output", type=Path, required=True, help="Destination FP16 .safetensors file")
    args = parser.parse_args()
    convert(args.encoder, args.predictor, args.output)


if __name__ == "__main__":
    main()
