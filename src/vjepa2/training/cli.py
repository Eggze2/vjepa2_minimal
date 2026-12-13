"""Train V-JEPA 2 on video or fit its action-conditioned predictor on robot trajectories."""

import argparse
from pathlib import Path
import random
import tomllib

import numpy as np
import torch

from ..checkpoints import load_encoder_weights, save_inference_weights
from ..data import TrajectoryDataset, VideoDataset
from ..models import ActionConditionedPredictor, MaskedFeaturePredictor, VisionEncoder
from .action_conditioned import ActionConditionedTraining
from .engine import fit
from . import distributed
from .pretrain import MaskedPretraining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pretrain", "ac"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True, help="Training JSONL manifest")
    parser.add_argument("--val", type=Path, required=True, help="Validation JSONL manifest")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, help="EMA encoder exported by pretraining or released encoder weights")
    parser.add_argument("--resume", action="store_true", help="Continue from --output/last.pt at an epoch boundary")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=239)
    args = parser.parse_args()
    if args.stage == "ac" and not args.resume and args.encoder is None:
        parser.error("AC training needs the pretrained video encoder. Pass --encoder or --resume.")
    with distributed.training_device(args.device) as device:
        train(args, device)


def train(args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    with args.config.open("rb") as file:
        config = tomllib.load(file)
    if distributed.rank() == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    distributed.barrier()

    data = config["data"]
    encoder = VisionEncoder(**config["encoder"])
    architecture = {"encoder": config["encoder"], "crop_size": data["crop_size"]}
    if args.stage == "pretrain":
        predictor = MaskedFeaturePredictor(embed_dim=encoder.embed_dim, **config["masked_predictor"])
        model = MaskedPretraining(encoder, predictor, config.get("masks"))
        dataset, frames = VideoDataset, data["pretrain_frames"]
    else:
        if not args.resume:
            load_encoder_weights(encoder, args.encoder)
        spec = dict(embed_dim=encoder.embed_dim, grid_size=data["crop_size"] // encoder.patch_size,
                    **config["action_predictor"])
        model = ActionConditionedTraining(encoder, ActionConditionedPredictor(**spec),
                                          auto_steps=config["action_conditioned"]["auto_steps"])
        architecture["predictor"] = spec
        dataset, frames = TrajectoryDataset, data["ac_frames"]
    datasets = {
        split: dataset(path, clip_length=frames, crop_size=data["crop_size"], window_stride=data["window_stride"],
                       augmentation=data.get(f"{args.stage}_augmentation") if split == "train" else None)
        for split, path in (("train", args.train), ("val", args.val))
    }
    if distributed.rank() == 0:
        print(f"{args.stage}: {len(datasets['train'])} training clips, {len(datasets['val'])} validation clips, "
              f"{distributed.world_size()} process(es) on {device.type}", flush=True)
    fit(args.stage, model.to(device), datasets, config, args.output, device, args.workers, args.seed, args.resume)
    if distributed.rank() != 0:
        return
    if args.stage == "pretrain":
        save_inference_weights(args.output / "target_encoder.safetensors", architecture, model.teacher)
    else:
        save_inference_weights(args.output / "vjepa2_ac.safetensors", architecture, model.encoder, model.predictor)


if __name__ == "__main__":
    main()
