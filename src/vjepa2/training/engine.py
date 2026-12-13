"""Optimization, validation and epoch-boundary checkpoints for single-device and DDP runs."""

import json
import math
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import distributed


def make_optimizer(model, options):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay
            group.append(parameter)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": options["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=options["lr"])


def learning_rate(step, batches, options):
    """Warmup, then cosine decay for video or a plateau and linear anneal for AC."""
    total = batches * options["epochs"]
    warmup = batches * options["warmup_epochs"]
    peak = options["lr"]
    if step < warmup:
        return options["start_lr"] + (peak - options["start_lr"]) * (step + 1) / warmup
    if "anneal_epochs" in options:
        anneal = batches * options["anneal_epochs"]
        if step < total - anneal:
            return peak
        progress = (step - (total - anneal) + 1) / anneal
        return peak + (options["final_lr"] - peak) * progress
    progress = (step - warmup + 1) / (total - warmup)
    return options["final_lr"] + (peak - options["final_lr"]) * (1 + math.cos(math.pi * progress)) / 2


def rng_state(device):
    np_name, np_values, position, has_gauss, cached = np.random.get_state()
    return {
        "torch": torch.get_rng_state(), "python": random.getstate(),
        "numpy": (np_name, np_values.tolist(), position, has_gauss, cached),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    name, values, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), *rest))
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def run_epoch(stage, model, loader, device, dtype, optimizer=None, scaler=None, options=None, epoch=0):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0}
    if stage == "ac":
        totals.update(teacher_forcing_loss=0.0, rollout_loss=0.0)
    count = updates = 0
    for index, batch in enumerate(loader):
        inputs = [batch["video"]]
        if stage == "ac":
            inputs.extend((batch["actions"], batch["states"]))
        inputs = [x.to(device, non_blocking=True) for x in inputs]
        if training:
            lr = learning_rate(epoch * len(loader) + index, len(loader), options)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            losses = model(*inputs)
        if training:
            scale = scaler.get_scale()
            scaler.scale(losses["loss"]).backward()
            scaler.step(optimizer)
            scaler.update()
            # GradScaler skips an overflowing update and lowers its scale.
            if scaler.get_scale() >= scale:
                updates += 1
                if stage == "pretrain":
                    student = model.module if distributed.world_size() > 1 else model
                    student.update_teacher(options["ema"])
        batch_size = inputs[0].size(0)
        count += batch_size
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.0) + value.detach().item() * batch_size
    return distributed.mean_metrics(totals, count, device), updates


def fit(stage, model, datasets, config, output, device, workers, seed, resume):
    options = config["pretrain" if stage == "pretrain" else "action_conditioned"]
    dtype = getattr(torch, options["precision"])
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    wrapped = distributed.training_model(model, device)
    if distributed.world_size() > 1:
        local_seed = seed + distributed.rank()
        random.seed(local_seed)
        np.random.seed(local_seed)
        torch.manual_seed(local_seed)
    optimizer = make_optimizer(model, options)
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    latest = output / "last.pt"
    history = []
    if resume:
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if (state["stage"], state["config"], state["seed"]) != (stage, config, seed):
            raise ValueError("Resume requires the same stage, configuration and seed as last.pt")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        if state.get("world_size", 1) != distributed.world_size():
            raise ValueError("Resume requires the same world size to restore each rank's RNG state")
        saved_rng = state["rank_rng"][distributed.rank()] if "rank_rng" in state else state["rng"]
        restore_rng(saved_rng, device)
        history = state["history"]
        del state
    elif latest.exists():
        raise FileExistsError(f"{latest} already exists. Use --resume or choose a new output directory.")

    for epoch in range(len(history), options["epochs"]):
        def loader(split):
            training = split == "train"
            sampler = distributed.sample_partition(datasets[split], training, seed, epoch)
            return DataLoader(
                datasets[split], batch_size=options["batch_size"], sampler=sampler,
                shuffle=training and sampler is None,
                generator=torch.Generator().manual_seed(seed + epoch + distributed.rank()),
                num_workers=workers, pin_memory=device.type == "cuda",
            )

        train_metrics, updates = run_epoch(stage, wrapped, loader("train"), device, dtype,
                                          optimizer, scaler, options, epoch)
        # Compare video validation losses on the same held-out masks every epoch.
        state = rng_state(device)
        torch.manual_seed(seed + distributed.rank())
        # Validation ranks can have different clip counts, including zero.
        validation, _ = run_epoch(stage, model, loader("val"), device, dtype)
        restore_rng(state, device)
        row = dict(epoch=epoch + 1, train=train_metrics, validation=validation,
                   optimizer_steps=updates, lr=optimizer.param_groups[0]["lr"])
        history.append(row)
        states = distributed.collect_rng(rng_state(device))
        if distributed.rank() == 0:
            print(json.dumps(row, allow_nan=False), flush=True)
            checkpoint = {
                "stage": stage, "config": config, "seed": seed, "history": history,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "world_size": distributed.world_size(),
            }
            if len(states) == 1:
                checkpoint["rng"] = states[0]
            else:
                checkpoint["rank_rng"] = states
            temporary = latest.with_suffix(".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(latest)
        distributed.barrier()
    if distributed.rank() == 0:
        metrics = output / "metrics.json"
        temporary = metrics.with_suffix(".tmp")
        temporary.write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        temporary.replace(metrics)
    return history
