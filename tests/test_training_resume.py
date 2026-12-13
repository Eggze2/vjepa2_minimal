import json
import sys

import numpy as np
import pytest
import torch

from vjepa2.training import cli, engine
from vjepa2.world_model import VJEPA2AC


@pytest.fixture
def tiny_run(tmp_path, monkeypatch):
    """Run the actual training CLI on two distinct short RGB trajectories."""
    config = tmp_path / "tiny.toml"
    config.write_text("""
[data]
crop_size = 16
pretrain_frames = 4
ac_frames = 3
window_stride = 1
[encoder]
embed_dim = 32
depth = 1
num_heads = 2
patch_size = 4
tubelet_size = 2
[masked_predictor]
predictor_embed_dim = 32
depth = 1
num_heads = 2
num_mask_tokens = 2
[action_predictor]
predictor_embed_dim = 32
depth = 1
num_heads = 2
[pretrain]
epochs = 2
batch_size = 2
precision = "float32"
lr = 0.001
start_lr = 0.0002
final_lr = 0.0001
warmup_epochs = 1
weight_decay = 0.02
ema = 0.9
[action_conditioned]
epochs = 2
batch_size = 2
precision = "float32"
lr = 0.001
start_lr = 0.0002
final_lr = 0.0001
warmup_epochs = 1
anneal_epochs = 1
auto_steps = 2
weight_decay = 0.02
""")
    rng = np.random.default_rng(42)
    for split in ("train", "val"):
        states = rng.normal(size=(6, 7)).astype(np.float32)
        row = {}
        for key, array in (
            ("video", rng.integers(256, size=(6, 16, 16, 3), dtype=np.uint8)),
            ("states", states), ("actions", np.diff(states, axis=0)),
        ):
            row[key] = f"{split}-{key}.npy"
            np.save(tmp_path / row[key], array)
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(row) + "\n")

    def run(stage, output, *extra):
        argv = ["vjepa2-train", stage, "--device", "cpu", "--seed", "17", "--config", config,
                "--train", tmp_path / "train.jsonl", "--val", tmp_path / "val.jsonl",
                "--output", output, *extra]
        monkeypatch.setattr(sys, "argv", list(map(str, argv)))
        cli.main()

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield run
    finally:
        torch.set_num_threads(threads)


def test_epoch_resume_and_inference_export(tmp_path, monkeypatch, tiny_run):
    encoder_file = tmp_path / "pretrain-continuous" / "target_encoder.safetensors"
    for stage in ("pretrain", "ac"):
        uninterrupted = tmp_path / f"{stage}-continuous"
        resumed = tmp_path / f"{stage}-resumed"
        init_args = ("--encoder", encoder_file) if stage == "ac" else ()
        tiny_run(stage, uninterrupted, *init_args)

        # Interrupt at the first opportunity after the epoch-one atomic save.
        original_run_epoch = engine.run_epoch
        checkpoint = resumed / "last.pt"

        def interrupt_after_save(*args, **kwargs):
            if checkpoint.exists():
                raise KeyboardInterrupt
            return original_run_epoch(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(engine, "run_epoch", interrupt_after_save)
            with pytest.raises(KeyboardInterrupt):
                tiny_run(stage, resumed, *init_args)
        epoch_one = torch.load(checkpoint, weights_only=True)
        assert len(epoch_one["history"]) == 1
        tiny_run(stage, resumed, "--resume")

        reference = torch.load(uninterrupted / "last.pt", weights_only=True)
        restored = torch.load(checkpoint, weights_only=True)
        assert restored["history"] == reference["history"]
        assert [row["epoch"] for row in restored["history"]] == [1, 2]
        assert [row["optimizer_steps"] for row in restored["history"]] == [2, 2]
        assert json.loads((resumed / "metrics.json").read_text()) == reference["history"]
        assert restored["model"].keys() == reference["model"].keys()
        for key, value in restored["model"].items():
            assert torch.equal(value, reference["model"][key]), key
        # Ensure a real optimizer step and (for pretraining) a teacher update occurred.
        prefixes = ("encoder.", "teacher.", "predictor.") if stage == "pretrain" else ("predictor.",)
        for prefix in prefixes:
            assert any(not torch.equal(value, epoch_one["model"][key])
                       for key, value in restored["model"].items() if key.startswith(prefix))

    model = VJEPA2AC(device="cpu", weights=tmp_path / "ac-resumed" / "vjepa2_ac.safetensors")
    initial = np.load(tmp_path / "val-video.npy")[0]
    pose = np.load(tmp_path / "val-states.npy")[0]
    actions = np.load(tmp_path / "val-actions.npy")[:2]
    z = model.encode(initial)
    future = model.predict(z, pose, actions)
    assert z.shape == (1, 16, 32) and future.shape == (2, 16, 32)
    assert torch.isfinite(z).all() and torch.isfinite(future).all()
    assert not torch.equal(future[0], future[1])


def test_torchrun_two_rank_resume_and_exact_validation(tmp_path, tiny_run):
    import os
    from pathlib import Path
    import subprocess
    from safetensors.torch import load_file

    config = tmp_path / "tiny.toml"
    settings = config.read_text().replace("num_mask_tokens = 2", "num_mask_tokens = 6")
    for section in ("encoder", "masked_predictor", "action_predictor"):
        settings = settings.replace(f"[{section}]\n", f"[{section}]\nuse_activation_checkpointing = true\n")
    config.write_text(settings)
    # Pretraining has one validation clip on rank 0 and none on rank 1.
    # AC has two validation clips, one on each rank.
    for key in ("video", "actions", "states"):
        path = tmp_path / f"val-{key}.npy"
        np.save(path, np.load(path)[:3 if key == "actions" else 4])

    worker = Path(__file__).with_name("ddp_worker.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for stage, export_name in (("pretrain", "target_encoder.safetensors"), ("ac", "vjepa2_ac.safetensors")):
        complete = tmp_path / stage
        restarted = tmp_path / (stage + "-resume")
        restarted.mkdir()
        prefix = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                  str(worker), stage, "--device", "cpu", "--train", str(tmp_path / "train.jsonl"),
                  "--val", str(tmp_path / "val.jsonl"), "--config", str(config), "--seed", "31"]
        initial = ["--encoder", str(tmp_path / "pretrain" / "target_encoder.safetensors")] if stage == "ac" else []
        subprocess.run(prefix + ["--output", str(complete), *initial], check=True, timeout=100,
                       env={**env, "TEST_FIRST_CHECKPOINT": str(restarted / "last.pt")})
        first = torch.load(restarted / "last.pt", weights_only=True)
        assert len(first["history"]) == 1
        assert first["world_size"] == len(first["rank_rng"]) == 2
        assert not torch.equal(first["rank_rng"][0]["torch"], first["rank_rng"][1]["torch"])
        subprocess.run(prefix + ["--output", str(restarted), "--resume"], check=True, timeout=100, env=env)
        full = torch.load(complete / "last.pt", weights_only=True)
        resumed = torch.load(restarted / "last.pt", weights_only=True)
        assert full["history"] == resumed["history"]
        assert [x["validation"]["samples"] for x in full["history"]] == [1 if stage == "pretrain" else 2] * 2
        assert [x["train"]["samples"] for x in full["history"]] == [4, 4]
        assert [x["optimizer_steps"] for x in full["history"]] == [1, 1]
        assert all(torch.equal(value, resumed["model"][key]) for key, value in full["model"].items())
        written = load_file(str(restarted / export_name))
        reference = load_file(str(complete / export_name))
        assert all(torch.equal(value, reference[key]) for key, value in written.items())
