"""Instrument the actual torchrun CLI to retain the first completed epoch in an isolated test."""
import os
from pathlib import Path
import shutil

import torch
from vjepa2.training import cli


if __name__ == "__main__":
    save = torch.save
    export = cli.save_inference_weights

    def save_checkpoint(payload, path, *args, **kwargs):
        save(payload, path, *args, **kwargs)
        if isinstance(payload, dict) and "history" in payload:
            assert int(os.environ["RANK"]) == 0
            if len(payload["history"]) == 1 and os.environ.get("TEST_FIRST_CHECKPOINT"):
                shutil.copyfile(path, Path(os.environ["TEST_FIRST_CHECKPOINT"]))

    def export_checkpoint(*args, **kwargs):
        assert int(os.environ["RANK"]) == 0
        export(*args, **kwargs)

    torch.save = save_checkpoint
    cli.save_inference_weights = export_checkpoint
    cli.main()
