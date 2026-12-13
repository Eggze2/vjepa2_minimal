"""CPU tests for the DROID predictor without a proprioceptive token."""

import numpy as np
import torch
from torch.nn import functional as F

from vjepa2.checkpoints import save_inference_weights
from vjepa2.convert_jepa_wms import load_module
from vjepa2.models import ActionConditionedPredictor, VisionEncoder
from vjepa2.world_model import VJEPA2AC


def test_droid_action_only_history_is_causal():
    torch.manual_seed(18)
    predictor = ActionConditionedPredictor(48, 48, depth=2, num_heads=4, grid_size=2, use_proprio=False)
    assert not any(key.startswith(("state_encoder.", "extrinsics_encoder.")) for key in predictor.state_dict())
    frames = torch.randn(2, 8, 48)
    actions = torch.randn(2, 2, 7)
    original = predictor(frames, actions)
    assert original.shape == frames.shape
    assert torch.equal(original, predictor(frames, actions, torch.randn_like(actions)))
    actions[:, 1, 6] += 1
    changed = predictor(frames, actions)
    assert torch.equal(original[:, :4], changed[:, :4])
    assert not torch.equal(original[:, 4:], changed[:, 4:])


def test_droid_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(2)
    architecture = {
        "crop_size": 8, "unit_range": True,
        "encoder": dict(embed_dim=48, depth=2, num_heads=4, patch_size=4, use_sdpa=False),
        "predictor": dict(embed_dim=48, predictor_embed_dim=48, depth=2, num_heads=4,
                          grid_size=2, use_proprio=False),
    }
    encoder = VisionEncoder(**architecture["encoder"])
    predictor = ActionConditionedPredictor(**architecture["predictor"])
    for key, prefix, module in (("encoder", "module.backbone.", encoder), ("predictor", "module.", predictor)):
        path = tmp_path / f"{key}.pt"
        torch.save({key: {prefix + k: v for k, v in module.state_dict().items()}}, path)
        load_module(module, path, key, prefix)

    path = tmp_path / "model.safetensors"
    save_inference_weights(path, architecture, encoder, predictor)
    model = VJEPA2AC("cpu", path)
    rgb = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    pixels = torch.from_numpy(rgb).float() / 255
    pixels = (pixels - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
    clip = pixels.permute(2, 0, 1)[None, :, None].repeat(1, 1, 2, 1, 1)
    expected = F.layer_norm(encoder.half().float()(clip), (48,))
    z = model.encode(rgb)
    assert torch.equal(z, expected)
    commands = torch.randn(2, 2, 7)
    first = model.predict(z, None, commands[:, 0])
    history = torch.stack((z.expand_as(first), first), dim=1)
    prediction = model.predict_history(history, commands)
    direct = predictor.half().float()(history.flatten(1, 2), commands)
    assert torch.equal(prediction, F.layer_norm(direct[:, -4:], (48,))[:, None])
