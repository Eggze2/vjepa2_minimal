"""Run the paper's two training stages and one planning decision on CPU."""
import argparse

import torch

from planning import goal_energy, plan_one_move
from readouts import AttentiveProbe, LanguageProjector
from vjepa2 import VJEPA2
from vjepa2_ac import VJEPA2AC


def example_clip():
    """Two tiny clips, one dot moving right and one moving left, with toy hand logs."""
    batch, frames, size = 2, 6, 64
    video = torch.zeros(batch, 3, frames, size, size)
    states = torch.zeros(batch, frames, 7)
    for clip, direction in enumerate((1, -1)):
        for t in range(frames):
            x = 26 + direction * 4 * t
            video[clip, :, t, 26:38, x:x + 8] = 1.0
            states[clip, t, 0] = direction * 0.02 * t
    # In this toy data only x changes. The other six action entries stay zero.
    actions = states[:, 1:] - states[:, :-1]
    return video, states, actions


def main(rollout_supervision="paper"):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    video, states, actions = example_clip()
    print("Toy video [B,C,T,H,W]:", tuple(video.shape))

    # Stage 1. Only visible patches enter the student encoder; the teacher sees the full clip.
    model = VJEPA2()
    views = model.sample_masks(video)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-4)
    masked_loss = model.pretraining_loss(video, views)
    masked_loss.backward()
    optimizer.step()
    model.update_target_encoder()
    print("Tubelet grid [time,rows,cols]:", model.encoder.grid_shape(video))
    for visible, hidden in views:
        print(f"  visible {visible.size(1):2d} + hidden {hidden.size(1):2d} tokens")
    print(f"Eq. (1) masked feature loss: {masked_loss.item():.4f}")

    # Stage 2 starts with the EMA teacher and a fresh action-conditioned predictor.
    ac = VJEPA2AC(model.target_encoder)
    optimizer = torch.optim.AdamW(ac.predictor.parameters(), lr=3e-4)
    teacher_forcing, rollout = ac.training_losses(video, actions, states, rollout_supervision=rollout_supervision)
    ac_loss = teacher_forcing + rollout                   # Eq. (4)
    ac_loss.backward()
    optimizer.step()
    print(f"Eqs. (2)-(4): {teacher_forcing.item():.4f} + {rollout.item():.4f} = {ac_loss.item():.4f}")

    # Plan from the first observation toward the last. Each frame is encoded independently.
    ac.eval()
    z = ac.encode_frames(video[:1, :, [0, -1]])
    print("Current/goal features [B,T,rows,cols,D]:", tuple(z.shape))
    with torch.no_grad():
        for dx in (-0.02, 0.02):  # Same observation, same goal, two different actions.
            move = torch.zeros(1, 1, 7)
            move[0, 0, 0] = dx
            forecast = ac.predictor(z[:, :1], move, states[:1, :1])[:, 0]
            print(f"Eq. (5) energy for dx={dx:+.2f}: {goal_energy(forecast, z[:, 1]).item():.4f}")
    command = plan_one_move(ac.predictor, z[:, 0], states[:1, 0], z[:, 1], samples=32, elites=5, rounds=3)
    print("CEM action after one toy training update:", [round(v, 4) for v in command[0].tolist()])

    # The other Figure 1 branches reuse the video features independently of robot training.
    with torch.no_grad():
        features = model.target_encoder(video)
        logits = AttentiveProbe(model.encoder.width, num_classes=2)(features)
        language_inputs = LanguageProjector(model.encoder.width, language_width=64)(features)
    print("Fig. 1  classification scores:", tuple(logits.shape))
    print("Fig. 1  visual tokens for a language model:", tuple(language_inputs.shape))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-supervision", choices=["paper", "code"], default="paper",
                        help="Score the final rollout step (paper) or both steps (released trainer).")
    main(parser.parse_args().rollout_supervision)
