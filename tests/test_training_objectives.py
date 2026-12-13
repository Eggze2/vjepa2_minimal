import torch
from torch.nn import functional as F

from vjepa2.models import ActionConditionedPredictor, MaskedFeaturePredictor, VisionEncoder
from vjepa2.training.action_conditioned import ActionConditionedTraining
from vjepa2.training.masking import BlockMask, sample_masks
from vjepa2.training.pretrain import MaskedPretraining


def small_encoder():
    return VisionEncoder(embed_dim=32, depth=1, num_heads=2, patch_size=4, tubelet_size=2)


def test_target_cuboid_and_context_indices():
    grid = (4, 6, 6)
    spec = BlockMask(1, (0.25, 0.25), (0.5, 0.5), (1.0, 1.0))
    (visible, target), = sample_masks(grid, 4, [spec], generator=torch.Generator().manual_seed(7))
    for v, t in zip(visible, target):
        torch.testing.assert_close(torch.cat((v, t)).sort().values, torch.arange(144))
        sizes = [c.max() - c.min() + 1 for c in torch.unravel_index(t, grid)]
        assert sizes == [2, 3, 3] and t.numel() == 18


def test_masked_targets_and_ema_after_optimizer_step():
    torch.manual_seed(7)
    objective = MaskedPretraining(
        small_encoder(), MaskedFeaturePredictor(32, 32, depth=1, num_heads=2, num_mask_tokens=2)
    )
    video = torch.randn(2, 3, 4, 16, 16)
    grid = (2, 4, 4)
    masks = sample_masks(grid, video.size(0))
    with torch.no_grad():
        targets = F.layer_norm(objective.teacher(video), (32,))
        expected = []
        for i, (visible, target) in enumerate(masks):
            context = objective.encoder(video, visible)
            pred = objective.predictor(context, visible, target, grid, i)
            labels = targets[torch.arange(2)[:, None], target]
            expected.append((pred - labels).abs().mean())
    opt = torch.optim.SGD(objective.parameters(), lr=0.1)
    loss = objective(video, masks)["loss"]
    torch.testing.assert_close(loss, torch.stack(expected).mean())
    loss.backward()
    assert all(p.grad is None for p in objective.teacher.parameters())
    assert all(token.grad.abs().sum() > 0 for token in objective.predictor.mask_tokens)
    teacher_param = objective.teacher.patch_embed.proj.weight
    before = teacher_param.clone()
    opt.step()
    assert torch.equal(teacher_param, before)
    student_param = objective.encoder.patch_embed.proj.weight
    assert not torch.equal(student_param, before)
    objective.update_teacher(0.75)
    torch.testing.assert_close(teacher_param, 0.75 * before + 0.25 * student_param)


def test_frozen_frame_targets_and_recursive_gradient():
    torch.manual_seed(11)
    objective = ActionConditionedTraining(
        small_encoder(), ActionConditionedPredictor(32, 32, depth=1, num_heads=2, grid_size=2),
        auto_steps=3,
    )
    video = torch.randn(2, 3, 4, 8, 8)
    actions, states = torch.randn(2, 3, 7), torch.randn(2, 4, 7)
    with torch.no_grad():
        observations = []
        for frame in video.unbind(2):
            clip = torch.stack((frame, frame), dim=2)
            observations.append(F.layer_norm(objective.encoder(clip), (32,)))
        targets = torch.stack(observations, dim=1)
        torch.testing.assert_close(objective.encode_frames(video), targets)

    calls = []
    handle = objective.predictor.register_forward_hook(lambda model, args, out: calls.append((args, out)))
    losses = objective(video, actions, states)
    handle.remove()
    assert len(calls) == 3
    for (history, seen_actions, seen_states), count in zip((args for args, _ in calls), (3, 2, 3)):
        torch.testing.assert_close(seen_actions, actions[:, :count])
        torch.testing.assert_close(seen_states, states[:, :count])
        assert history.size(1) == 4 * count
    outputs = [F.layer_norm(out, (32,)).unflatten(1, (-1, 4)) for _, out in calls]
    recursive = torch.cat((outputs[0][:, :1], outputs[1][:, -1:], outputs[2][:, -1:]), dim=1)
    torch.testing.assert_close(losses["teacher_forcing_loss"], (outputs[0] - targets[:, 1:]).abs().mean())
    torch.testing.assert_close(losses["rollout_loss"], (recursive - targets[:, 1:]).abs().mean())

    # The third prediction's graph reaches the first teacher-forced prediction.
    final = calls[-1][1][:, -4:]
    first_grads, = torch.autograd.grad(final.square().sum(), calls[0][1], retain_graph=True)
    assert first_grads[:, :4].abs().sum() > 0
    assert first_grads[:, 4:].count_nonzero() == 0
    losses["loss"].backward()
    assert all(p.grad is None for p in objective.encoder.parameters())
    assert objective.predictor.action_encoder.weight.grad.abs().sum() > 0
