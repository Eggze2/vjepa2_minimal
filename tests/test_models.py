import torch

from vjepa2.models import ActionConditionedPredictor, MaskedFeaturePredictor, VisionEncoder


def test_visible_tubelets_exclude_hidden_pixels_before_attention():
    torch.manual_seed(31)
    encoder = VisionEncoder(embed_dim=48, depth=2, num_heads=4, patch_size=4, tubelet_size=2)
    video = torch.randn(2, 3, 4, 8, 12)
    visible = torch.tensor([[10, 2, 0, 7], [9, 6, 1, 3]])
    keep = torch.zeros(2, 12, dtype=torch.bool).scatter_(1, visible, True).view(2, 2, 2, 3)
    keep = keep.repeat_interleave(2, 1).repeat_interleave(4, 2).repeat_interleave(4, 3)
    changed = torch.where(keep.unsqueeze(1), video, torch.randn_like(video))
    context = encoder(video, visible)
    assert encoder(video).shape == (2, 12, 48)
    assert torch.equal(encoder(changed, visible), context)
    torch.testing.assert_close(encoder(video, visible.flip(1)), context.flip(1))


def test_mask_predictions_follow_requested_order_and_mask_type():
    torch.manual_seed(13)
    predictor = MaskedFeaturePredictor(48, 48, depth=2, num_heads=4, num_mask_tokens=2)
    visible = torch.tensor([[7, 0, 2, 5], [3, 1, 5, 6]])
    target = torch.tensor([[1, 4, 3], [0, 4, 7]])
    context = torch.randn(2, 4, 48, requires_grad=True)
    with torch.no_grad():
        predictor.mask_tokens[1].normal_(std=.02)
    result = predictor(context, visible, target, (2, 2, 2), mask_index=1)
    reordered = predictor(context.flip(1), visible.flip(1), target.flip(1), (2, 2, 2), 1)
    torch.testing.assert_close(reordered, result.flip(1))
    other_type = predictor(context, visible, target, (2, 2, 2), mask_index=0)
    assert not torch.allclose(result, other_type)
    result.square().mean().backward()
    assert context.grad.abs().sum() > 0
    assert predictor.mask_tokens[1].grad.abs().sum() > 0
    assert predictor.mask_tokens[0].grad is None


def test_action_predictions_are_causal_across_frames():
    torch.manual_seed(18)
    predictor = ActionConditionedPredictor(48, 48, depth=2, num_heads=4, grid_size=2)
    patches = torch.randn(2, 12, 48)
    commands = torch.randn(2, 3, 7)
    poses = torch.randn_like(commands)
    original = predictor(patches, commands, poses)
    patches[:, 8:] += torch.randn_like(patches[:, 8:])
    commands[:, 2] += 1
    poses[:, 2] -= 1
    changed = predictor(patches, commands, poses)
    torch.testing.assert_close(changed[:, :8], original[:, :8], atol=0, rtol=0)
    assert not torch.allclose(changed[:, 8:], original[:, 8:])


def test_per_block_checkpoint_recomputes_training_and_preserves_gradients(monkeypatch):
    from copy import deepcopy
    from vjepa2.models import transformer

    torch.manual_seed(8)
    clip = torch.randn(2, 3, 4, 8, 8)
    observed = torch.tensor([[0, 3, 7], [5, 6, 2]])
    predicted = torch.tensor([[5, 2], [4, 3]])
    features = torch.randn(2, 3, 24)
    history = torch.randn(2, 8, 24)
    actions, poses = torch.randn(2, 2, 7), torch.randn(2, 2, 7)
    cases = [
        (VisionEncoder(24, 2, 2, patch_size=4), (clip, observed)),
        (MaskedFeaturePredictor(24, 24, 2, 2), (features, observed, predicted, (2, 2, 2))),
        (ActionConditionedPredictor(24, 24, 2, 2, 2), (history, actions, poses)),
    ]
    wraps = []
    checkpoint = transformer.checkpoint
    def track(block, *args, **kwargs):
        wraps.append(kwargs["use_reentrant"])
        return checkpoint(block, *args, **kwargs)
    monkeypatch.setattr(transformer, "checkpoint", track)

    for plain, inputs in cases:
        model = deepcopy(plain)
        model.use_activation_checkpointing = True
        wraps.clear()
        actual, expected = model(*inputs), plain(*inputs)
        assert wraps == [False, False]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().mean().backward()
        expected.square().mean().backward()
        for parameter, reference in zip(model.parameters(), plain.parameters()):
            if reference.grad is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)
        wraps.clear()
        with torch.no_grad():
            model(*inputs)
        model.eval()(*inputs)
        assert wraps == []
