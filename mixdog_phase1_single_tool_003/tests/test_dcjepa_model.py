from math import exp, log

import pytest
import torch

from mixdog_phase1_single_tool_003.core.dc_jepa import DCJEPA, dc_jepa_loss


@torch.no_grad()
def test_episode_shape_and_full_batch_standardization():
    model = DCJEPA(32, 3)
    obs = torch.randn(4, 6, 48, generator=torch.Generator().manual_seed(17))
    actions = (torch.arange(20) % 3).reshape(4, 5)
    z = model(obs)
    terms = dc_jepa_loss(z, actions, *model.operators(), model.decay_parameters())

    assert z.shape == (4, 6)
    torch.testing.assert_close(z.mean(), torch.tensor(0.0), atol=2e-6, rtol=0)
    torch.testing.assert_close(z.square().mean(), torch.tensor(1.0))
    assert terms.rollout_mse.shape == (3,)
    assert terms.total.ndim == 0
    assert terms.total.isfinite()


@pytest.mark.parametrize("scale", [2.5, -2.5])
@torch.no_grad()
def test_loss_invariant_under_output_affine_reparameterization(scale):
    model = DCJEPA(32, 3).double()
    obs = torch.randn(4, 6, 48, dtype=torch.float64, generator=torch.Generator().manual_seed(19))
    actions = (torch.arange(20) % 3).reshape(4, 5)
    model.shift.copy_(torch.tensor([-0.4, 0.3, 0.15]))

    def evaluate():
        return dc_jepa_loss(model(obs), actions, *model.operators(), model.decay_parameters())

    original = evaluate()
    model.head.parametrizations.weight.original0.mul_(scale)
    model.head.bias.mul_(scale).add_(0.75)
    if scale < 0:
        model.shift.neg_()

    torch.testing.assert_close(evaluate(), original)


@torch.no_grad()
def test_ep_ac_centers_by_action_then_compares_only_within_episode():
    dtype = torch.float64
    z = torch.tensor([[0, 1, 3, 5], [1, 2, 4, 9]], dtype=dtype)
    a = torch.tensor([[0, 1, 0], [1, 0, 1]])
    terms = dc_jepa_loss(z, a, z.new_tensor([1, 0.5]), z.new_tensor([1, -1]), tau=1)

    targets = ((-7/3, -5/3, 5/3), (-8/3, 2/3, 13/3))
    predictions = ((-7/3, -31/6, 2/3), (-31/6, -1/3, -11/3))
    losses = []
    for ys, ps in zip(targets, predictions, strict=True):
        for observed, prediction in zip(ys, ps, strict=True):
            scores = [exp(-(candidate - prediction)**2 / 2) for candidate in ys]
            losses.append(log(sum(scores)) + (observed - prediction)**2 / 2)
    assert float(terms.state_nce) == pytest.approx(sum(losses) / 6)


@torch.no_grad()
def test_exact_action_echo_has_no_state_contrast_advantage():
    a = torch.tensor([[0, 1, 0], [1, 1, 0]])
    z = torch.cat((torch.zeros(2, 1), a.float() * 2 - 1), dim=1)
    terms = dc_jepa_loss(z, a, z.new_tensor([1.2, 0.8]), z.new_tensor([0.5, -1]))
    assert float(terms.state_nce) == pytest.approx(log(3))


@torch.no_grad()
def test_rollout_weights_and_decay_excludes_output_gauge_and_operators():
    z = torch.zeros(1, 4)
    a = torch.zeros(1, 3, dtype=torch.long)
    terms = dc_jepa_loss(z, a, z.new_ones(1), z.new_ones(1), lambda_nce=0)
    assert float(terms.total) == 1 + 0.5 * 4 + 0.25 * 9
    assert float(dc_jepa_loss(z, a, z.new_ones(1), z.new_ones(1), lambda_nce=0, k_roll=1).total) == 1

    model = DCJEPA(32, 1)
    for p in model.parameters():
        p.fill_(1)
    decay = dc_jepa_loss(z, a, *model.operators(), model.decay_parameters(), weight_decay=2).decay
    model.alpha.fill_(20)
    model.shift.fill_(20)
    model.head.bias.fill_(20)
    model.head.parametrizations.weight.original0.fill_(20)
    model.head.parametrizations.weight.original1.fill_(20)
    revised = dc_jepa_loss(z, a, *model.operators(), model.decay_parameters(), weight_decay=2).decay
    assert float(decay) == float(revised) == (32 * 15 + 32 + 96 * 32 + 32)
