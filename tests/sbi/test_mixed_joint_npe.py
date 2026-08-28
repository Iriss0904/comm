import torch

from sbi.models.mixed_joint_npe import StructuredMixedJointNPE


def _observations(batch: int = 4) -> tuple[torch.Tensor, ...]:
    waveform = torch.randn(batch, 3, 128)
    scalars = torch.randn(batch, 12)
    waveform_mask = torch.tensor([[True, True, False]] * batch)
    scalar_mask = torch.tensor([[True] * 8 + [False] * 4] * batch)
    modality_mask = torch.tensor([[True, True, True, False]] * batch)
    return waveform, scalars, waveform_mask, scalar_mask, modality_mask


def test_mixed_joint_log_prob_is_finite_and_decomposes() -> None:
    model = StructuredMixedJointNPE(
        leak_transform_mean=torch.tensor([-2.0, -2.2, -2.4, -2.6]),
        leak_transform_std=torch.ones(4),
        leak_positive_min=torch.tensor([.001, .001, .0005, .0005]),
        leak_upper=torch.tensor([.1, .1, .1, .1]),
        transforms=2,
    )
    core = torch.randn(4, 9)
    leaks = torch.tensor([
        [0.0, 0.01, 0.0, 0.02],
        [0.01, 0.0, 0.03, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.01, 0.02, 0.03, 0.04],
    ])
    parts = model.log_prob_parts(core, leaks, *_observations())
    assert parts.total.shape == (4,)
    assert torch.isfinite(parts.total).all()
    torch.testing.assert_close(parts.total, parts.core + parts.presence + parts.severity)
    (-parts.total.mean()).backward()
    assert all(parameter.grad is not None for parameter in model.parameters() if parameter.requires_grad)


def test_mixed_joint_sampler_returns_exact_zero_mass_and_13_dimensions() -> None:
    torch.manual_seed(7)
    model = StructuredMixedJointNPE(transforms=2)
    draws = model.sample(32, *_observations(batch=3))
    assert draws.shape == (3, 32, 13)
    assert torch.isfinite(draws).all()
    assert torch.all(draws[:, :, 9:] >= 0)
    assert torch.any(draws[:, :, 9:] == 0)
    assert torch.any(draws[:, :, 9:] > 0)


def test_presence_logits_and_temperature_conditioned_sampling_are_finite() -> None:
    model = StructuredMixedJointNPE(transforms=2)
    core = torch.randn(4, 9)
    leaks = torch.tensor([[0.0, .01, 0.0, .02]] * 4)
    observations = _observations()
    logits = model.presence_logits(core, leaks, *observations)
    assert logits.shape == (4, 4)
    assert torch.isfinite(logits).all()
    locations, scales = model.severity_parameters(core, leaks, *observations)
    assert locations.shape == scales.shape == (4, 4)
    assert torch.isfinite(locations).all() and torch.all(scales > 0)
    draws = model.sample(8, *observations, presence_temperature=torch.tensor([.7, 1.0, 1.4, 2.0]))
    assert draws.shape == (4, 8, 13)
    assert torch.isfinite(draws).all()
