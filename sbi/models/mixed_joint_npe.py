"""Structured joint NPE for nine positive core and four zero-inflated leak parameters."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Bernoulli, Normal

from nflows.distributions.normal import StandardNormal
from nflows.flows.base import Flow
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from nflows.transforms.base import CompositeTransform
from nflows.transforms.permutations import ReversePermutation

from sbi.models.multimodal_encoder import MaskedMultimodalEncoder


@dataclass(frozen=True)
class MixedLogProb:
    total: torch.Tensor
    core: torch.Tensor
    presence: torch.Tensor
    severity: torch.Tensor
    presence_terms: torch.Tensor
    severity_terms: torch.Tensor


class StructuredMixedJointNPE(nn.Module):
    """A 9D conditional flow followed by four sequential hurdle heads.

    Earlier leak presence/severity values condition later heads, preserving a
    joint autoregressive distribution instead of four conditionally independent
    marginal hurdle models.
    """

    def __init__(
        self,
        *,
        leak_transform_mean: torch.Tensor | None = None,
        leak_transform_std: torch.Tensor | None = None,
        leak_positive_min: torch.Tensor | None = None,
        leak_upper: torch.Tensor | None = None,
        context_dim: int = 64,
        hidden_dim: int = 96,
        transforms: int = 3,
    ) -> None:
        super().__init__()
        self.encoder = MaskedMultimodalEncoder(embedding_dim=context_dim)
        layers = []
        for _ in range(transforms):
            layers.extend((
                MaskedAffineAutoregressiveTransform(
                    features=9,
                    hidden_features=hidden_dim,
                    context_features=context_dim,
                    num_blocks=2,
                    use_residual_blocks=True,
                    random_mask=False,
                ),
                ReversePermutation(features=9),
            ))
        self.core_flow = Flow(
            CompositeTransform(layers), StandardNormal([9]), embedding_net=nn.Identity()
        )
        self.leak_heads = nn.ModuleList()
        for leak_index in range(4):
            input_dim = context_dim + 9 + 2 * leak_index
            self.leak_heads.append(nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 3),
            ))
        mean = torch.zeros(4) if leak_transform_mean is None else leak_transform_mean.float()
        std = torch.ones(4) if leak_transform_std is None else leak_transform_std.float()
        lower = torch.zeros(4) if leak_positive_min is None else leak_positive_min.float()
        upper = torch.ones(4) if leak_upper is None else leak_upper.float()
        self.register_buffer("leak_transform_mean", mean)
        self.register_buffer("leak_transform_std", std)
        self.register_buffer("leak_positive_min", lower)
        self.register_buffer("leak_upper", upper)

    def context(
        self,
        waveform: torch.Tensor,
        scalars: torch.Tensor,
        waveform_mask: torch.Tensor,
        scalar_mask: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.encoder(waveform, scalars, waveform_mask, scalar_mask, modality_mask)

    def log_prob_parts(
        self,
        core: torch.Tensor,
        leaks: torch.Tensor,
        waveform: torch.Tensor,
        scalars: torch.Tensor,
        waveform_mask: torch.Tensor,
        scalar_mask: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> MixedLogProb:
        context = self.context(waveform, scalars, waveform_mask, scalar_mask, modality_mask)
        core_lp = self.core_flow.log_prob(core, context=context)
        presence_lp = torch.zeros_like(core_lp)
        severity_lp = torch.zeros_like(core_lp)
        presence_terms: list[torch.Tensor] = []
        severity_terms: list[torch.Tensor] = []
        previous: list[torch.Tensor] = []
        for index, head in enumerate(self.leak_heads):
            output = head(torch.cat((context, core, *previous), dim=1))
            logit, location, raw_scale = output.unbind(dim=1)
            present = leaks[:, index] > 0
            presence_term = Bernoulli(logits=logit).log_prob(present.float())
            presence_lp = presence_lp + presence_term
            unit = (
                (leaks[:, index] - self.leak_positive_min[index])
                / (self.leak_upper[index] - self.leak_positive_min[index])
            ).clamp(1e-6, 1 - 1e-6)
            transformed_severity = torch.logit(unit)
            normalized_severity = (
                transformed_severity - self.leak_transform_mean[index]
            ) / self.leak_transform_std[index]
            scale = torch.nn.functional.softplus(raw_scale) + 1e-3
            conditional_lp = Normal(location, scale).log_prob(normalized_severity)
            severity_term = torch.where(present, conditional_lp, torch.zeros_like(conditional_lp))
            severity_lp = severity_lp + severity_term
            presence_terms.append(presence_term)
            severity_terms.append(severity_term)
            previous.extend((present.float().unsqueeze(1), torch.where(
                present, normalized_severity, torch.zeros_like(normalized_severity)
            ).unsqueeze(1)))
        total = core_lp + presence_lp + severity_lp
        return MixedLogProb(
            total, core_lp, presence_lp, severity_lp,
            torch.stack(presence_terms, dim=1), torch.stack(severity_terms, dim=1),
        )

    def log_prob(self, *args: torch.Tensor) -> torch.Tensor:
        return self.log_prob_parts(*args).total

    def presence_logits(
        self,
        core: torch.Tensor,
        leaks: torch.Tensor,
        waveform: torch.Tensor,
        scalars: torch.Tensor,
        waveform_mask: torch.Tensor,
        scalar_mask: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced logits used only to fit calibration-split temperatures."""
        context = self.context(waveform, scalars, waveform_mask, scalar_mask, modality_mask)
        previous: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        for index, head in enumerate(self.leak_heads):
            output = head(torch.cat((context, core, *previous), dim=1))
            logit = output[:, 0]
            present = leaks[:, index] > 0
            unit = (
                (leaks[:, index] - self.leak_positive_min[index])
                / (self.leak_upper[index] - self.leak_positive_min[index])
            ).clamp(1e-6, 1 - 1e-6)
            normalized = (torch.logit(unit) - self.leak_transform_mean[index]) / self.leak_transform_std[index]
            logits.append(logit)
            previous.extend((present.float().unsqueeze(1), torch.where(
                present, normalized, torch.zeros_like(normalized)
            ).unsqueeze(1)))
        return torch.stack(logits, dim=1)

    def severity_parameters(
        self,
        core: torch.Tensor,
        leaks: torch.Tensor,
        waveform: torch.Tensor,
        scalars: torch.Tensor,
        waveform_mask: torch.Tensor,
        scalar_mask: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced normalized-severity Normal parameters for calibration."""
        context = self.context(waveform, scalars, waveform_mask, scalar_mask, modality_mask)
        previous: list[torch.Tensor] = []
        locations: list[torch.Tensor] = []
        scales: list[torch.Tensor] = []
        for index, head in enumerate(self.leak_heads):
            output = head(torch.cat((context, core, *previous), dim=1))
            _, location, raw_scale = output.unbind(dim=1)
            present = leaks[:, index] > 0
            unit = (
                (leaks[:, index] - self.leak_positive_min[index])
                / (self.leak_upper[index] - self.leak_positive_min[index])
            ).clamp(1e-6, 1 - 1e-6)
            normalized = (torch.logit(unit) - self.leak_transform_mean[index]) / self.leak_transform_std[index]
            locations.append(location)
            scales.append(torch.nn.functional.softplus(raw_scale) + 1e-3)
            previous.extend((present.float().unsqueeze(1), torch.where(
                present, normalized, torch.zeros_like(normalized)
            ).unsqueeze(1)))
        return torch.stack(locations, dim=1), torch.stack(scales, dim=1)

    def sample(
        self,
        count: int,
        waveform: torch.Tensor,
        scalars: torch.Tensor,
        waveform_mask: torch.Tensor,
        scalar_mask: torch.Tensor,
        modality_mask: torch.Tensor,
        presence_temperature: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return normalized-log core plus physical leak values as ``[B, S, 13]``."""
        context = self.context(waveform, scalars, waveform_mask, scalar_mask, modality_mask)
        core = self.core_flow.sample(count, context=context)
        batch = core.shape[0]
        expanded_context = context[:, None, :].expand(batch, count, -1).reshape(batch * count, -1)
        flat_core = core.reshape(batch * count, 9)
        previous: list[torch.Tensor] = []
        leak_samples: list[torch.Tensor] = []
        for index, head in enumerate(self.leak_heads):
            output = head(torch.cat((expanded_context, flat_core, *previous), dim=1))
            logit, location, raw_scale = output.unbind(dim=1)
            if presence_temperature is not None:
                logit = logit / presence_temperature[index].to(logit)
            present = Bernoulli(logits=logit).sample()
            scale = torch.nn.functional.softplus(raw_scale) + 1e-3
            normalized = Normal(location, scale).sample()
            transformed = normalized * self.leak_transform_std[index] + self.leak_transform_mean[index]
            physical = (
                self.leak_positive_min[index]
                + torch.sigmoid(transformed) * (self.leak_upper[index] - self.leak_positive_min[index])
            ) * present
            leak_samples.append(physical.unsqueeze(1))
            previous.extend((present.unsqueeze(1), (normalized * present).unsqueeze(1)))
        leaks = torch.cat(leak_samples, dim=1).reshape(batch, count, 4)
        return torch.cat((core, leaks), dim=2)
