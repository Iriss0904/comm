"""Mask-conditioned encoder for waveform and scalar clinical modalities."""
from __future__ import annotations

import torch
from torch import nn

from sbi.models.waveform_encoder import WaveformEncoder


class MaskedMultimodalEncoder(nn.Module):
    """Fuse waveform, scalar values, field masks, and modality masks.

    Mask values are explicit inputs.  Therefore an unobserved scalar is not
    statistically confounded with a physiologically meaningful numerical zero.
    """

    def __init__(
        self,
        *,
        waveform_channels: int = 3,
        scalar_features: int = 12,
        modality_features: int = 4,
        embedding_dim: int = 96,
    ) -> None:
        super().__init__()
        waveform_dim = embedding_dim // 2
        scalar_dim = embedding_dim // 2
        self.waveform_encoder = WaveformEncoder(
            embedding_dim=waveform_dim, input_channels=waveform_channels
        )
        self.scalar_encoder = nn.Sequential(
            nn.Linear(scalar_features * 2 + modality_features, scalar_dim),
            nn.ReLU(),
            nn.Linear(scalar_dim, scalar_dim),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(
                waveform_dim + scalar_dim + waveform_channels + modality_features,
                embedding_dim,
            ),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(
        self,
        waveform: torch.Tensor,
        scalars: torch.Tensor,
        waveform_mask: torch.Tensor,
        scalar_mask: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> torch.Tensor:
        wave_mask = waveform_mask.to(dtype=waveform.dtype)
        scalar_mask_float = scalar_mask.to(dtype=scalars.dtype)
        modality_mask_float = modality_mask.to(dtype=scalars.dtype)
        wave_embedding = self.waveform_encoder(waveform * wave_mask.unsqueeze(-1))
        # Remove encoder bias as a source of information when the entire waveform
        # modality is absent; the fusion network still sees the mask explicitly.
        wave_embedding = wave_embedding * wave_mask.any(dim=1, keepdim=True).to(waveform.dtype)
        scalar_embedding = self.scalar_encoder(
            torch.cat((scalars * scalar_mask_float, scalar_mask_float, modality_mask_float), dim=1)
        )
        return self.fusion(
            torch.cat((wave_embedding, scalar_embedding, wave_mask, modality_mask_float), dim=1)
        )
