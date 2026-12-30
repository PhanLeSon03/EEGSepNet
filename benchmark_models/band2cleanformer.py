"""Band2CleanFormer (Ulziisaikhan et al., Biomed. Signal Process. Control 119 (2026) 109860), re-implemented.

The paper publishes no code; this follows its description (Section 3.5, Fig. 8):
    1. FFT band split of the contaminated segment into Delta (0-4 Hz), Theta (4-8), Alpha (8-13), Beta (13-30),
       Gamma (30-50) and High-Frequency (50 Hz to Nyquist) by binary masks and inverse FFT -> input [B, 6, T]
    2. CNN encoder: two 1D convolutions with BatchNorm and ReLU (the second residual) to d = 64 channels,
       keeping the time resolution
    3. sinusoidal positional encoding
    4. Transformer encoder (self-attention over time on features computed jointly from all bands)
    5. light convolutional reconstruction head -> [B, 1, T]
Sizes not given in the paper (d = 64, 3 layers, 4 heads, feed-forward 256, kernel 3) are chosen so that the
model has 169,985 parameters, close to the 172,017 the paper reports.
"""

import math

import torch
import torch.nn as nn

BAND_EDGES_HZ = [0.0, 4.0, 8.0, 13.0, 30.0, 50.0]


class Band2CleanFormer(nn.Module):
    def __init__(self, signal_length: int = 512, fs: float = 256.0, model_dim: int = 64, num_layers: int = 3,
                 num_heads: int = 4, feedforward_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        frequencies = torch.fft.rfftfreq(signal_length, d=1.0 / fs)
        band_masks = []
        for band_index, lower_edge in enumerate(BAND_EDGES_HZ):
            if band_index + 1 < len(BAND_EDGES_HZ):
                upper_edge = BAND_EDGES_HZ[band_index + 1]
                band_masks.append((frequencies >= lower_edge) & (frequencies < upper_edge))
            else:
                band_masks.append(frequencies >= lower_edge)
        # [6, F]: every frequency bin belongs to exactly one band, so the bands add up to the input
        self.register_buffer("band_masks", torch.stack(band_masks, dim=0).float())
        num_bands = len(BAND_EDGES_HZ)

        self.input_layer = nn.Sequential(
            nn.Conv1d(num_bands, model_dim, 3, padding=1),
            nn.BatchNorm1d(model_dim),
            nn.ReLU(),
        )
        self.residual_layer = nn.Sequential(
            nn.Conv1d(model_dim, model_dim, 3, padding=1),
            nn.BatchNorm1d(model_dim),
            nn.ReLU(),
        )
        position = torch.arange(signal_length).unsqueeze(1)
        frequency_scale = torch.exp(torch.arange(0, model_dim, 2) * (-math.log(10000.0) / model_dim))
        positional_encoding = torch.zeros(signal_length, model_dim)
        positional_encoding[:, 0::2] = torch.sin(position * frequency_scale)
        positional_encoding[:, 1::2] = torch.cos(position * frequency_scale)
        self.register_buffer("positional_encoding", positional_encoding.unsqueeze(0))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=num_heads, dim_feedforward=feedforward_dim, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.reconstruction_head = nn.Sequential(
            nn.Conv1d(model_dim, model_dim // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(model_dim // 2, 1, 1),
        )

    def split_bands(self, noisy: torch.Tensor) -> torch.Tensor:
        """[B, 1, T] -> [B, 6, T] band-limited signals."""
        spectrum = torch.fft.rfft(noisy, dim=-1)
        band_spectra = spectrum * self.band_masks.unsqueeze(0)
        return torch.fft.irfft(band_spectra, n=noisy.size(-1), dim=-1)

    def forward(self, noisy: torch.Tensor) -> dict:
        bands = self.split_bands(noisy)
        features = self.input_layer(bands)
        features = features + self.residual_layer(features)
        tokens = features.transpose(1, 2) + self.positional_encoding[:, :features.size(-1), :]
        tokens = self.transformer(tokens)
        clean_estimate = self.reconstruction_head(tokens.transpose(1, 2))
        return {"y_hat": clean_estimate}
