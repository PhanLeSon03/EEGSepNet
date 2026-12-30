from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.basic_blocks import ConvBlock, InceptionBlock1D

# order of the output sources
SOURCE_NAMES: List[str] = ["eeg", "eog", "emg", "other"]


@dataclass
class SpecWaveUNetConfig:
    architecture: str = "unet"
    fs: float = 256.0
    signal_length: int = 512
    num_sources: int = 4

    # STFT of the spectral U-Net
    n_fft: int = 64
    hop_length: int = 4

    # channels of the U-Net levels (the number of levels is len(unet_channels) - 1 down-samplings)
    unet_channels: List[int] = field(default_factory=lambda: [32, 48, 64, 96, 128])

    # cross-domain transformer at the bottleneck: blocks of bidirectional cross-attention
    num_transformer_layers: int = 2
    num_attention_heads: int = 4

    dropout: float = 0.1

    # ablation switches
    use_spectrum_branch: bool = True
    use_waveform_branch: bool = True
    use_cross_domain_attention: bool = True
    use_mixture_consistency: bool = True

    # self-attention over the skip features and the bottleneck of each U-Net (MultiStageAttention)
    use_multistage_attention: bool = True
    multistage_attention_channels: int = 64


class EncoderStage(nn.Module):
    """Inception block at one resolution, then strided conv down-sampling to the next level."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.inception = InceptionBlock1D(in_channels, in_channels)
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, feature: torch.Tensor):
        skip_feature = feature + self.dropout(self.inception(feature))
        return skip_feature, self.downsample(skip_feature)


class DecoderStage(nn.Module):
    """Transposed-conv up-sampling, concatenation with the skip feature, ConvBlock and an Inception block."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.upsample = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        self.merge = ConvBlock(2 * out_channels, out_channels, kernel_size=3)
        self.inception = InceptionBlock1D(out_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feature: torch.Tensor, skip_feature: torch.Tensor) -> torch.Tensor:
        upsampled = self.upsample(feature)
        merged = self.merge(torch.cat([upsampled, skip_feature], dim=1))
        return merged + self.dropout(self.inception(merged))


class UNetEncoder1D(nn.Module):
    def __init__(self, num_input_channels: int, channels: List[int], dropout: float):
        super().__init__()
        self.stem = ConvBlock(num_input_channels, channels[0], kernel_size=5)
        self.stages = nn.ModuleList(
            [EncoderStage(channels[i], channels[i + 1], dropout) for i in range(len(channels) - 1)]
        )

    def forward(self, signal: torch.Tensor):
        feature = self.stem(signal)
        skip_features = []
        for stage in self.stages:
            skip_feature, feature = stage(feature)
            skip_features.append(skip_feature)
        return feature, skip_features


class UNetDecoder1D(nn.Module):
    def __init__(self, channels: List[int], dropout: float):
        super().__init__()
        stages = []
        for i in reversed(range(len(channels) - 1)):
            stages.append(DecoderStage(channels[i + 1], channels[i], dropout))
        self.stages = nn.ModuleList(stages)

    def forward(self, feature: torch.Tensor, skip_features: List[torch.Tensor]) -> torch.Tensor:
        for stage, skip_feature in zip(self.stages, reversed(skip_features)):
            feature = stage(feature, skip_feature)
        return feature


class CrossAttentionLayer(nn.Module):
    """Pre-norm cross-attention: query tokens of one domain attend to the tokens of the other domain."""

    def __init__(self, channels: int, cfg: SpecWaveUNetConfig):
        super().__init__()
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=cfg.num_attention_heads,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, query_tokens: torch.Tensor, context_tokens: torch.Tensor) -> torch.Tensor:
        query = self.query_norm(query_tokens)
        context = self.context_norm(context_tokens)
        attended, _ = self.attention(query, context, context, need_weights=False)
        return query_tokens + self.dropout(attended)


class CrossDomainBlock(nn.Module):
    """Bidirectional cross-attention between the domains."""

    def __init__(self, channels: int, cfg: SpecWaveUNetConfig):
        super().__init__()
        self.waveform_cross_attention = CrossAttentionLayer(channels, cfg)
        self.spectral_cross_attention = CrossAttentionLayer(channels, cfg)

    def forward(self, waveform_tokens: torch.Tensor, spectral_tokens: torch.Tensor):
        # both directions use the tokens from before this block
        new_waveform_tokens = self.waveform_cross_attention(waveform_tokens, spectral_tokens)
        new_spectral_tokens = self.spectral_cross_attention(spectral_tokens, waveform_tokens)
        return new_waveform_tokens, new_spectral_tokens


class CrossDomainTransformer(nn.Module):
    """
    Bottleneck of the two U-Nets
    """

    def __init__(self, channels: int, cfg: SpecWaveUNetConfig):
        super().__init__()
        self.blocks = nn.ModuleList(
            [CrossDomainBlock(channels, cfg) for _ in range(cfg.num_transformer_layers)]
        )

    def forward(self, waveform_feature: torch.Tensor, spectral_feature: torch.Tensor):
        # features [B, C, L] -> tokens [B, L, C]
        waveform_tokens = waveform_feature.transpose(1, 2)
        spectral_tokens = spectral_feature.transpose(1, 2)
        for block in self.blocks:
            waveform_tokens, spectral_tokens = block(waveform_tokens, spectral_tokens)
        return waveform_tokens.transpose(1, 2), spectral_tokens.transpose(1, 2)


class MultiStageAttention(nn.Module):
    """
    Self-attention over the tokens of ALL U-Net levels together (the skip features and the bottleneck).
    """

    def __init__(self, level_channels: List[int], finest_length: int, cfg: SpecWaveUNetConfig):
        super().__init__()
        model_channels = cfg.multistage_attention_channels
        self.num_levels = len(level_channels)
        self.level_lengths = [finest_length // (2 ** level_index) for level_index in range(self.num_levels)]
        self.input_projections = nn.ModuleList(
            [nn.Conv1d(channels, model_channels, kernel_size=1) for channels in level_channels]
        )
        self.output_projections = nn.ModuleList(
            [nn.Conv1d(model_channels, channels, kernel_size=1) for channels in level_channels]
        )
        for output_projection in self.output_projections:
            nn.init.zeros_(output_projection.weight)
            nn.init.zeros_(output_projection.bias)
        self.finest_position = nn.Parameter(torch.randn(1, model_channels, finest_length) * 0.02)
        self.level_embedding = nn.Parameter(torch.randn(self.num_levels, model_channels) * 0.02)
        self.norm = nn.LayerNorm(model_channels)
        self.attention = nn.MultiheadAttention(
            model_channels, cfg.num_attention_heads, dropout=cfg.dropout, batch_first=True
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, level_features: List[torch.Tensor]) -> List[torch.Tensor]:
        # 1. every level -> tokens [B, L_i, D] with its time position and level embedding
        tokens_per_level = []
        for level_index, feature in enumerate(level_features):
            pooling_factor = 2 ** level_index
            position = F.avg_pool1d(self.finest_position, kernel_size=pooling_factor, stride=pooling_factor)
            level_feature = self.input_projections[level_index](feature) + position
            tokens = level_feature.transpose(1, 2) + self.level_embedding[level_index, :]
            tokens_per_level.append(tokens)

        # 2. one self-attention over the tokens of all levels: [B, L_1 + L_2 + L_3 + L_4, D]
        all_tokens = torch.cat(tokens_per_level, dim=1)
        normed_tokens = self.norm(all_tokens)
        attended_tokens, _ = self.attention(normed_tokens, normed_tokens, normed_tokens, need_weights=False)

        # 3. split back per level, project to C_i and add as a residual: same shapes as the input
        attended_per_level = torch.split(attended_tokens, self.level_lengths, dim=1)
        new_level_features = []
        for level_index, feature in enumerate(level_features):
            update = self.output_projections[level_index](attended_per_level[level_index].transpose(1, 2))
            new_level_features.append(feature + self.dropout(update))
        return new_level_features


class SpecWaveUNet(nn.Module):
    def __init__(self, cfg: SpecWaveUNetConfig):
        super().__init__()
        if not cfg.use_spectrum_branch and not cfg.use_waveform_branch:
            raise ValueError("At least one of the spectrum or waveform branches must be used")
        self.cfg = cfg
        channels = list(cfg.unet_channels)
        bottleneck_channels = channels[-1]
        num_downsamplings = len(channels) - 1
        self.length_multiple = 2 ** num_downsamplings
        if cfg.signal_length % self.length_multiple != 0:
            raise ValueError(f"signal_length must be a multiple of {self.length_multiple}")

        # STFT frame count with center=True, padded up to a multiple of the down-sampling factor
        self.num_frequency_bins = cfg.n_fft // 2 + 1
        self.num_frames = cfg.signal_length // cfg.hop_length + 1
        self.num_padded_frames = self.length_multiple * (
            (self.num_frames + self.length_multiple - 1) // self.length_multiple
        )
        self.register_buffer("stft_window", torch.hann_window(cfg.n_fft), persistent=False)

        if cfg.use_spectrum_branch:
            num_spectral_input_channels = 3 * self.num_frequency_bins
            self.spectral_encoder = UNetEncoder1D(num_spectral_input_channels, channels, cfg.dropout)
            self.spectral_decoder = UNetDecoder1D(channels, cfg.dropout)
            self.mask_head = nn.Conv1d(channels[0], cfg.num_sources * self.num_frequency_bins, kernel_size=1)
        if cfg.use_waveform_branch:
            self.waveform_encoder = UNetEncoder1D(1, channels, cfg.dropout)
            self.waveform_decoder = UNetDecoder1D(channels, cfg.dropout)
            self.correction_head = nn.Conv1d(channels[0], cfg.num_sources, kernel_size=1)
            self.consistency_weight_head = nn.Conv1d(channels[0], cfg.num_sources, kernel_size=1)
            # start from the spectral estimates: zero correction at initialization
            nn.init.zeros_(self.correction_head.weight)
            nn.init.zeros_(self.correction_head.bias)

        self.use_bottleneck_transformer = (
            cfg.use_spectrum_branch and cfg.use_waveform_branch and cfg.use_cross_domain_attention
        )
        if self.use_bottleneck_transformer:
            self.bottleneck = CrossDomainTransformer(bottleneck_channels, cfg)

        if cfg.use_multistage_attention:
            # one module per U-Net; levels: the skip features (channels[:-1]) and the bottleneck (channels[-1])
            if cfg.use_spectrum_branch:
                self.spectral_multistage_attention = MultiStageAttention(channels, self.num_padded_frames, cfg)
            if cfg.use_waveform_branch:
                self.waveform_multistage_attention = MultiStageAttention(channels, cfg.signal_length, cfg)

    def stft(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform [B, T] -> complex spectrum [B, F, N]
        return torch.stft(
            waveform,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.n_fft,
            window=self.stft_window,
            center=True,
            return_complex=True,
        )

    def istft(self, spectrum: torch.Tensor) -> torch.Tensor:
        # complex spectrum [B, F, N] -> waveform [B, T]
        return torch.istft(
            spectrum,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.n_fft,
            window=self.stft_window,
            center=True,
            length=self.cfg.signal_length,
        )

    def spectral_input(self, noisy_waveform: torch.Tensor):
        noisy_spectrum = self.stft(noisy_waveform[:, 0, :])                     # [B, F, N]
        magnitude = noisy_spectrum.abs()
        compression = (magnitude + 1e-8).pow(-0.7)                              # |X|^0.3 compression
        compressed_real = noisy_spectrum.real * compression
        compressed_imag = noisy_spectrum.imag * compression
        log_magnitude = torch.log1p(magnitude)
        spectral_features = torch.cat([log_magnitude, compressed_real, compressed_imag], dim=1)  # [B, 3F, N]
        num_pad_frames = self.num_padded_frames - self.num_frames
        spectral_features = F.pad(spectral_features, (0, num_pad_frames))
        return noisy_spectrum, spectral_features

    def spectral_sources_from_feature(self, decoded_feature: torch.Tensor, noisy_spectrum: torch.Tensor):
        batch_size = noisy_spectrum.size(0)
        mask_logits = self.mask_head(decoded_feature)[:, :, :self.num_frames]   # [B, S*F, N]
        mask_logits = mask_logits.reshape(batch_size, self.cfg.num_sources, self.num_frequency_bins, self.num_frames)
        source_masks = torch.softmax(mask_logits, dim=1)                        # [B, S, F, N]
        masked_spectra = source_masks * noisy_spectrum.unsqueeze(1)             # [B, S, F, N]
        masked_spectra = masked_spectra.reshape(
            batch_size * self.cfg.num_sources, self.num_frequency_bins, self.num_frames
        )
        spectral_sources = self.istft(masked_spectra)
        spectral_sources = spectral_sources.reshape(batch_size, self.cfg.num_sources, self.cfg.signal_length)
        return spectral_sources, source_masks

    def forward(self, noisy_waveform: torch.Tensor) -> Dict[str, torch.Tensor]:
        if noisy_waveform.dim() != 3 or noisy_waveform.size(1) != 1:
            raise ValueError(f"Expected input of shape [B, 1, T], got {tuple(noisy_waveform.shape)}")
        if noisy_waveform.size(-1) != self.cfg.signal_length:
            raise ValueError(f"Expected T={self.cfg.signal_length}, got {noisy_waveform.size(-1)}")
        batch_size = noisy_waveform.size(0)
        signal_length = noisy_waveform.size(-1)

        # encoders
        if self.cfg.use_spectrum_branch:
            noisy_spectrum, spectral_features = self.spectral_input(noisy_waveform)
            spectral_bottleneck, spectral_skips = self.spectral_encoder(spectral_features)
        if self.cfg.use_waveform_branch:
            waveform_bottleneck, waveform_skips = self.waveform_encoder(noisy_waveform)

        # bottleneck: cross-domain transformer (bidirectional cross-attention)
        if self.use_bottleneck_transformer:
            waveform_bottleneck, spectral_bottleneck = self.bottleneck(waveform_bottleneck, spectral_bottleneck)

        # multi-stage attention over the skip features and the bottleneck: x1, x2, x3, x4 = mix_stage(x1, x2, x3, x4)
        if self.cfg.use_multistage_attention and self.cfg.use_spectrum_branch:
            mixed_levels = self.spectral_multistage_attention(spectral_skips + [spectral_bottleneck])
            spectral_skips = mixed_levels[:-1]
            spectral_bottleneck = mixed_levels[-1]
        if self.cfg.use_multistage_attention and self.cfg.use_waveform_branch:
            mixed_levels = self.waveform_multistage_attention(waveform_skips + [waveform_bottleneck])
            waveform_skips = mixed_levels[:-1]
            waveform_bottleneck = mixed_levels[-1]

        # spectral decoder: masked spectra -> spectral source estimates
        if self.cfg.use_spectrum_branch:
            spectral_decoded = self.spectral_decoder(spectral_bottleneck, spectral_skips)
            spectral_sources, source_masks = self.spectral_sources_from_feature(spectral_decoded, noisy_spectrum)
        else:
            # without the spectral U-Net the initial guess puts the whole input into the EEG source
            spectral_sources = torch.zeros(
                batch_size,
                self.cfg.num_sources,
                signal_length,
                device=noisy_waveform.device,
                dtype=noisy_waveform.dtype,
            )
            spectral_sources[:, 0:1, :] = noisy_waveform
            source_masks = None

        # waveform decoder: correction per source and the mixture-residual weights
        if self.cfg.use_waveform_branch:
            waveform_decoded = self.waveform_decoder(waveform_bottleneck, waveform_skips)
            sources = spectral_sources + self.correction_head(waveform_decoded)
            consistency_weights = torch.softmax(self.consistency_weight_head(waveform_decoded), dim=1)
        else:
            sources = spectral_sources
            consistency_weights = torch.full_like(sources, 1.0 / self.cfg.num_sources)

        # mixture consistency: the sources add up to the input
        if self.cfg.use_mixture_consistency:
            mixture_residual = noisy_waveform - sources.sum(dim=1, keepdim=True)
            sources = sources + consistency_weights * mixture_residual

        return {
            "y_hat": sources[:, 0:1, :],
            "sources": sources,
            "spectral_sources": spectral_sources,
            "source_masks": source_masks,
        }


def build_specwave_model(config_dict: dict) -> nn.Module:
    """Rebuild an EEGSepNet from the config saved in a checkpoint ("config" of best.pt)."""
    unet_config_dict = dict(config_dict)
    # older runs also store cross_domain_fusion = "attention" (the only option now)
    unet_config_dict.pop("cross_domain_fusion", None)
    # runs saved before the multi-stage attention existed have no such key: they were trained without it
    unet_config_dict.setdefault("use_multistage_attention", False)
    return SpecWaveUNet(SpecWaveUNetConfig(**unet_config_dict))


if __name__ == "__main__":
    from torchinfo import summary

    config = SpecWaveUNetConfig()
    network = SpecWaveUNet(config)
    example_input = torch.randn(8, 1, config.signal_length)
    example_output = network(example_input)
    for name, value in example_output.items():
        if value is None:
            print(name, None)
        else:
            print(name, tuple(value.shape))
    mixture_error = (example_output["sources"].sum(dim=1, keepdim=True) - example_input).abs().max().item()
    print("max |sum(sources) - input| =", mixture_error)
    print(summary(network, input_data=example_input, verbose=0))
