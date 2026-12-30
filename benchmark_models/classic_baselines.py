"""Classic single-channel EEG denoisers, re-implemented in PyTorch.

Every model maps a contaminated segment [B, 1, T] to {"y_hat": clean EEG estimate [B, 1, T]}.

    FCNN, SimpleCNN, ComplexCNN (1D-ResCNN), RNNLSTM
        port of the Keras networks of EEGdenoiseNet (Zhang et al., J. Neural Eng. 2021),
        https://github.com/ncclabsustech/EEGdenoiseNet (code/benchmark_networks/Network_structure.py)
    EEGDNet
        port of DeT (Pu et al., Comput. Biol. Med. 2022), https://github.com/tonyckc/EEGDnet
        (Network_structure.py), built as in its train_main.py: patch length 64, depth 6, one head
    DeepSeparator
        port of https://github.com/ncclabsustech/DeepSeparator (code/network.py); indicator 0 selects
        the EEG output
    LRRUNet
        LRR-UNet (Yue et al., CNS Neurosci. Ther. 2025) re-implemented from the paper, which publishes no
        code and gives the sub-networks only in figures: K = 3 unfolded stages of
        D_k = (R - N) + NetD(R - N), N_k = R + N - D - rho_k * NetN(N) + (R - D), R_k = NetR(N_k + D_k),
        with R_0 = noisy input and N_0 = 0; NetD is a 1D U-Net with three pooling levels (32 base channels),
        NetN and NetR are residual stacks of four convolutions. The output is D_K.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# EEGdenoiseNet benchmark networks
# ============================================================

class FCNN(nn.Module):
    def __init__(self, signal_length: int = 512, dropout: float = 0.3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(signal_length, signal_length),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(signal_length, signal_length),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(signal_length, signal_length),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(signal_length, signal_length),
        )

    def forward(self, noisy: torch.Tensor) -> dict:
        clean_estimate = self.network(noisy[:, 0, :])
        return {"y_hat": clean_estimate.unsqueeze(1)}


class SimpleCNN(nn.Module):
    def __init__(self, signal_length: int = 512, num_filters: int = 64, dropout: float = 0.3):
        super().__init__()
        layers = []
        in_channels = 1
        for _ in range(4):
            layers.append(nn.Conv1d(in_channels, num_filters, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm1d(num_filters))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_channels = num_filters
        self.features = nn.Sequential(*layers)
        self.output_layer = nn.Linear(num_filters * signal_length, signal_length)

    def forward(self, noisy: torch.Tensor) -> dict:
        features = self.features(noisy)
        clean_estimate = self.output_layer(features.flatten(start_dim=1))
        return {"y_hat": clean_estimate.unsqueeze(1)}


class ResidualBasicBlock(nn.Module):
    """Res_BasicBlock of EEGdenoiseNet: conv(32) - conv(16) - conv(32), each with BN and ReLU, plus identity."""

    def __init__(self, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size, padding=padding),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size, padding=padding),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size, padding=padding),
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.block(features) + features


class ComplexCNN(nn.Module):
    """Complex_CNN of EEGdenoiseNet (the 1D-ResCNN of Sun et al.): three residual paths with kernels 3, 5 and 7."""

    def __init__(self, signal_length: int = 512):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU())
        self.path_kernel3 = nn.Sequential(ResidualBasicBlock(3), ResidualBasicBlock(3))
        self.path_kernel5 = nn.Sequential(ResidualBasicBlock(5), ResidualBasicBlock(5))
        self.path_kernel7 = nn.Sequential(ResidualBasicBlock(7), ResidualBasicBlock(7))
        self.merge = nn.Sequential(nn.Conv1d(96, 32, 1), nn.BatchNorm1d(32), nn.ReLU())
        self.output_layer = nn.Linear(32 * signal_length, signal_length)

    def forward(self, noisy: torch.Tensor) -> dict:
        stem_features = self.stem(noisy)
        merged = torch.cat(
            [self.path_kernel3(stem_features), self.path_kernel5(stem_features), self.path_kernel7(stem_features)],
            dim=1,
        )
        features = self.merge(merged)
        clean_estimate = self.output_layer(features.flatten(start_dim=1))
        return {"y_hat": clean_estimate.unsqueeze(1)}


class RNNLSTM(nn.Module):
    """RNN_lstm of EEGdenoiseNet: an LSTM with one unit over the samples, then three dense layers."""

    def __init__(self, signal_length: int = 512, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=1, batch_first=True)
        self.dense = nn.Sequential(
            nn.Linear(signal_length, signal_length),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(signal_length, signal_length),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(signal_length, signal_length),
        )

    def forward(self, noisy: torch.Tensor) -> dict:
        sequence_output, _ = self.lstm(noisy.transpose(1, 2))
        clean_estimate = self.dense(sequence_output[:, :, 0])
        return {"y_hat": clean_estimate.unsqueeze(1)}


# ============================================================
# EEGDNet (DeT)
# ============================================================

class DeTAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 1, dropout: float = 0.1):
        super().__init__()
        head_dim = dim
        inner_dim = head_dim * num_heads
        self.num_heads = num_heads
        self.scale = head_dim ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        if num_heads == 1:
            self.to_out = nn.Identity()
        else:
            self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, _ = tokens.shape
        query, key, value = self.to_qkv(tokens).chunk(3, dim=-1)
        query = query.reshape(batch_size, num_tokens, self.num_heads, -1).transpose(1, 2)
        key = key.reshape(batch_size, num_tokens, self.num_heads, -1).transpose(1, 2)
        value = value.reshape(batch_size, num_tokens, self.num_heads, -1).transpose(1, 2)
        attention = torch.softmax(query @ key.transpose(-1, -2) * self.scale, dim=-1)
        attended = (attention @ value).transpose(1, 2).reshape(batch_size, num_tokens, -1)
        return self.to_out(attended)


class DeTFeedForward(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.network(tokens)


class EEGDNet(nn.Module):
    """DeT: the segment is cut into patches (tokens); post-norm transformer with one LayerNorm shared by all layers."""

    def __init__(self, signal_length: int = 512, patch_length: int = 64, depth: int = 6, num_heads: int = 1,
                 dropout: float = 0.1, embedding_dropout: float = 0.1):
        super().__init__()
        self.num_patches = signal_length // patch_length
        self.patch_length = patch_length
        self.patch_embedding = nn.Linear(patch_length, patch_length)
        self.position_embedding = nn.Parameter(torch.randn(1, self.num_patches, patch_length))
        self.embedding_dropout = nn.Dropout(embedding_dropout)
        self.shared_norm = nn.LayerNorm(patch_length)
        self.attention_layers = nn.ModuleList([DeTAttention(patch_length, num_heads, dropout) for _ in range(depth)])
        self.feedforward_layers = nn.ModuleList([DeTFeedForward(patch_length, dropout) for _ in range(depth)])
        self.sequence_embedding = nn.Linear(patch_length, patch_length)

    def forward(self, noisy: torch.Tensor) -> dict:
        batch_size = noisy.size(0)
        patches = noisy[:, 0, :].reshape(batch_size, self.num_patches, self.patch_length)
        tokens = self.patch_embedding(patches) + self.position_embedding
        tokens = self.embedding_dropout(tokens)
        for attention_layer, feedforward_layer in zip(self.attention_layers, self.feedforward_layers):
            tokens = self.shared_norm(attention_layer(tokens) + tokens)
            tokens = self.shared_norm(feedforward_layer(tokens) + tokens)
        clean_estimate = self.sequence_embedding(tokens).reshape(batch_size, 1, -1)
        return {"y_hat": clean_estimate}


# ============================================================
# DeepSeparator
# ============================================================

class MultiKernelConv(nn.Module):
    """Four parallel convolutions with kernels 3, 5, 11 and 15 (5 channels each), concatenated."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.branches = nn.ModuleList(
            [nn.Conv1d(in_channels, 5, kernel_size, padding=kernel_size // 2) for kernel_size in (3, 5, 11, 15)]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.cat([branch(features) for branch in self.branches], dim=1)


class DeepSeparatorStack(nn.Module):
    """One of the three identical stacks of the official code: relu, sigmoid, sigmoid + skip, then 1x1 squeeze."""

    def __init__(self):
        super().__init__()
        self.layer1 = MultiKernelConv(1)
        self.layer2 = MultiKernelConv(20)
        self.layer3 = MultiKernelConv(20)
        self.layer4 = MultiKernelConv(20)
        self.squeeze = nn.Conv1d(20, 1, kernel_size=1)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.layer1(signal))
        skip_features = features
        features = torch.sigmoid(self.layer2(features))
        features = torch.sigmoid(self.layer3(features)) + skip_features
        return self.squeeze(self.layer4(features))


class DeepSeparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DeepSeparatorStack()
        self.attention = DeepSeparatorStack()
        self.decoder = DeepSeparatorStack()

    def forward(self, noisy: torch.Tensor, indicator: float = 0.0) -> dict:
        embedding = self.encoder(noisy)
        learnable_attention = torch.sigmoid(self.attention(noisy))
        # indicator 0: EEG component, indicator 1: artifact component
        component_attention = torch.abs(indicator - learnable_attention)
        clean_estimate = self.decoder(embedding * component_attention)
        return {"y_hat": clean_estimate}


# ============================================================
# LRR-UNet
# ============================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
        )
        self.residual = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.block(features) + self.residual(features)


class UNet1D(nn.Module):
    """NetD of LRR-UNet: three Res+Conv+BN+ReLU+MaxPool levels, a bottleneck block, three TConv up levels."""

    def __init__(self, base_channels: int = 32):
        super().__init__()
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.down_blocks = nn.ModuleList([
            ConvBlock(1, channels[0]),
            ConvBlock(channels[0], channels[1]),
            ConvBlock(channels[1], channels[2]),
        ])
        self.bottleneck = ConvBlock(channels[2], channels[3])
        self.up_transposed = nn.ModuleList([
            nn.ConvTranspose1d(channels[3], channels[2], 2, stride=2),
            nn.ConvTranspose1d(channels[2], channels[1], 2, stride=2),
            nn.ConvTranspose1d(channels[1], channels[0], 2, stride=2),
        ])
        self.up_blocks = nn.ModuleList([
            ConvBlock(channels[2] * 2, channels[2]),
            ConvBlock(channels[1] * 2, channels[1]),
            ConvBlock(channels[0] * 2, channels[0]),
        ])
        self.output_layer = nn.Conv1d(channels[0], 1, 1)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        skip_features = []
        features = signal
        for down_block in self.down_blocks:
            features = down_block(features)
            skip_features.append(features)
            features = F.max_pool1d(features, 2)
        features = self.bottleneck(features)
        for transposed, up_block, skip in zip(self.up_transposed, self.up_blocks, reversed(skip_features)):
            features = transposed(features)
            features = up_block(torch.cat([features, skip], dim=1))
        return self.output_layer(features)


class ResidualConvStack(nn.Module):
    """NetN / NetR of LRR-UNet: a residual stack of plain convolutions with ReLU."""

    def __init__(self, num_layers: int = 4, num_channels: int = 32):
        super().__init__()
        layers = [nn.Conv1d(1, num_channels, 3, padding=1), nn.ReLU()]
        for _ in range(num_layers - 2):
            layers.append(nn.Conv1d(num_channels, num_channels, 3, padding=1))
            layers.append(nn.ReLU())
        layers.append(nn.Conv1d(num_channels, 1, 3, padding=1))
        self.network = nn.Sequential(*layers)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        return self.network(signal)


class LRRUNet(nn.Module):
    def __init__(self, num_stages: int = 3, base_channels: int = 32, num_layers: int = 4):
        super().__init__()
        self.clean_networks = nn.ModuleList([UNet1D(base_channels) for _ in range(num_stages)])
        self.noise_networks = nn.ModuleList([ResidualConvStack(num_layers) for _ in range(num_stages)])
        self.raw_networks = nn.ModuleList([ResidualConvStack(num_layers) for _ in range(num_stages)])
        self.noise_step_sizes = nn.Parameter(torch.full((num_stages,), 0.1))

    def forward(self, noisy: torch.Tensor) -> dict:
        raw_estimate = noisy
        noise_estimate = torch.zeros_like(noisy)
        clean_estimate = noisy
        for stage in range(len(self.clean_networks)):
            residual_input = raw_estimate - noise_estimate
            clean_estimate = residual_input + self.clean_networks[stage](residual_input)
            noise_gradient = self.noise_networks[stage](noise_estimate)
            noise_estimate = (
                raw_estimate + noise_estimate - clean_estimate
                - self.noise_step_sizes[stage] * noise_gradient
                + (raw_estimate - clean_estimate)
            )
            combined = noise_estimate + clean_estimate
            raw_estimate = combined + self.raw_networks[stage](combined)
        return {"y_hat": clean_estimate}


CLASSIC_MODEL_BUILDERS = {
    "fcnn": lambda signal_length: FCNN(signal_length),
    "simplecnn": lambda signal_length: SimpleCNN(signal_length),
    "complexcnn": lambda signal_length: ComplexCNN(signal_length),
    "rnnlstm": lambda signal_length: RNNLSTM(signal_length),
    "det": lambda signal_length: EEGDNet(signal_length),
    "deepseparator": lambda signal_length: DeepSeparator(),
    "lrr_unet": lambda signal_length: LRRUNet(),
}
