"""EEGDfus (Huang et al., IEEE JBHI 2025): conditional diffusion model for EEG denoising.

Port of the official PyTorch code, https://github.com/XYH0118/EEGDfus
(DDPM.py, denoising_model_eegdnet.py / denoising_model_seed.py), with unchanged layers.
The official code fixes the attention sizes as module-level constants; here they are
constructor arguments so the EEGDenoiseNet (d_k = 64) and SSED (d_k = 32) settings and the
larger muscle-artifact setting of the paper (feats 128, 2 heads, d_ff 2048) can be built.
The Transformer embedding size equals the segment length (the tokens are the feature channels).
"""

from math import log as natural_log

import numpy as np
import torch
import torch.nn as nn


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, noise_level):
        noise_level = noise_level.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / count
        encoding = noise_level.unsqueeze(1) * torch.exp(-natural_log(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding.unsqueeze(-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, model_dim, key_dim, num_heads):
        super().__init__()
        self.key_dim = key_dim
        self.num_heads = num_heads
        self.W_Q = nn.Linear(model_dim, key_dim * num_heads, bias=False)
        self.W_K = nn.Linear(model_dim, key_dim * num_heads, bias=False)
        self.W_V = nn.Linear(model_dim, key_dim * num_heads, bias=False)
        self.fc = nn.Linear(num_heads * key_dim, model_dim, bias=False)
        self.ln = nn.LayerNorm(model_dim)

    def forward(self, inputs):
        batch_size = inputs.size(0)
        query = self.W_Q(inputs).view(batch_size, -1, self.num_heads, self.key_dim).transpose(1, 2)
        key = self.W_K(inputs).view(batch_size, -1, self.num_heads, self.key_dim).transpose(1, 2)
        value = self.W_V(inputs).view(batch_size, -1, self.num_heads, self.key_dim).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / np.sqrt(self.key_dim)
        attention = torch.softmax(scores, dim=-1)
        context = torch.matmul(attention, value)
        context = context.transpose(1, 2).reshape(batch_size, -1, self.num_heads * self.key_dim)
        return self.ln(self.fc(context) + inputs)


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, model_dim, feedforward_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(model_dim, feedforward_dim, bias=False),
            nn.ReLU(),
            nn.Linear(feedforward_dim, model_dim, bias=False),
        )
        self.ln = nn.LayerNorm(model_dim)

    def forward(self, inputs):
        return self.ln(self.fc(inputs) + inputs)


class EncoderLayer(nn.Module):
    def __init__(self, model_dim, key_dim, num_heads, feedforward_dim):
        super().__init__()
        self.enc_self_attn = MultiHeadAttention(model_dim, key_dim, num_heads)
        self.pos_ffn = PoswiseFeedForwardNet(model_dim, feedforward_dim)

    def forward(self, inputs):
        return self.pos_ffn(self.enc_self_attn(inputs))


class FiLM(nn.Module):
    def __init__(self, input_dim, condition_dim):
        super().__init__()
        # the convolutions exist in the official code but are not used in its forward pass
        self.conv_gamma = nn.Conv1d(in_channels=1, out_channels=input_dim, kernel_size=3, padding=1)
        self.conv_beta = nn.Conv1d(in_channels=1, out_channels=input_dim, kernel_size=3, padding=1)
        self.fc_gamma = nn.Linear(condition_dim, input_dim)
        self.fc_beta = nn.Linear(condition_dim, input_dim)

    def forward(self, x, condition):
        return self.fc_gamma(condition) * x + self.fc_beta(condition)


class DualBranchDenoisingModel(nn.Module):
    def __init__(self, feats=64, model_dim=512, key_dim=64, num_heads=1, feedforward_dim=512):
        super().__init__()

        def make_stream():
            return nn.ModuleList([
                nn.Sequential(Conv1d(1, feats, 3, padding=1), Conv1d(feats, feats, 3, padding=1)),
                EncoderLayer(model_dim, key_dim, num_heads, feedforward_dim),
                EncoderLayer(model_dim, key_dim, num_heads, feedforward_dim),
                EncoderLayer(model_dim, key_dim, num_heads, feedforward_dim),
            ])

        self.stream_x = make_stream()
        self.stream_cond = make_stream()
        self.embed = PositionalEncoding(feats)
        self.bridge = nn.ModuleList([FiLM(model_dim, 1) for _ in range(4)])
        self.conv_out = nn.Sequential(Conv1d(feats, feats, 3, padding=1), Conv1d(feats, 1, 3, padding=1))

    def forward(self, x, cond, noise_scale):
        noise_embed = self.embed(noise_scale)
        bridged_features = []
        for layer, bridge in zip(self.stream_x, self.bridge):
            x = layer(x)
            bridged_features.append(bridge(x, noise_embed))
        for bridged, layer in zip(bridged_features, self.stream_cond):
            cond = layer(cond) + bridged
        return self.conv_out(cond)


class EEGDfus(nn.Module):
    """Conditional DDPM of the official code (linear beta schedule, continuous noise level, L1 noise loss)."""

    def __init__(self, signal_length=512, feats=64, key_dim=64, num_heads=1, feedforward_dim=512,
                 num_steps=500, beta_start=1e-4, beta_end=2e-2):
        super().__init__()
        self.model = DualBranchDenoisingModel(feats, signal_length, key_dim, num_heads, feedforward_dim)
        self.num_steps = num_steps
        self.loss_func = nn.L1Loss(reduction="sum")

        betas = np.linspace(beta_start, beta_end, num_steps, dtype=np.float64)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod_prev = np.sqrt(np.append(1.0, alphas_cumprod))
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        def register(name, values):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32))

        register("sqrt_recip_alphas_cumprod", np.sqrt(1.0 / alphas_cumprod))
        register("sqrt_recipm1_alphas_cumprod", np.sqrt(1.0 / alphas_cumprod - 1))
        register("posterior_log_variance_clipped", np.log(np.maximum(posterior_variance, 1e-20)))
        register("posterior_mean_coef1", betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        register("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod))

    def diffusion_loss(self, clean, noisy):
        """Official training loss: one random step per batch, continuous noise level, summed L1 on the noise."""
        batch_size = clean.size(0)
        step = np.random.randint(1, self.num_steps + 1)
        noise_level = np.random.uniform(
            self.sqrt_alphas_cumprod_prev[step - 1],
            self.sqrt_alphas_cumprod_prev[step],
            size=batch_size,
        )
        noise_level = torch.tensor(noise_level, dtype=torch.float32, device=clean.device).view(batch_size, 1)
        noise = torch.randn_like(clean)
        noise_level_3d = noise_level.view(-1, 1, 1)
        diffused = noise_level_3d * clean + (1 - noise_level_3d ** 2).sqrt() * noise
        predicted_noise = self.model(diffused, noisy, noise_level)
        return self.loss_func(noise, predicted_noise)

    @torch.no_grad()
    def denoise(self, noisy, generator=None):
        """Official sampling: start from Gaussian noise and run all reverse steps conditioned on the noisy EEG."""
        batch_size = noisy.size(0)
        current = torch.randn(noisy.shape, device=noisy.device, generator=generator)
        for step in reversed(range(self.num_steps)):
            noise_level = torch.full(
                (batch_size, 1),
                float(self.sqrt_alphas_cumprod_prev[step + 1]),
                device=noisy.device,
            )
            predicted_noise = self.model(current, noisy, noise_level)
            start_estimate = (
                self.sqrt_recip_alphas_cumprod[step] * current
                - self.sqrt_recipm1_alphas_cumprod[step] * predicted_noise
            )
            posterior_mean = (
                self.posterior_mean_coef1[step] * start_estimate
                + self.posterior_mean_coef2[step] * current
            )
            if step > 0:
                random_noise = torch.randn(current.shape, device=noisy.device, generator=generator)
            else:
                random_noise = torch.zeros_like(current)
            current = posterior_mean + random_noise * (0.5 * self.posterior_log_variance_clipped[step]).exp()
        return current

    def forward(self, noisy):
        return {"y_hat": self.denoise(noisy)}
