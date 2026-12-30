"""Training helpers shared by the EEGSepNet and baseline scripts."""

from __future__ import annotations

import random
from typing import Any, Callable, Mapping

import numpy as np
import torch
from tqdm import tqdm

from metrics import (
    batch_cc,
    batch_frequency_preservation,
    batch_rrmse_spectral,
    batch_rrmse_temporal,
    batch_snr_improvement,
)
from utils import EvalTracker, parse_batch

BatchAdapter = Callable[[Any], tuple[torch.Tensor, torch.Tensor, Any]]


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if is_mps_available():
        torch.mps.manual_seed(seed)


def is_mps_available() -> bool:
    """Return True when Apple Silicon GPU (Metal Performance Shaders) can be used."""
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is None:
        return False
    return mps_backend.is_available()


def select_device(force_cpu: bool = False, device_name: str = "auto") -> torch.device:
    """Select the compute device.

    device_name:
        "auto"   -> CUDA (NVIDIA, Windows/Linux) if available, else MPS (MacBook), else CPU
        "cuda"   -> first NVIDIA GPU
        "cuda:1" -> a specific NVIDIA GPU by index
        "mps"    -> Apple Silicon GPU
        "cpu"    -> CPU
    force_cpu=True always returns CPU (kept for the old --cpu flag).
    """
    if force_cpu:
        return torch.device("cpu")

    requested_name = device_name.lower().strip()

    if requested_name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    if requested_name.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Device '{device_name}' requested but CUDA is not available.")
        selected_device = torch.device(requested_name)
        num_gpus = torch.cuda.device_count()
        gpu_index = 0 if selected_device.index is None else selected_device.index
        if gpu_index >= num_gpus:
            raise RuntimeError(f"Device '{device_name}' requested but only {num_gpus} CUDA GPU(s) found.")
        torch.cuda.set_device(gpu_index)
        return selected_device

    if requested_name == "mps":
        if not is_mps_available():
            raise RuntimeError("Device 'mps' requested but Apple MPS is not available.")
        return torch.device("mps")

    if requested_name == "cpu":
        return torch.device("cpu")

    raise ValueError(f"Unknown device '{device_name}'. Use auto, cuda, cuda:N, mps or cpu.")


def describe_device(device: torch.device) -> str:
    """Return a readable name of the device, e.g. the NVIDIA GPU model."""
    if device.type == "cuda":
        gpu_index = torch.cuda.current_device() if device.index is None else device.index
        return f"{device} ({torch.cuda.get_device_name(gpu_index)})"
    if device.type == "mps":
        return "mps (Apple Silicon GPU)"
    return "cpu"


def move_batch_to_device(
    batch: Any,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, Any]:
    """Parse a supported batch and move its signals to ``device``."""
    noisy, clean, snr = parse_batch(batch)
    return (
        noisy.to(device, non_blocking=True),
        clean.to(device, non_blocking=True),
        snr,
    )


def prediction_from_output(output: Any) -> torch.Tensor:
    """Return a prediction from either a tensor or a model output mapping."""
    if isinstance(output, Mapping):
        return output["y_hat"]
    if torch.is_tensor(output):
        return output
    raise TypeError(f"Unsupported model output type: {type(output)!r}")


def model_selection_score(metrics: Mapping[str, float]) -> float:
    """Lower-is-better validation score used by all neural experiments."""
    return (
        metrics["rrmse_temporal"]
        + metrics["rrmse_spectral"]
        - metrics["cc"]
    )


def _update_metrics(
    tracker: EvalTracker,
    noisy: torch.Tensor,
    prediction: torch.Tensor,
    clean: torch.Tensor,
    loss: torch.Tensor,
) -> None:
    tracker.update(
        loss.item(),
        batch_rrmse_temporal(prediction, clean).mean().item(),
        batch_rrmse_spectral(prediction, clean).mean().item(),
        batch_cc(prediction, clean).mean().item(),
        batch_snr_improvement(noisy, prediction, clean).mean().item(),
        noisy.size(0),
    )


def train_one_epoch(
    model: torch.nn.Module,
    criterion: Callable[[Any, torch.Tensor], Mapping[str, torch.Tensor]],
    loader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float | None = None,
    batch_adapter: BatchAdapter = move_batch_to_device,
    description: str = "Train",
) -> dict[str, float]:
    """Train a model for one epoch and return sample-weighted metrics."""
    model.train()
    tracker = EvalTracker()

    for batch in tqdm(loader, desc=description, leave=False):
        noisy, clean, _ = batch_adapter(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(noisy)
        losses = criterion(output, clean)
        loss = losses["loss"]
        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        _update_metrics(
            tracker,
            noisy,
            prediction_from_output(output).detach(),
            clean,
            loss,
        )

    return tracker.as_dict()


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    criterion: Callable[[Any, torch.Tensor], Mapping[str, torch.Tensor]],
    loader: Any,
    device: torch.device,
    *,
    batch_adapter: BatchAdapter = move_batch_to_device,
    include_frequency: bool = False,
    fs: float = 256.0,
    description: str = "Eval",
) -> dict[str, float]:
    """Evaluate a model with the common time, spectral, CC, and SNR metrics."""
    model.eval()
    tracker = EvalTracker()
    frequency_totals: dict[str, float] = {}
    frequency_samples = 0

    for batch in tqdm(loader, desc=description, leave=False):
        noisy, clean, _ = batch_adapter(batch, device)
        output = model(noisy)
        losses = criterion(output, clean)
        prediction = prediction_from_output(output)
        _update_metrics(tracker, noisy, prediction, clean, losses["loss"])

        if include_frequency:
            values = batch_frequency_preservation(prediction, clean, fs=fs)
            for name, value in values.items():
                frequency_totals[name] = frequency_totals.get(name, 0.0) + value.sum().item()
            frequency_samples += noisy.size(0)

    metrics = tracker.as_dict()
    if include_frequency:
        denominator = max(frequency_samples, 1)
        metrics.update(
            {name: total / denominator for name, total in frequency_totals.items()}
        )
    return metrics


