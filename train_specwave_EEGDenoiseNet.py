"""Train EEGSepNet on the EEGDenoiseNet benchmarks (C-EOG-1, C-EMG-1, C-MIXED-1,
and C-MIXED-1-O with --corruption-prob > 0); the data sets are built in load_dataset.py.

The model outputs four sources (EEG, EOG, EMG, other). Targets:
    EEG   = clean EEG
    EOG   = scaled EOG interference (zero when the benchmark has no EOG)
    EMG   = scaled EMG interference (zero when the benchmark has no EMG)
    other = noisy - EEG - EOG - EMG: zero, except for the recording artifacts of C-MIXED-1-O
All SNRs are in power dB, 10*log10(P_signal / P_noise).

Example:
    python train_specwave_EEGDenoiseNet.py --noise-type MIXED --epochs 60 --save-dir runs/dynmix/specwave/MIXED
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchinfo import summary

from eeg_denoise.training import describe_device, model_selection_score, select_device, set_seed
from recording_artifacts import CONDITION_NAMES, corrupt_batch, make_corrupted_set
from load_dataset import (
    create_benchmark_datasets,
    make_snr_mixture,
    scale_to_snr_db,
    segment_rms,
)
from metrics import (
    batch_cc,
    batch_frequency_preservation,
    batch_rrmse_spectral,
    batch_rrmse_temporal,
    batch_snr_improvement,
)
from model_specwave_unet import SOURCE_NAMES, SpecWaveUNet, SpecWaveUNetConfig


# ============================================================
# Data
# ============================================================

def set_other_as_residual(noisy: torch.Tensor, sources: torch.Tensor) -> torch.Tensor:
    """Rule for every data set and augmentation: the 'other' target is everything in the input
    that is not EEG, EOG or EMG, other = noisy - EEG - EOG - EMG, so the four targets add up to the input.

    noisy: [B, 1, T], sources: [B, 4, T] (EEG, EOG, EMG, other). Returns new sources [B, 4, T].
    """
    new_sources = sources.clone()
    known_sources_sum = sources[:, 0:3, :].sum(dim=1, keepdim=True)
    new_sources[:, 3:4, :] = noisy - known_sources_sum
    return new_sources


def stack_dataset(dataset, noise_type: str) -> dict:
    """Stacked tensors of one benchmark split (noise_type is kept for the callers; the split knows its type).

    Returns a dict with
        noisy   [N, 1, T]
        sources [N, 4, T]  (EEG, EOG, EMG, other = zero)
        snr_db  [N]        (SNR level)
    """
    other = torch.zeros_like(dataset.clean)
    sources = torch.cat([dataset.clean, dataset.eog, dataset.emg, other], dim=1)
    sources = set_other_as_residual(dataset.noisy, sources)
    return {"noisy": dataset.noisy.clone(), "sources": sources, "snr_db": dataset.snr_db.clone()}


def dynamic_remix(
    noisy: torch.Tensor,
    sources: torch.Tensor,
    train_sources: torch.Tensor,
    probability: float,
    snr_min_db: float,
    snr_max_db: float,
    generator: torch.Generator,
    empirical_snr_db: torch.Tensor | None = None,
    eegdenoisenet_mixing: bool = False,
):
    """Dynamic mixing: build new training mixtures from training components only.

    For a fraction `probability` of the batch, keep the clean EEG of the sample, take the EOG and EMG of random
    other training samples and mix them again (power dB):
      EEGDenoiseNet benchmarks (eegdenoisenet_mixing True): the present artifacts at equal power, their sum
          scaled to an SNR uniform in [snr_min_db, snr_max_db] (make_snr_mixture, as in the data sets).
      C-EOG-2 (eegdenoisenet_mixing False): the EOG scaled to an SNR drawn from the SNRs of the training
          segments (empirical_snr_db [N]), or uniform in [snr_min_db, snr_max_db].
    The new mixture and its targets are re-standardized by the noisy std.

    noisy: [B, 1, T], sources: [B, 4, T], train_sources: [N, 4, T]. Returns (noisy, sources).
    """
    if probability <= 0.0:
        return noisy, sources
    device = noisy.device
    batch_size = noisy.size(0)
    num_train = train_sources.size(0)

    clean = sources[:, 0:1, :]
    eog_indices = torch.randint(0, num_train, (batch_size,), generator=generator, device=device)
    emg_indices = torch.randint(0, num_train, (batch_size,), generator=generator, device=device)
    new_eog = train_sources[eog_indices, 1:2, :]
    new_emg = train_sources[emg_indices, 2:3, :]

    if empirical_snr_db is None:
        snr_db = torch.rand(batch_size, 1, 1, generator=generator, device=device)
        snr_db = snr_min_db + (snr_max_db - snr_min_db) * snr_db
    else:
        snr_indices = torch.randint(0, empirical_snr_db.size(0), (batch_size,), generator=generator, device=device)
        snr_db = empirical_snr_db[snr_indices].view(batch_size, 1, 1).to(noisy.dtype)

    if not eegdenoisenet_mixing:
        eog_present = (segment_rms(new_eog) > 1e-5).to(noisy.dtype)
        emg_present = (segment_rms(new_emg) > 1e-5).to(noisy.dtype)
        new_eog = scale_to_snr_db(clean, new_eog, snr_db) * eog_present
        new_emg = scale_to_snr_db(clean, new_emg, snr_db) * emg_present
        new_noisy = clean + new_eog + new_emg
    else:
        mixture = make_snr_mixture(clean, new_eog, new_emg, snr_db)
        new_noisy = mixture["noisy"]
        new_eog = mixture["eog"]
        new_emg = mixture["emg"]
    new_other = torch.zeros_like(clean)
    new_sources = set_other_as_residual(new_noisy, torch.cat([clean, new_eog, new_emg, new_other], dim=1))

    noisy_std = new_noisy.std(dim=-1, keepdim=True).clamp_min(1e-8)
    new_noisy = new_noisy / noisy_std
    new_sources = new_sources / noisy_std

    is_selected = torch.rand(batch_size, 1, 1, generator=generator, device=device) < probability
    mixed_noisy = torch.where(is_selected, new_noisy, noisy)
    mixed_sources = torch.where(is_selected, new_sources, sources)
    return mixed_noisy, mixed_sources


def is_eegdenoisenet_benchmark(args) -> bool:
    """True for the EEGDenoiseNet benchmarks (dynamic mixing as in their data sets), False for C-EOG-2."""
    benchmark_name = getattr(args, "noise_type", None) or getattr(args, "dataset", None)
    return benchmark_name in ("EOG", "EMG", "MIXED", "MIXED_O")


# ============================================================
# Loss
# ============================================================

def separation_loss(model_output: dict, target_sources: torch.Tensor, args) -> dict:
    """L1 loss: EEG error + artifact-source error + stage-1 auxiliary error."""
    waveform_error = F.l1_loss
    predicted_sources = model_output["sources"]
    predicted_eeg = predicted_sources[:, 0:1, :]
    target_eeg = target_sources[:, 0:1, :]

    eeg_loss = waveform_error(predicted_eeg, target_eeg)
    artifact_loss = waveform_error(predicted_sources[:, 1:, :], target_sources[:, 1:, :])

    if args.lambda_stage1 > 0 and model_output["source_masks"] is not None:
        stage1_loss = waveform_error(model_output["spectral_sources"], target_sources)
    else:
        stage1_loss = torch.zeros((), device=predicted_sources.device)

    total_loss = (
        args.lambda_eeg * eeg_loss
        + args.lambda_artifact * artifact_loss
        + args.lambda_stage1 * stage1_loss
    )
    return {
        "loss": total_loss,
        "eeg_loss": eeg_loss,
        "artifact_loss": artifact_loss,
        "stage1_loss": stage1_loss,
    }


# ============================================================
# Train / Eval
# ============================================================

def train_one_epoch(model, data, optimizer, device, args, generator):
    model.train()
    num_samples = data["noisy"].size(0)
    permutation = torch.randperm(num_samples, generator=generator, device=device)
    loss_sum = 0.0
    eeg_loss_sum = 0.0
    artifact_loss_sum = 0.0
    for start in range(0, num_samples, args.batch_size):
        batch_indices = permutation[start:start + args.batch_size]
        noisy = data["noisy"][batch_indices, :, :]
        target_sources = data["sources"][batch_indices, :, :]
        noisy, target_sources = dynamic_remix(
            noisy,
            target_sources,
            data["sources"],
            args.dynamic_mix_prob,
            args.dynamic_mix_snr_min,
            args.dynamic_mix_snr_max,
            generator,
            data["snr_db"] if getattr(args, "dynamic_mix_empirical_snr", False) else None,
            is_eegdenoisenet_benchmark(args),
        )
        # C-MIXED-1-O: interference, electrode movement, impedance variation, saturation as the 'other' source
        noisy, target_sources = corrupt_batch(noisy, target_sources, getattr(args, "corruption_prob", 0.0), args, generator)

        optimizer.zero_grad(set_to_none=True)
        model_output = model(noisy)
        losses = separation_loss(model_output, target_sources, args)
        losses["loss"].backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        batch_size = noisy.size(0)
        loss_sum += losses["loss"].item() * batch_size
        eeg_loss_sum += losses["eeg_loss"].item() * batch_size
        artifact_loss_sum += losses["artifact_loss"].item() * batch_size

    return {
        "loss": loss_sum / num_samples,
        "eeg_loss": eeg_loss_sum / num_samples,
        "artifact_loss": artifact_loss_sum / num_samples,
    }


@torch.no_grad()
def evaluate(model, data, device, args, by_snr=False, include_frequency=True):
    """EEG metrics (Rt, Rs, CC, dSNR, band-power errors) and per-source separation metrics."""
    model.eval()
    num_samples = data["noisy"].size(0)
    per_sample_values = {}

    def collect(name, values):
        if name not in per_sample_values:
            per_sample_values[name] = []
        per_sample_values[name].append(values.detach().float().cpu())

    loss_sum = 0.0
    for start in range(0, num_samples, args.eval_batch_size):
        noisy = data["noisy"][start:start + args.eval_batch_size, :, :]
        target_sources = data["sources"][start:start + args.eval_batch_size, :, :]
        model_output = model(noisy)
        losses = separation_loss(model_output, target_sources, args)
        loss_sum += losses["loss"].item() * noisy.size(0)

        predicted_eeg = model_output["y_hat"]
        target_eeg = target_sources[:, 0:1, :]
        collect("rrmse_temporal", batch_rrmse_temporal(predicted_eeg, target_eeg))
        collect("rrmse_spectral", batch_rrmse_spectral(predicted_eeg, target_eeg))
        collect("cc", batch_cc(predicted_eeg, target_eeg))
        collect("snr_improvement_db", batch_snr_improvement(noisy, predicted_eeg, target_eeg))
        if include_frequency:
            frequency_values = batch_frequency_preservation(predicted_eeg, target_eeg, fs=args.fs)
            for name, values in frequency_values.items():
                collect(name, values)

        # artifact sources: only samples where the source is present
        for source_index in range(1, len(SOURCE_NAMES)):
            source_name = SOURCE_NAMES[source_index]
            predicted_source = model_output["sources"][:, source_index:source_index + 1, :]
            target_source = target_sources[:, source_index:source_index + 1, :]
            target_energy = target_source.pow(2).mean(dim=(1, 2))
            is_present = target_energy > 1e-6
            nan_values = torch.full_like(target_energy, float("nan"))
            source_cc = torch.where(is_present, batch_cc(predicted_source, target_source), nan_values)
            source_rrmse = torch.where(is_present, batch_rrmse_temporal(predicted_source, target_source), nan_values)
            collect(f"{source_name}_cc", source_cc)
            collect(f"{source_name}_rrmse_temporal", source_rrmse)
            # leakage: energy of this source estimate when the source is absent, relative to the input
            noisy_energy = noisy.pow(2).mean(dim=(1, 2))
            leakage = predicted_source.pow(2).mean(dim=(1, 2)) / (noisy_energy + 1e-12)
            leakage = torch.where(is_present, nan_values, leakage)
            collect(f"{source_name}_leakage_when_absent", leakage)

        collect("snr_db", data["snr_db"][start:start + args.eval_batch_size])

    stacked = {name: torch.cat(values, dim=0) for name, values in per_sample_values.items()}

    def nan_mean(values):
        valid = values[~torch.isnan(values)]
        if valid.numel() == 0:
            return None
        return float(valid.mean().item())

    metrics = {"loss": loss_sum / num_samples}
    for name, values in stacked.items():
        if name == "snr_db":
            continue
        metrics[name] = nan_mean(values)

    if by_snr:
        metrics["by_snr"] = {}
        snr_keys = torch.round(stacked["snr_db"]).long()
        for snr_value in sorted(set(snr_keys.tolist())):
            selected = snr_keys == snr_value
            metrics["by_snr"][str(snr_value)] = {
                name: nan_mean(values[selected])
                for name, values in stacked.items()
                if name != "snr_db"
            }
    return metrics


# ============================================================
# Main
# ============================================================

def main(args):
    set_seed(args.seed)
    device = select_device(args.cpu, args.device)
    print(f"Using device: {describe_device(device)}")
    os.makedirs(args.save_dir, exist_ok=True)

    eeg_array = np.load(args.eeg_npy)
    eog_array = np.load(args.eog_npy)
    emg_array = np.load(args.emg_npy)
    train_set, val_set, test_set = create_benchmark_datasets(
        eeg_array=eeg_array,
        eog_array=eog_array,
        emg_array=emg_array,
        noise_type=args.noise_type,
        train_snr_levels=args.train_snr_levels,
        val_snr_levels=args.val_snr_levels,
        test_snr_levels=args.test_snr_levels,
        seed=args.seed,
    )
    train_data = {name: tensor.to(device) for name, tensor in stack_dataset(train_set, args.noise_type).items()}
    val_data = {name: tensor.to(device) for name, tensor in stack_dataset(val_set, args.noise_type).items()}
    test_data = {name: tensor.to(device) for name, tensor in stack_dataset(test_set, args.noise_type).items()}
    del train_set, val_set, test_set
    print(f"Train/val/test sizes: {train_data['noisy'].size(0)} / {val_data['noisy'].size(0)} / {test_data['noisy'].size(0)}")

    if args.corruption_prob > 0:
        # validation: half of the samples with recording artifacts, so the checkpoint is selected on both conditions
        val_data = make_corrupted_set(val_data, "mixed", args)

    cfg = SpecWaveUNetConfig(
        fs=args.fs,
        signal_length=args.signal_length,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        unet_channels=[int(value) for value in args.unet_channels.split(",")],
        num_transformer_layers=args.num_transformer_layers,
        num_attention_heads=args.num_attention_heads,
        dropout=args.dropout,
        use_spectrum_branch=not args.no_spectrum_branch,
        use_waveform_branch=not args.no_waveform_branch,
        use_cross_domain_attention=not args.no_cross_domain_attention,
        use_mixture_consistency=not args.no_mixture_consistency,
        use_multistage_attention=not args.no_multistage_attention,
    )
    print("Config:", cfg)
    model = SpecWaveUNet(cfg).to(device)
    model_summary = summary(model, input_size=(8, 1, args.signal_length), device=str(device), verbose=0)
    num_parameters = int(model_summary.trainable_params)
    print(f"Trainable parameters: {num_parameters}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    history = {"train": [], "val": []}
    best_score = float("inf")
    best_path = os.path.join(args.save_dir, "best.pt")

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_metrics = train_one_epoch(model, train_data, optimizer, device, args, generator)
        val_metrics = evaluate(model, val_data, device, args, by_snr=False, include_frequency=False)
        scheduler.step()
        history["train"].append(train_metrics)
        history["val"].append(val_metrics)

        score = model_selection_score(val_metrics)
        is_best = score < best_score
        if is_best:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_score": best_score,
                    "config": vars(cfg),
                },
                best_path,
            )

        elapsed = time.time() - start_time
        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] time={elapsed:.1f}s | "
            f"train_loss={train_metrics['loss']:.4f} | "
            f"val_rrmse_t={val_metrics['rrmse_temporal']:.4f} | "
            f"val_rrmse_s={val_metrics['rrmse_spectral']:.4f} | "
            f"val_cc={val_metrics['cc']:.4f} | "
            f"val_snr_imp={val_metrics['snr_improvement_db']:.3f} dB "
            f"{'BEST' if is_best else ''}",
            flush=True,
        )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    results = {
        "num_parameters": num_parameters,
        "best_epoch": checkpoint["epoch"],
        "test": evaluate(model, test_data, device, args, by_snr=True, include_frequency=True),
    }
    if args.corruption_prob > 0 or args.eval_corrupted_test:
        results["test_corrupted"] = {}
        for condition_name in CONDITION_NAMES:
            corrupted_test_data = make_corrupted_set(test_data, condition_name, args)
            condition_metrics = evaluate(model, corrupted_test_data, device, args, by_snr=False, include_frequency=True)
            results["test_corrupted"][condition_name] = condition_metrics
            print(
                f"TEST {condition_name}: Rt={condition_metrics['rrmse_temporal']:.4f} "
                f"CC={condition_metrics['cc']:.4f} other_cc={condition_metrics.get('other_cc', float('nan')):.4f}"
            )

    print("\n========== TEST ==========")
    printable = {name: value for name, value in results["test"].items() if name != "by_snr"}
    print(json.dumps(printable, indent=2))

    with open(os.path.join(args.save_dir, "test_metrics.json"), "w") as file:
        json.dump(results, file, indent=2)
    with open(os.path.join(args.save_dir, "history.json"), "w") as file:
        json.dump(history, file, indent=2)
    with open(os.path.join(args.save_dir, "config.json"), "w") as file:
        json.dump(vars(args), file, indent=2)
    print(f"\nSaved to: {args.save_dir}")


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Train EEGSepNet on an EEGDenoiseNet benchmark")

    # data
    parser.add_argument("--eeg-npy", type=str, default="data/EEG_all_epochs.npy")
    parser.add_argument("--eog-npy", type=str, default="data/EOG_all_epochs.npy")
    parser.add_argument("--emg-npy", type=str, default="data/EMG_all_epochs.npy")
    parser.add_argument("--noise-type", type=str, required=True, choices=["EOG", "EMG", "MIXED"])
    parser.add_argument("--train-snr-levels", type=str, default="-7,-6,-5,-4,-3,-2,-1,0,1,2")
    parser.add_argument("--val-snr-levels", type=str, default="-7,-6,-5,-4,-3,-2,-1,0,1,2")
    parser.add_argument("--test-snr-levels", type=str, default="-7,-6,-5,-4,-3,-2,-1,0,1,2")

    # dynamic mixing is always used (paper protocol): p = 0.5, SNR uniform in [-7, 2] dB
    parser.add_argument("--dynamic-mix-prob", type=float, default=0.5)
    parser.add_argument("--dynamic-mix-snr-min", type=float, default=-7.0)
    parser.add_argument("--dynamic-mix-snr-max", type=float, default=2.0)

    # recording-artifact augmentation (C-MIXED-1-O): interference (SNR in --other-snr-min/max), electrode
    # movement, impedance variation, amplifier saturation; see recording_artifacts.py
    parser.add_argument("--corruption-prob", type=float, default=0.0)
    parser.add_argument("--other-snr-min", type=float, default=-5.0)
    parser.add_argument("--other-snr-max", type=float, default=5.0)
    parser.add_argument("--movement-snr-min", type=float, default=-5.0)
    parser.add_argument("--movement-snr-max", type=float, default=5.0)
    parser.add_argument("--eval-corrupted-test", action="store_true", default=False)

    # training
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="force CPU (same as --device cpu)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto | cuda | cuda:N (NVIDIA GPU index, Windows/Linux) | mps (MacBook Apple Silicon) | cpu",
    )

    # signal
    parser.add_argument("--fs", type=float, default=256.0)
    parser.add_argument("--signal-length", type=int, default=512)

    # model
    parser.add_argument("--n-fft", type=int, default=64)
    parser.add_argument("--hop-length", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no-spectrum-branch", action="store_true", default=False)
    parser.add_argument("--no-waveform-branch", action="store_true", default=False)
    parser.add_argument("--no-mixture-consistency", action="store_true", default=False)
    parser.add_argument("--unet-channels", type=str, default="32,48,64,96,128",
                        help="channels of the U-Net levels; the number of values is the U-Net depth (5 = full model)")
    parser.add_argument("--num-transformer-layers", type=int, default=2)
    parser.add_argument("--num-attention-heads", type=int, default=4)
    parser.add_argument("--no-multistage-attention", action="store_true", default=False,
                        help="ablation: no self-attention over the skip features and the bottleneck of each U-Net")
    parser.add_argument("--no-cross-domain-attention", action="store_true", default=False)

    # loss
    parser.add_argument("--lambda-eeg", type=float, default=1.0)
    # 0.2: chosen from {0.1, 0.2, 0.5} by validation RRMSE_t on C-MIXED-1-O
    parser.add_argument("--lambda-artifact", type=float, default=0.2)
    parser.add_argument("--lambda-stage1", type=float, default=0.1)

    # save
    parser.add_argument("--save-dir", type=str, default="./runs/specwave")

    main(parser.parse_args())
