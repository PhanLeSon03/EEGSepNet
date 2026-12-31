"""Train EEGSepNet on the semi-simulated multichannel EEG/EOG dataset of Klados and Bamidis (C-EOG-2).

Split by recording, resampling (200 -> 256 Hz), 2 s windows and per-channel normalization as in
eeg_denoise/eog2_data.py. Every channel of a window is one single-channel segment. Targets:
    EEG = pure EEG,  EOG = contaminated - pure,  EMG = 0,  other = 0
The SNR of a segment is not controlled; it is measured as 10*log10(P_EEG / P_EOG) (power dB).

Example:
    python train_specwave_EOG2.py --save-dir runs/dynmix/specwave/EOG2
    (dynamic mixing with the SNRs of the training segments and lambda_a = 0.2 are the defaults)
"""

import argparse
import json
import os
import time

import torch
from torchinfo import summary

from eeg_denoise.eog2_data import make_dataset, split_recordings_by_subject, split_subjects
from eeg_denoise.training import model_selection_score, select_device, set_seed
from load_dataset import CROSS_EEG_NUM_SUBJECTS
from model_specwave_unet import SpecWaveUNet, SpecWaveUNetConfig
from train_specwave_EEGDenoiseNet import evaluate, set_other_as_residual, train_one_epoch


def snr_db_of(clean: torch.Tensor, artifact: torch.Tensor) -> torch.Tensor:
    """SNR in power dB, 10*log10(P_clean / P_artifact) = 20*log10(RMS ratio), per segment. [N, 1, T] -> [N]."""
    clean_rms = torch.sqrt(clean.pow(2).mean(dim=(1, 2)) + 1e-12)
    artifact_rms = torch.sqrt(artifact.pow(2).mean(dim=(1, 2)) + 1e-12)
    return 20.0 * torch.log10(clean_rms / artifact_rms)


def stack_eog2_dataset(dataset) -> dict:
    """[windows, channels, T] -> single-channel segments [windows*channels, 1, T] with four source targets."""
    noisy_windows = torch.stack([torch.from_numpy(sample["x"]) for sample in dataset.samples], dim=0)
    clean_windows = torch.stack([torch.from_numpy(sample["clean"]) for sample in dataset.samples], dim=0)
    num_windows = noisy_windows.size(0)
    num_channels = noisy_windows.size(1)
    signal_length = noisy_windows.size(2)
    noisy = noisy_windows.reshape(num_windows * num_channels, 1, signal_length)
    clean = clean_windows.reshape(num_windows * num_channels, 1, signal_length)
    eog = noisy - clean
    zeros = torch.zeros_like(clean)
    sources = set_other_as_residual(noisy, torch.cat([clean, eog, zeros, zeros], dim=1))
    snr_db = snr_db_of(clean, eog).clamp(-60.0, 60.0)
    return {"noisy": noisy, "sources": sources, "snr_db": snr_db}


def make_controlled_snr_set(data: dict, snr_level_db: float) -> dict:
    """Rescale the true EOG of every segment to one SNR level (power dB) and re-standardize by the noisy std."""
    clean = data["sources"][:, 0:1, :]
    eog = data["sources"][:, 1:2, :]
    clean_rms = torch.sqrt(clean.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    eog_rms = torch.sqrt(eog.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    scale = clean_rms / (eog_rms * (10.0 ** (snr_level_db / 20.0)) + 1e-12)
    scaled_eog = eog * scale
    noisy = clean + scaled_eog
    noisy_std = noisy.std(dim=-1, keepdim=True).clamp_min(1e-8)
    zeros = torch.zeros_like(clean)
    sources = set_other_as_residual(noisy, torch.cat([clean, scaled_eog, zeros, zeros], dim=1)) / noisy_std
    snr_db = torch.full((noisy.size(0),), float(snr_level_db), device=noisy.device)
    return {"noisy": noisy / noisy_std, "sources": sources, "snr_db": snr_db}


def evaluate_all(model, test_data, device, args) -> dict:
    results = {"test": evaluate(model, test_data, device, args, by_snr=False, include_frequency=True)}
    results["test_by_controlled_snr"] = {}
    for snr_level_db in args.controlled_snr_levels:
        controlled_data = make_controlled_snr_set(test_data, snr_level_db)
        metrics = evaluate(model, controlled_data, device, args, by_snr=False, include_frequency=True)
        results["test_by_controlled_snr"][str(int(snr_level_db))] = metrics
    return results


def make_recording_split(args) -> tuple[list[int], list[int], list[int]]:
    """Train/val/test recording ids: by recording (paper), or by subject with --split-by-subject."""
    # configs of older runs have no split_by_subject: they used the split by recording
    if getattr(args, "split_by_subject", False):
        # two recordings per subject: train, validation and test subjects are all different
        return split_recordings_by_subject(
            num_subjects=args.num_subjects // 2,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.split_seed,
        )
    return split_subjects(
        num_subjects=args.num_subjects,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.split_seed,
    )


def main(args):
    set_seed(args.seed)
    device = select_device(args.cpu)
    os.makedirs(args.save_dir, exist_ok=True)

    train_ids, val_ids, test_ids = make_recording_split(args)
    train_data = {name: tensor.to(device) for name, tensor in stack_eog2_dataset(make_dataset(args, train_ids)).items()}
    val_data = {name: tensor.to(device) for name, tensor in stack_eog2_dataset(make_dataset(args, val_ids)).items()}
    test_data = {name: tensor.to(device) for name, tensor in stack_eog2_dataset(make_dataset(args, test_ids)).items()}
    print(f"Split by {'subject' if args.split_by_subject else 'recording'}; test recordings: {test_ids}")
    print(f"Recordings train/val/test: {len(train_ids)} / {len(val_ids)} / {len(test_ids)}")
    print(f"Segments train/val/test: {train_data['noisy'].size(0)} / {val_data['noisy'].size(0)} / {test_data['noisy'].size(0)}")
    print(f"Train SNR (dB): mean {train_data['snr_db'].mean().item():.2f}, "
          f"min {train_data['snr_db'].min().item():.2f}, max {train_data['snr_db'].max().item():.2f}")

    cfg = SpecWaveUNetConfig(
        fs=args.fs,
        signal_length=args.signal_length,
        unet_channels=[int(value) for value in args.unet_channels.split(",")],
        use_spectrum_branch=not args.no_spectrum_branch,
        use_waveform_branch=not args.no_waveform_branch,
        use_cross_domain_attention=not args.no_cross_domain_attention,
        use_mixture_consistency=not args.no_mixture_consistency,
        use_multistage_attention=not args.no_multistage_attention,
    )
    model = SpecWaveUNet(cfg).to(device)
    print("Config:", cfg)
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
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "config": vars(cfg)}, best_path)
        print(
            f"[Epoch {epoch:03d}/{args.epochs:03d}] time={time.time() - start_time:.1f}s | "
            f"train_loss={train_metrics['loss']:.4f} | val_rrmse_t={val_metrics['rrmse_temporal']:.4f} | "
            f"val_rrmse_s={val_metrics['rrmse_spectral']:.4f} | val_cc={val_metrics['cc']:.4f} | "
            f"val_snr_imp={val_metrics['snr_improvement_db']:.3f} dB {'BEST' if is_best else ''}",
            flush=True,
        )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    results = {
        "num_parameters": num_parameters,
        "best_epoch": checkpoint["epoch"],
        "splits": {"split_by_subject": args.split_by_subject,
                   "train_subjects": train_ids, "val_subjects": val_ids, "test_subjects": test_ids},
    }
    results.update(evaluate_all(model, test_data, device, args))

    test_metrics = results["test"]
    print(
        f"TEST: Rt={test_metrics['rrmse_temporal']:.4f} Rs={test_metrics['rrmse_spectral']:.4f} "
        f"CC={test_metrics['cc']:.4f} dSNR={test_metrics['snr_improvement_db']:.3f}"
    )
    with open(os.path.join(args.save_dir, "test_metrics.json"), "w") as file:
        json.dump(results, file, indent=2)
    with open(os.path.join(args.save_dir, "history.json"), "w") as file:
        json.dump(history, file, indent=2)
    with open(os.path.join(args.save_dir, "config.json"), "w") as file:
        json.dump(vars(args), file, indent=2)
    print(f"Saved to: {args.save_dir}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Train EEGSepNet on the semi-simulated EEG/EOG dataset (C-EOG-2)")

    # data
    parser.add_argument("--data-folder", type=str, default="cross_data")
    parser.add_argument("--source-fs", type=float, default=200.0)
    parser.add_argument("--target-fs", type=float, default=256.0)
    parser.add_argument("--signal-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--no-resample", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--num-subjects", type=int, default=CROSS_EEG_NUM_SUBJECTS,
                        help="number of recordings (the split is by recording)")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--split-by-subject", action="store_true", default=False,
                        help="subject-independent split: train, val and test recordings come from different subjects "
                             "(the ratios then apply to the 27 subjects)")
    parser.add_argument("--controlled-snr-levels", type=float, nargs="+",
                        default=[-7, -6, -5, -4, -3, -2, -1, 0, 1, 2])

    # training (batch of 288 segments = 32 windows x 9 channels)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=288)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42, help="training seed (initialization, batches, dynamic mixing)")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="seed of the recording split; keep 42 so every run is tested on the same recordings")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fs", type=float, default=256.0)

    # dynamic mixing is always used (paper protocol): p = 0.5, SNR drawn from the SNRs of the training segments,
    parser.add_argument("--dynamic-mix-prob", type=float, default=0.5)
    parser.add_argument("--dynamic-mix-snr-min", type=float, default=-7.0)
    parser.add_argument("--dynamic-mix-snr-max", type=float, default=2.0)
    parser.add_argument("--dynamic-mix-empirical-snr", action="store_true", default=True,
                        help="draw the remix SNR from the SNRs of the training segments (always on)")

    # model
    parser.add_argument("--no-spectrum-branch", action="store_true", default=False)
    parser.add_argument("--no-waveform-branch", action="store_true", default=False)
    parser.add_argument("--no-mixture-consistency", action="store_true", default=False)
    parser.add_argument("--no-multistage-attention", action="store_true", default=False,
                        help="ablation: no self-attention over the skip features and the bottleneck of each U-Net")
    parser.add_argument("--no-cross-domain-attention", action="store_true", default=False)
    parser.add_argument("--unet-channels", type=str, default="32,48,64,96,128",
                        help="channels of the U-Net levels; the number of values is the U-Net depth (5 = full model)")

    # loss
    parser.add_argument("--lambda-eeg", type=float, default=1.0)
    # 0.2: chosen from {0.1, 0.2, 0.5} by validation RRMSE_t on C-MIXED-1-O
    parser.add_argument("--lambda-artifact", type=float, default=0.2)
    parser.add_argument("--lambda-stage1", type=float, default=0.1)

    # output
    parser.add_argument("--save-dir", type=str, default="runs/dynmix/specwave/EOG2")
    return parser


if __name__ == "__main__":
    main(build_argument_parser().parse_args())
