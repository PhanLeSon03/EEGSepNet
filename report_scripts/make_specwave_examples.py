"""Example decompositions of the final EEGSepNet models for the separation figures.

clean_*  the C-MIXED-1 model (runs/dynmix/specwave/MIXED) on the original C-MIXED-1 test set
other_*  the C-MIXED-1-O model (runs/dynmix/specwave/MIXED_O) on the C-MIXED-1-O test set with all four
         artifact groups (left out while that run has not finished)

One example per SNR level in --example-snr-levels, chosen with a fixed generator. Keys follow
make_specwave_report.py: <prefix>_noisy, <prefix>_true_sources, <prefix>_snr_db, <prefix>_pred_SpecWave.
<prefix>_eeg_EEGIFNet and <prefix>_eeg_Band2CleanFormer hold the EEG estimates of the two baselines, trained on the
same benchmark (runs/dynmix/<method>/MIXED and MIXED_O), on the same segments.

Example:
    python report_scripts/make_specwave_examples.py --output runs/dynmix/specwave/MIXED_examples.npz
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import os
from types import SimpleNamespace

import numpy as np
import torch

from eeg_denoise.training import select_device
from load_dataset import create_benchmark_datasets
from model_specwave_unet import build_specwave_model
from recording_artifacts import make_corrupted_set
from train_sota_baselines import build_model
from train_specwave_EEGDenoiseNet import stack_dataset

# baseline name in the output keys -> run folder name under --baseline-root
BASELINE_RUNS = {"EEGIFNet": "eegifnet", "Band2CleanFormer": "band2cleanformer"}


def load_specwave(run_dir, device):
    checkpoint = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model = build_specwave_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_baseline(run_dir, device):
    with open(os.path.join(run_dir, "config.json")) as file:
        run_args = SimpleNamespace(**json.load(file))
    model, _ = build_model(run_args)
    checkpoint = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def collect_baseline_eeg(baseline_root, run_name, data, example_indices, device):
    """EEG estimates of every baseline in BASELINE_RUNS trained on run_name (MIXED or MIXED_O)."""
    noisy = data["noisy"][example_indices, :, :]
    baseline_eeg = {}
    for baseline_name, baseline_folder in BASELINE_RUNS.items():
        run_dir = os.path.join(baseline_root, baseline_folder, run_name)
        baseline_model = load_baseline(run_dir, device)
        baseline_eeg[f"eeg_{baseline_name}"] = baseline_model(noisy)["y_hat"][:, 0, :].cpu().numpy()
    return baseline_eeg


@torch.no_grad()
def collect_examples(model, data, example_indices):
    noisy = data["noisy"][example_indices, :, :]
    return {
        "noisy": noisy.cpu().numpy(),
        "true_sources": data["sources"][example_indices, :, :].cpu().numpy(),
        "snr_db": data["snr_db"][example_indices].cpu().numpy(),
        "pred_SpecWave": model(noisy)["sources"].cpu().numpy(),
    }


def main(args):
    device = select_device(args.cpu)
    datasets = create_benchmark_datasets(
        eeg_array=np.load(args.eeg_npy),
        eog_array=np.load(args.eog_npy),
        emg_array=np.load(args.emg_npy),
        noise_type="MIXED",
        train_snr_levels=args.snr_levels,
        val_snr_levels=args.snr_levels,
        test_snr_levels=args.snr_levels,
        seed=args.seed,
    )
    test_data = {name: tensor.to(device) for name, tensor in stack_dataset(datasets[2], "MIXED").items()}
    del datasets

    snr_values = test_data["snr_db"].cpu().numpy()
    example_rng = np.random.default_rng(args.seed)
    # every test pair occurs at all SNR levels; with --exclude-npz, segments whose clean EEG was already shown
    # (and segments chosen for an earlier level) are skipped, so every example shows a different EEG segment
    clean_eeg = test_data["sources"][:, 0, :].cpu().numpy()
    used_eeg = []
    if args.exclude_npz:
        excluded_examples = np.load(args.exclude_npz)
        for shown_eeg in excluded_examples["clean_true_sources"][:, 0, :]:
            used_eeg.append(shown_eeg)
    example_indices = []
    for snr_level in args.example_snr_levels:
        candidates = np.flatnonzero(np.isclose(snr_values, snr_level))
        for candidate_index in example_rng.permutation(candidates):
            candidate_eeg = clean_eeg[candidate_index, :]
            is_used = args.exclude_npz and any(
                abs(np.corrcoef(candidate_eeg, shown_eeg)[0, 1]) > 0.99 for shown_eeg in used_eeg
            )
            if not is_used:
                break
        example_indices.append(int(candidate_index))
        used_eeg.append(clean_eeg[candidate_index, :])

    arrays = {}
    clean_examples = collect_examples(load_specwave(args.clean_run, device), test_data, example_indices)
    clean_examples.update(collect_baseline_eeg(args.baseline_root, "MIXED", test_data, example_indices, device))
    for name, value in clean_examples.items():
        arrays[f"clean_{name}"] = value
    if os.path.exists(os.path.join(args.corrupted_run, "test_metrics.json")):
        # the C-MIXED-1-O test set with all four artifact groups, generated as in training
        with open(os.path.join(args.corrupted_run, "config.json")) as file:
            corrupted_args = SimpleNamespace(**json.load(file))
        corrupted_test_data = make_corrupted_set(test_data, "all", corrupted_args)
        other_examples = collect_examples(load_specwave(args.corrupted_run, device), corrupted_test_data, example_indices)
        other_examples.update(
            collect_baseline_eeg(args.baseline_root, "MIXED_O", corrupted_test_data, example_indices, device)
        )
        for name, value in other_examples.items():
            arrays[f"other_{name}"] = value
    else:
        print(f"No finished run in {args.corrupted_run}; C-MIXED-1-O examples left out")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, **arrays)
    print(f"Saved {args.output}")


def parse_args():
    parser = argparse.ArgumentParser("Example decompositions of the final EEGSepNet models")
    parser.add_argument("--eeg-npy", default="data/EEG_all_epochs.npy")
    parser.add_argument("--eog-npy", default="data/EOG_all_epochs.npy")
    parser.add_argument("--emg-npy", default="data/EMG_all_epochs.npy")
    parser.add_argument("--snr-levels", default="-7,-6,-5,-4,-3,-2,-1,0,1,2")
    parser.add_argument("--clean-run", default="runs/dynmix/specwave/MIXED")
    parser.add_argument("--corrupted-run", default="runs/dynmix/specwave/MIXED_O")
    parser.add_argument("--baseline-root", default="runs/dynmix",
                        help="folder with the baseline runs <method>/MIXED and <method>/MIXED_O")
    parser.add_argument("--example-snr-levels", type=float, nargs="+", default=[-5.0, 0.0])
    parser.add_argument("--output", default="runs/dynmix/specwave/MIXED_examples.npz")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-npz", default="",
                        help="example file whose segments are not shown again (e.g. the one of the main figures)")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
