"""Waveform examples on C-EOG-2 (unseen test subjects) for EEGSepNet, EEGIFNet and Band2CleanFormer.

The example window is chosen without looking at any model output: the test window whose mean SNR over the nine
channels is the lowest (the strongest ocular artifact), or the one at the median mean SNR (--window-rule median).
--window-rule worst picks the worst case of EEGSepNet instead: the test window with its highest mean R_t.
All three channels shown come from that window, so the figure shows how the EOG decreases from the frontal to the
temporal electrodes. Every model sees each channel as a single-channel segment, as in the test metrics.

Example:
    python report_scripts/make_eog2_examples.py
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import os
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eeg_denoise.eog2_data import make_dataset, split_subjects
from eeg_denoise.training import select_device
from make_specwave_examples import load_specwave
from train_sota_baselines import build_model
from train_specwave_EOG2 import stack_eog2_dataset

METHOD_STYLES = [
    ("SpecWave", "EEGSepNet (ours)", "#1f5fbf"),
    ("EEGIFNet", "EEGIFNet", "#7f7f7f"),
    ("Band2CleanFormer", "Band2CleanFormer", "#e6862a"),
]


def load_baseline(run_dir, device):
    with open(os.path.join(run_dir, "config.json")) as file:
        run_args = SimpleNamespace(**json.load(file))
    model, _ = build_model(run_args)
    checkpoint = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval()


def rrmse_temporal(estimate, reference):
    return float(np.sqrt(np.mean((estimate - reference) ** 2)) / np.sqrt(np.mean(reference ** 2)))


def select_window(snr_db, num_channels, window_rule):
    mean_snr_per_window = snr_db.reshape(-1, num_channels).mean(axis=1)
    if window_rule == "lowest":
        return int(np.argmin(mean_snr_per_window)), mean_snr_per_window
    order = np.argsort(mean_snr_per_window)
    return int(order[len(order) // 2]), mean_snr_per_window


@torch.no_grad()
def specwave_window_rrmse(device, args, test_data, num_channels):
    """Mean R_t of EEGSepNet over the channels of every test window."""
    specwave_model = load_specwave(args.specwave_run, device)
    num_segments = test_data["noisy"].shape[0]
    segment_rrmse = np.zeros(num_segments)
    batch_size = 64
    for batch_start in range(0, num_segments, batch_size):
        batch_slice = slice(batch_start, min(batch_start + batch_size, num_segments))
        noisy_batch = test_data["noisy"][batch_slice, :, :].to(device)
        estimated_eeg = specwave_model(noisy_batch)["sources"][:, 0, :].cpu().numpy()
        clean_eeg = test_data["sources"][batch_slice, 0, :].numpy()
        error_rms = np.sqrt(np.mean((estimated_eeg - clean_eeg) ** 2, axis=1))
        clean_rms = np.sqrt(np.mean(clean_eeg ** 2, axis=1))
        segment_rrmse[batch_slice] = error_rms / clean_rms
    return segment_rrmse.reshape(-1, num_channels).mean(axis=1)


@torch.no_grad()
def predict_window(device, args, window_noisy):
    noisy_tensor = torch.from_numpy(window_noisy).to(device)
    predictions = {}
    specwave_model = load_specwave(args.specwave_run, device)
    specwave_sources = specwave_model(noisy_tensor)["sources"].cpu().numpy()
    predictions["SpecWave"] = specwave_sources[:, 0, :]
    predictions["SpecWave_eog"] = specwave_sources[:, 1, :]
    eegifnet_model = load_baseline(args.eegifnet_run, device)
    predictions["EEGIFNet"] = eegifnet_model(noisy_tensor)["y_hat"].cpu().numpy()[:, 0, :]
    band2cleanformer_model = load_baseline(args.band2cleanformer_run, device)
    predictions["Band2CleanFormer"] = band2cleanformer_model(noisy_tensor)["y_hat"].cpu().numpy()[:, 0, :]
    return predictions


def plot_examples(path, window_data, channel_names, shown_channels, fs, title):
    time_axis = np.arange(window_data["noisy"].shape[-1]) / fs
    num_rows = 2 + len(METHOD_STYLES)
    figure, axes = plt.subplots(num_rows, len(shown_channels), figsize=(11, 7.6), sharex=True, squeeze=False)
    for column, channel_name in enumerate(shown_channels):
        channel = channel_names.index(channel_name)
        noisy = window_data["noisy"][channel, :]
        clean = window_data["clean"][channel, :]
        true_eog = window_data["eog"][channel, :]
        axis = axes[0, column]
        axis.plot(time_axis, noisy, color="#bbbbbb", linewidth=0.9, label="contaminated")
        axis.plot(time_axis, clean, color="#222222", linewidth=0.9, label="clean EEG")
        axis.set_title(f"{channel_name} (SNR {window_data['snr_db'][channel]:.1f} dB)", fontsize=10)
        for row, (method_key, method_label, color) in enumerate(METHOD_STYLES, start=1):
            estimate = window_data[method_key][channel, :]
            axis = axes[row, column]
            axis.plot(time_axis, clean, color="#222222", linewidth=0.9, label="clean EEG")
            axis.plot(time_axis, estimate, color=color, linewidth=0.9, alpha=0.9, label=method_label)
            axis.text(0.99, 0.95, rf"$R_t$={rrmse_temporal(estimate, clean):.2f}", transform=axis.transAxes,
                      ha="right", va="top", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        axis = axes[num_rows - 1, column]
        estimated_eog = window_data["SpecWave_eog"][channel, :]
        axis.plot(time_axis, true_eog, color="#222222", linewidth=0.9, label="true EOG")
        axis.plot(time_axis, estimated_eog, color="#1f5fbf", linewidth=0.9, alpha=0.9, label="EEGSepNet EOG")
        axis.text(0.99, 0.95, f"CC={np.corrcoef(estimated_eog, true_eog)[0, 1]:.2f}", transform=axis.transAxes,
                  ha="right", va="top", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        axes[num_rows - 1, column].set_xlabel("Time (s)")
    row_labels = ["Input"] + [label.replace(" (ours)", "") for _, label, _ in METHOD_STYLES] + ["EOG output"]
    for row, row_label in enumerate(row_labels):
        axes[row, 0].set_ylabel(row_label, fontsize=9)
        axes[row, len(shown_channels) - 1].legend(loc="lower right", fontsize=7, frameon=False)
    for axis in axes.flat:
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.25, linewidth=0.5)
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main(args):
    device = select_device(args.cpu)
    with open(os.path.join(args.eegifnet_run, "config.json")) as file:
        data_args = SimpleNamespace(**json.load(file))
    _, _, test_ids = split_subjects(
        num_subjects=data_args.num_subjects,
        train_ratio=data_args.train_ratio,
        val_ratio=data_args.val_ratio,
        seed=args.split_seed,
    )
    test_dataset = make_dataset(data_args, test_ids)
    channel_names = list(test_dataset.channel_names)
    num_channels = len(channel_names)
    test_data = stack_eog2_dataset(test_dataset)
    snr_db = test_data["snr_db"].numpy()
    if args.window_rule == "worst":
        mean_snr_per_window = snr_db.reshape(-1, num_channels).mean(axis=1)
        mean_rrmse_per_window = specwave_window_rrmse(device, args, test_data, num_channels)
        window_index = int(np.argmax(mean_rrmse_per_window))
        print(f"EEGSepNet mean R_t per window: median {np.median(mean_rrmse_per_window):.3f}, "
              f"worst {mean_rrmse_per_window[window_index]:.3f}")
    else:
        window_index, mean_snr_per_window = select_window(snr_db, num_channels, args.window_rule)
    window_sample = test_dataset.samples[window_index]
    first_segment = window_index * num_channels
    segment_slice = slice(first_segment, first_segment + num_channels)
    window_noisy = test_data["noisy"][segment_slice, :, :].numpy()
    print(f"Test subjects {test_ids}; {len(mean_snr_per_window)} windows; window {window_index} "
          f"(subject {window_sample['subject_id']}, start {window_sample['start'] / data_args.fs:.1f} s, "
          f"mean SNR {mean_snr_per_window[window_index]:.2f} dB)")

    window_data = {
        "noisy": window_noisy[:, 0, :],
        "clean": test_data["sources"][segment_slice, 0, :].numpy(),
        "eog": test_data["sources"][segment_slice, 1, :].numpy(),
        "snr_db": snr_db[segment_slice],
    }
    window_data.update(predict_window(device, args, window_noisy))
    for channel_name in args.channels:
        channel = channel_names.index(channel_name)
        scores = ", ".join(
            f"{method_key} {rrmse_temporal(window_data[method_key][channel, :], window_data['clean'][channel, :]):.3f}"
            for method_key, _, _ in METHOD_STYLES
        )
        print(f"{channel_name}: SNR {window_data['snr_db'][channel]:.2f} dB; Rt {scores}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, channel_names=np.array(channel_names), window_index=window_index,
             subject_id=window_sample["subject_id"], start_sample=window_sample["start"], **window_data)
    title = (f"C-EOG-2, unseen test subject {window_sample['subject_id']}, "
             f"{window_sample['start'] / data_args.fs:.0f}-{window_sample['start'] / data_args.fs + 2:.0f} s")
    plot_examples(args.figure, window_data, channel_names, args.channels, data_args.fs, title)
    print(f"Saved {args.output} and {args.figure}")


def parse_args():
    parser = argparse.ArgumentParser("Waveform examples on C-EOG-2")
    parser.add_argument("--specwave-run", default="runs/dynmix/specwave/EOG2")
    parser.add_argument("--eegifnet-run", default="runs/dynmix/eegifnet/EOG2")
    parser.add_argument("--band2cleanformer-run", default="runs/dynmix/band2cleanformer/EOG2")
    parser.add_argument("--window-rule", choices=["lowest", "median", "worst"], default="lowest")
    parser.add_argument("--channels", nargs="+", default=["FP1", "F7", "T3"])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/dynmix/specwave/EOG2_examples.npz")
    parser.add_argument("--figure", default="paper_specwave/figures/separation_eog2.pdf")
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
