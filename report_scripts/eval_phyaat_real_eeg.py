"""Real EEG without ground truth: EEGSepNet, EEGIFNet and Band2CleanFormer on the PhyAAt dataset.

PhyAAt (Bajaj et al., arXiv:2005.11577): 14-channel Emotiv EPOC EEG at 128 Hz, https://phyaat.github.io.
Download one subject (here S1) into data/phyaat:
    curl -L -o S1.tar.gz https://github.com/Nikeshbajaj/PhyaatDataset/raw/master/Signals/S1.tar.gz
    tar -xzf S1.tar.gz -C data/phyaat            # gives data/phyaat/S1/S1_Signals.csv

Steps per subject: high-pass 0.5 Hz, resample 128 -> 256 Hz, cut 2 s segments per channel, scale each segment
by its own std (as in training), run each trained model, scale back to microvolts.
No retraining: every model is loaded from runs/dynmix/<method>/<benchmark>/best.pt.

Output per subject: <output-folder>/phyaat_<subject>_methods.npz with
    noisy                                (channels, segments, 512) recorded EEG in microvolts
    mask_frontal_large                   (channels, segments) frontal segments with a large deflection
    sources_EEGSepNet_<benchmark>        (channels, segments, 4, 512) EEG, EOG, EMG and other outputs
    eeg_<baseline>_<benchmark>           (channels, segments, 512) EEG estimate of a baseline
and <output-folder>/phyaat_methods_summary.json with the band-power change (dB) on the large frontal segments.

Example:
    python report_scripts/eval_phyaat_real_eeg.py --subjects S1 S2 S3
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
import pandas as pd
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

from model_specwave_unet import build_specwave_model
from train_sota_baselines import build_model

EEG_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
SOURCE_FS = 128.0
TARGET_FS = 256.0
SEGMENT_LENGTH = 512
BASELINE_FOLDERS = {"EEGIFNet": "eegifnet", "Band2CleanFormer": "band2cleanformer"}
BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 12.0), "beta": (12.0, 30.0), "gamma": (30.0, 45.0)}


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
    model.eval()
    return model.to(device)


@torch.no_grad()
def run_model(model, segments_uv, device, output_key, batch_size=256):
    """segments_uv (N, 512) -> model output in microvolts: (N, 4, 512) for 'sources', (N, 1, 512) for 'y_hat'."""
    all_outputs = []
    for start in range(0, segments_uv.shape[0], batch_size):
        batch = torch.from_numpy(segments_uv[start:start + batch_size, :]).float().to(device)
        segment_std = batch.std(dim=-1, keepdim=True).clamp_min(1e-8)
        noisy = (batch / segment_std).unsqueeze(1)
        output = model(noisy)[output_key] * segment_std.unsqueeze(1)
        all_outputs.append(output.cpu().numpy())
    return np.concatenate(all_outputs, axis=0)


def band_power(segments):
    """Band powers (..., num_bands) from the Welch PSD of segments (..., 512)."""
    frequencies, psd = welch(segments, fs=TARGET_FS, nperseg=256, axis=-1)
    powers = []
    for low, high in BANDS.values():
        in_band = (frequencies >= low) & (frequencies < high)
        powers.append(psd[..., in_band].sum(axis=-1))
    return np.stack(powers, axis=-1)


def load_subject(data_folder, subject):
    """Recorded EEG of one subject as 2 s segments at 256 Hz: (channels, segments, 512) in microvolts."""
    table = pd.read_csv(os.path.join(data_folder, subject, f"{subject}_Signals.csv"))
    raw_eeg = table[EEG_CHANNELS].to_numpy(dtype=np.float64).T
    highpass = butter(4, 0.5, btype="highpass", fs=SOURCE_FS, output="sos")
    filtered_eeg = sosfiltfilt(highpass, raw_eeg, axis=-1)
    eeg_256 = resample_poly(filtered_eeg, up=2, down=1, axis=-1)
    num_segments = eeg_256.shape[1] // SEGMENT_LENGTH
    usable_length = num_segments * SEGMENT_LENGTH
    return eeg_256[:, :usable_length].reshape(len(EEG_CHANNELS), num_segments, SEGMENT_LENGTH)


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    summary = {}
    for subject in args.subjects:
        segments = load_subject(args.data_folder, subject)
        num_channels, num_segments, _ = segments.shape
        flat_segments = segments.reshape(-1, SEGMENT_LENGTH).astype(np.float32)
        arrays = {"noisy": segments.astype(np.float32)}

        # frontal segments with a large deflection (peak to peak above four times the median of the subject)
        peak_to_peak = np.ptp(segments, axis=-1)
        frontal_large = np.zeros_like(peak_to_peak, dtype=bool)
        frontal_ids = [EEG_CHANNELS.index(name) for name in ["AF3", "AF4", "F7", "F8"]]
        frontal_large[frontal_ids, :] = peak_to_peak[frontal_ids, :] > 4.0 * np.median(peak_to_peak)
        arrays["mask_frontal_large"] = frontal_large
        raw_band = band_power(segments[frontal_large, :])
        subject_summary = {"duration_min": num_segments * 2.0 / 60.0, "num_frontal_large": int(frontal_large.sum())}

        for benchmark in args.benchmarks:
            estimates = {}
            specwave_dir = os.path.join(args.runs_root, "specwave", benchmark)
            model = load_specwave(specwave_dir, device)
            sources = run_model(model, flat_segments, device, "sources")
            sources = sources.reshape(num_channels, num_segments, 4, SEGMENT_LENGTH)
            arrays[f"sources_EEGSepNet_{benchmark}"] = sources.astype(np.float32)
            estimates["EEGSepNet"] = sources[:, :, 0, :]
            for method_name, folder in BASELINE_FOLDERS.items():
                model = load_baseline(os.path.join(args.runs_root, folder, benchmark), device)
                eeg = run_model(model, flat_segments, device, "y_hat")[:, 0, :]
                eeg = eeg.reshape(num_channels, num_segments, SEGMENT_LENGTH)
                arrays[f"eeg_{method_name}_{benchmark}"] = eeg.astype(np.float32)
                estimates[method_name] = eeg
            for method_name, eeg in estimates.items():
                estimate_band = band_power(eeg[frontal_large, :])
                change_db = 10.0 * np.log10(estimate_band.mean(axis=0) / raw_band.mean(axis=0))
                subject_summary[f"{method_name}_{benchmark}_band_change_db"] = dict(
                    zip(BANDS.keys(), np.round(change_db, 2).tolist())
                )
        summary[subject] = subject_summary
        np.savez_compressed(os.path.join(args.output_folder, f"phyaat_{subject}_methods.npz"), **arrays)
        print(subject, json.dumps(subject_summary, indent=1), flush=True)
    with open(os.path.join(args.output_folder, "phyaat_methods_summary.json"), "w") as file:
        json.dump(summary, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("EEGSepNet and baselines on real PhyAAt EEG")
    parser.add_argument("--data-folder", default="data/phyaat")
    parser.add_argument("--subjects", nargs="+", default=["S1", "S2", "S3"])
    parser.add_argument("--benchmarks", nargs="+", default=["EOG2", "MIXED_O"])
    parser.add_argument("--runs-root", default="runs/dynmix")
    parser.add_argument("--output-folder", default="runs/phyaat")
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
