"""Signal thumbnails for the overview figure of EEGSepNet (paper_specwave/figures/overview.tex).

Uses one C-MIXED-1-O test example from make_specwave_examples.py (all four sources present) and the C-MIXED-1-O
model, and saves borderless images: the input waveform, its spectrogram, the four source masks and the four output
waveforms.

Example:
    python report_scripts/make_overview_assets.py
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from make_specwave_examples import load_specwave

SOURCE_NAMES = ["eeg", "eog", "emg", "other"]
SOURCE_COLORS = ["#1f5fbf", "#2e9e4f", "#d62728", "#8c4fbf"]
MASK_COLORMAPS = ["Blues", "Greens", "Reds", "Purples"]


def save_waveform(path, waveform, color, y_limit):
    figure = plt.figure(figsize=(2.4, 0.55))
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.plot(waveform, color=color, linewidth=0.9)
    axis.set_xlim(0, len(waveform) - 1)
    axis.set_ylim(-y_limit, y_limit)
    axis.axis("off")
    figure.savefig(path, transparent=True)
    plt.close(figure)


def save_image(path, image, colormap, size):
    figure = plt.figure(figsize=size)
    axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
    axis.imshow(image, origin="lower", aspect="auto", cmap=colormap, interpolation="nearest")
    axis.axis("off")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)
    examples = np.load(args.examples)
    noisy = examples["other_noisy"][args.example_index:args.example_index + 1, :, :]
    model = load_specwave(args.run, torch.device("cpu"))
    with torch.no_grad():
        model_output = model(torch.from_numpy(noisy))
    predicted_sources = model_output["sources"].numpy()[0, :, :]
    source_masks = model_output["source_masks"].numpy()[0, :, :, :]
    print(f"Example {args.example_index}: SNR {examples['other_snr_db'][args.example_index]:.1f} dB, "
          f"masks {source_masks.shape}, max |sum of sources - input| "
          f"{np.abs(predicted_sources.sum(axis=0) - noisy[0, 0, :]).max():.2e}")

    noisy_waveform = noisy[0, 0, :]
    y_limit = 1.05 * np.abs(noisy_waveform).max()
    save_waveform(os.path.join(args.output_dir, "input.pdf"), noisy_waveform, "#333333", y_limit)
    for source_index, source_name in enumerate(SOURCE_NAMES):
        # every output on its own scale, so that the small EEG remains visible next to the blink
        source_y_limit = 1.05 * np.abs(predicted_sources[source_index, :]).max()
        save_waveform(os.path.join(args.output_dir, f"out_{source_name}.pdf"),
                      predicted_sources[source_index, :], SOURCE_COLORS[source_index], source_y_limit)
        save_image(os.path.join(args.output_dir, f"mask_{source_name}.png"),
                   source_masks[source_index, :, :], MASK_COLORMAPS[source_index], (1.0, 0.6))

    # magnitude spectrogram of the input with the frame layout of the model's masks
    num_frequencies = source_masks.shape[1]
    num_fft = 2 * (num_frequencies - 1)
    hop_length = noisy_waveform.shape[0] // (source_masks.shape[2] - 1)
    spectrum = torch.stft(torch.from_numpy(noisy_waveform), n_fft=num_fft, hop_length=hop_length,
                          window=torch.hann_window(num_fft), return_complex=True)
    log_magnitude = np.log1p(spectrum.abs().numpy())
    save_image(os.path.join(args.output_dir, "spectrogram.png"), log_magnitude[:, :], "magma", (1.4, 0.8))
    print(f"Saved thumbnails to {args.output_dir}")


def parse_args():
    parser = argparse.ArgumentParser("Thumbnails for the EEGSepNet overview figure")
    parser.add_argument("--examples", default="runs/dynmix/specwave/MIXED_examples.npz")
    parser.add_argument("--run", default="runs/dynmix/specwave/MIXED_O")
    parser.add_argument("--example-index", type=int, default=0)
    parser.add_argument("--output-dir", default="paper_specwave/figures/overview")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
