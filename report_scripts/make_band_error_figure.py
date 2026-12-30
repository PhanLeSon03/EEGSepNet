"""Bar plot of the absolute band-power error per EEG band for EEGSepNet, EEGIFNet and Band2CleanFormer on the five
benchmarks (paper figure figures/band_error_per_band.pdf). Reads runs/dynmix/<method>/<benchmark>/test_metrics.json;
C-MIXED-1-O uses the test set with all four recording-artifact groups."""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]
BAND_LABELS = ["$\\delta$", "$\\theta$", "$\\alpha$", "$\\beta$", "$\\gamma$"]
BENCHMARKS = [
    ("EOG2", "C-EOG-2"),
    ("MIXED_O", "C-MIXED-1-O"),
    ("EOG", "C-EOG-1"),
    ("EMG", "C-EMG-1"),
    ("MIXED", "C-MIXED-1"),
]
# same colors as the other method figures of the paper
METHODS = [
    ("specwave", "EEGSepNet (ours)", "#1f5fbf"),
    ("eegifnet", "EEGIFNet", "#7f7f7f"),
    ("band2cleanformer", "Band2CleanFormer", "#2e9e4f"),
]
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"


def read_band_errors(runs_root, method_name, benchmark_name):
    metrics_path = os.path.join(runs_root, method_name, benchmark_name, "test_metrics.json")
    with open(metrics_path) as metrics_file:
        run_metrics = json.load(metrics_file)
    if benchmark_name == "MIXED_O":
        test_metrics = run_metrics["test_corrupted"]["all"]
    else:
        test_metrics = run_metrics["test"]
    return np.array([test_metrics["band_power_absolute_error_" + band_name] for band_name in BAND_NAMES])


def make_figure(runs_root, output_path):
    figure, axes = plt.subplots(1, len(BENCHMARKS), figsize=(7.2, 2.0))
    band_positions = np.arange(len(BAND_NAMES))
    bar_width = 0.26
    for benchmark_index, (benchmark_name, benchmark_label) in enumerate(BENCHMARKS):
        axis = axes[benchmark_index]
        for method_index, (method_name, method_label, method_color) in enumerate(METHODS):
            band_errors = read_band_errors(runs_root, method_name, benchmark_name)
            bar_offset = (method_index - 1) * bar_width
            axis.bar(band_positions + bar_offset, band_errors, width=bar_width * 0.92, color=method_color,
                     label=method_label)
        axis.set_title(f"({'abcde'[benchmark_index]}) {benchmark_label}", fontsize=8, color=TEXT_COLOR)
        axis.set_xticks(band_positions)
        axis.set_xticklabels(BAND_LABELS, fontsize=8)
        axis.tick_params(axis="y", labelsize=6.5, colors=SECONDARY_TEXT_COLOR)
        axis.tick_params(axis="x", length=0, colors=TEXT_COLOR)
        axis.ticklabel_format(axis="y", style="plain")
        axis.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
        axis.set_axisbelow(True)
        for spine_name in ["top", "right"]:
            axis.spines[spine_name].set_visible(False)
        for spine_name in ["left", "bottom"]:
            axis.spines[spine_name].set_color(SECONDARY_TEXT_COLOR)
            axis.spines[spine_name].set_linewidth(0.6)
    axes[0].set_ylabel("Band-power error", fontsize=8, color=TEXT_COLOR)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False, fontsize=7.5)
    figure.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.6)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="runs/dynmix")
    parser.add_argument("--output", default="paper_specwave/figures/band_error_per_band.pdf")
    args = parser.parse_args()
    make_figure(args.runs_root, args.output)
    print(f"saved {args.output}")
