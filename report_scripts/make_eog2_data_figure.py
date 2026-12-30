"""Figure of the C-EOG-2 data: segment SNR per channel, and the SNR of the training and test segments.

    python report_scripts/make_eog2_data_figure.py   -> paper_specwave/figures/eog2_data.pdf
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eeg_denoise.eog2_data import make_dataset, split_subjects
from load_dataset import CROSS_EEG_DEFAULT_CHANNELS, CROSS_EEG_NUM_SUBJECTS
from train_specwave_EOG2 import stack_eog2_dataset

FIGURE_PATH = "paper_specwave/figures/eog2_data.pdf"
TRAIN_COLOR = "#257de0"
TEST_COLOR = "#f47230"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
FIXED_SNR_RANGE_DB = (-7.0, 2.0)


def load_segment_snr(recording_ids):
    """SNR (power dB) of every single-channel segment, and its channel index. Returns two arrays [N]."""
    data_args = types.SimpleNamespace(
        data_folder="cross_data",
        source_fs=200.0,
        target_fs=256.0,
        signal_length=512,
        stride=None,
        no_resample=False,
        no_normalize=False,
    )
    stacked_data = stack_eog2_dataset(make_dataset(data_args, recording_ids))
    segment_snr_db = stacked_data["snr_db"].numpy()
    num_channels = len(CROSS_EEG_DEFAULT_CHANNELS)
    # segments are stacked window by window, with the channels of a window in a row
    channel_index = np.arange(segment_snr_db.shape[0]) % num_channels
    return segment_snr_db, channel_index


def main():
    train_ids, _, test_ids = split_subjects(num_subjects=CROSS_EEG_NUM_SUBJECTS, train_ratio=0.8, val_ratio=0.1, seed=42)
    train_snr_db, train_channel_index = load_segment_snr(train_ids)
    test_snr_db, _ = load_segment_snr(test_ids)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": SECONDARY_TEXT_COLOR, "axes.labelcolor": TEXT_COLOR})
    figure, (channel_axis, histogram_axis) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})

    # (a) SNR per channel, training segments: the head model gives every electrode its own EOG strength
    channel_snr_list = [train_snr_db[train_channel_index == i] for i in range(len(CROSS_EEG_DEFAULT_CHANNELS))]
    box_parts = channel_axis.boxplot(
        channel_snr_list,
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": TEXT_COLOR, "linewidth": 1.5},
        whiskerprops={"color": SECONDARY_TEXT_COLOR},
        capprops={"color": SECONDARY_TEXT_COLOR},
    )
    for box in box_parts["boxes"]:
        box.set_facecolor(TRAIN_COLOR)
        box.set_alpha(0.6)
        box.set_edgecolor(TRAIN_COLOR)
    channel_axis.set_xticks(np.arange(1, len(CROSS_EEG_DEFAULT_CHANNELS) + 1))
    channel_axis.set_xticklabels(CROSS_EEG_DEFAULT_CHANNELS)
    channel_axis.set_ylabel("Segment SNR (dB)")
    channel_axis.set_title("(a) SNR per channel", loc="left", fontsize=9)

    # (b) SNR of the training and test segments, and the range of the fixed-SNR test
    bin_edges = np.arange(-24.0, 31.0, 2.0)
    histogram_axis.axvspan(FIXED_SNR_RANGE_DB[0], FIXED_SNR_RANGE_DB[1], facecolor="#e3e3e3", edgecolor="#b3b3b3", linewidth=0.6, zorder=0,
                           label="Fixed-SNR test range")
    histogram_axis.hist(train_snr_db, bins=bin_edges, density=True, histtype="step", linewidth=2, color=TRAIN_COLOR,
                        label="Training")
    histogram_axis.hist(test_snr_db, bins=bin_edges, density=True, histtype="step", linewidth=2, color=TEST_COLOR,
                        label="Test")
    histogram_axis.set_xlabel("Segment SNR (dB)")
    histogram_axis.set_ylabel("Density")
    histogram_axis.set_title("(b) Training and test segments", loc="left", fontsize=9)
    histogram_axis.set_ylim(0.0, 0.095)
    histogram_axis.legend(frameon=False, loc="upper right", fontsize=8)

    for axis in (channel_axis, histogram_axis):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.6)
        axis.set_axisbelow(True)

    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(FIGURE_PATH)), exist_ok=True)
    figure.savefig(FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}; training segments {train_snr_db.shape[0]}, test segments {test_snr_db.shape[0]}")
    print(f"median SNR per channel: {[round(float(np.median(values)), 1) for values in channel_snr_list]}")
    print(f"test SNR: 5th {np.percentile(test_snr_db, 5):.1f}, median {np.median(test_snr_db):.1f}, 95th {np.percentile(test_snr_db, 95):.1f}")


if __name__ == "__main__":
    main()
