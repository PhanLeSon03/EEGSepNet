"""Real-EEG figures of the paper from the outputs of eval_phyaat_real_eeg.py (one figure per PhyAAt subject).

Main text (Figures 8-10), models trained on C-EOG-2:
    real_eeg_phyaat_<subject>.pdf          top: recorded EEG and the EEG estimates of the three methods;
                                           bottom: the EOG, EMG and other outputs of EEGSepNet
Appendix (Figures A.1-A.3), models trained on C-MIXED-1-O:
    real_eeg_phyaat_<subject>_mixed_o.pdf  rows: EEG (recorded and estimates), then EEGSepNet EOG, EMG and other

Example:
    python report_scripts/make_phyaat_figures.py --input-folder runs/phyaat --figure-folder paper_specwave/figures
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EEG_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
# (description, (channel index, segment index)) of the two segments shown per subject. The segments were chosen
# from the recorded EEG only: an ocular artifact on AF3 (AF3 and AF4 correlated above 0.8, both above twice their
# median peak to peak), and either the large T8 artifact of S1 or the temporal segment with the highest gamma share.
SUBJECT_EXAMPLES = {
    "S1": [("ocular artifact", (0, 692)), ("large artifact", (9, 535))],
    "S2": [("ocular artifact", (0, 541)), ("high-frequency activity", (12, 757))],
    "S3": [("ocular artifact", (0, 343)), ("high-frequency activity", (9, 758))],
}
EEG_STYLES = [("EEGIFNet", "#c0392b", 0.9), ("Band2CleanFormer", "#7d3c98", 0.9), ("EEGSepNet", "#1f5fa8", 1.2)]
SOURCE_STYLES = [("EOG", 1, "#d9822b"), ("EMG", 2, "#3a9a5b"), ("other", 3, "#5d6d7e")]
TIME = np.arange(512) / 256.0


def plot_eeg_estimates(axis, data, benchmark, channel_id, segment_id):
    """Recorded EEG and the EEG estimates of the three methods."""
    axis.plot(TIME, data["noisy"][channel_id, segment_id, :], color="0.6", lw=0.9, label="Recorded EEG")
    sources = data[f"sources_EEGSepNet_{benchmark}"][channel_id, segment_id, :, :]
    for method_name, color, width in EEG_STYLES:
        if method_name == "EEGSepNet":
            eeg = sources[0, :]
        else:
            eeg = data[f"eeg_{method_name}_{benchmark}"][channel_id, segment_id, :]
        axis.plot(TIME, eeg, color=color, lw=width, label=f"{method_name} EEG")


def legend_handles(eeg_axis):
    """Legend order: recorded EEG, EEGSepNet, EEGIFNet, Band2CleanFormer."""
    lines = list(eeg_axis.lines)
    return [lines[0], lines[3], lines[1], lines[2]]


def style_axis(axis):
    axis.tick_params(labelsize=7)
    axis.spines[["top", "right"]].set_visible(False)


def make_main_figure(data, subject, benchmark, output_pdf):
    """Two segments; top: EEG estimates, bottom: the three artifact outputs of EEGSepNet in one axis."""
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})
    for column, (description, (channel_id, segment_id)) in enumerate(SUBJECT_EXAMPLES[subject]):
        top_axis = axes[0, column]
        bottom_axis = axes[1, column]
        plot_eeg_estimates(top_axis, data, benchmark, channel_id, segment_id)
        sources = data[f"sources_EEGSepNet_{benchmark}"][channel_id, segment_id, :, :]
        for label, source_index, color in SOURCE_STYLES:
            bottom_axis.plot(TIME, sources[source_index, :], color=color, lw=1.0, label=f"EEGSepNet {label}")
        top_axis.set_title(f"({'ab'[column]}) {EEG_CHANNELS[channel_id]}: {description}", fontsize=9)
        bottom_axis.set_xlabel("Time (s)", fontsize=8)
        style_axis(top_axis)
        style_axis(bottom_axis)
    axes[0, 0].set_ylabel("µV", fontsize=8)
    axes[1, 0].set_ylabel("µV", fontsize=8)
    handles = legend_handles(axes[0, 0]) + list(axes[1, 0].lines)
    labels = [handle.get_label() for handle in handles]
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.5)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(output_pdf)
    plt.close(figure)


def make_four_output_figure(data, subject, benchmark, output_pdf):
    """Two segments; rows: EEG estimates, then the EOG, EMG and other outputs of EEGSepNet."""
    figure, axes = plt.subplots(4, 2, figsize=(7.2, 6.4), sharex=True, gridspec_kw={"height_ratios": [1.6, 1.0, 1.0, 1.0]})
    for column, (description, (channel_id, segment_id)) in enumerate(SUBJECT_EXAMPLES[subject]):
        plot_eeg_estimates(axes[0, column], data, benchmark, channel_id, segment_id)
        axes[0, column].set_title(f"({'ab'[column]}) {EEG_CHANNELS[channel_id]}: {description}", fontsize=9)
        sources = data[f"sources_EEGSepNet_{benchmark}"][channel_id, segment_id, :, :]
        for row, (label, source_index, color) in enumerate(SOURCE_STYLES, start=1):
            axes[row, column].plot(TIME, sources[source_index, :], color=color, lw=1.0)
            if column == 0:
                axes[row, column].set_ylabel(f"{label[0].upper() + label[1:]} (µV)", fontsize=8)
        axes[3, column].set_xlabel("Time (s)", fontsize=8)
        for row in range(4):
            style_axis(axes[row, column])
    axes[0, 0].set_ylabel("EEG (µV)", fontsize=8)
    handles = legend_handles(axes[0, 0])
    labels = [handle.get_label() for handle in handles]
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=7.5)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(output_pdf)
    plt.close(figure)


def main(args):
    os.makedirs(args.figure_folder, exist_ok=True)
    for subject in SUBJECT_EXAMPLES:
        data = np.load(os.path.join(args.input_folder, f"phyaat_{subject}_methods.npz"))
        main_pdf = os.path.join(args.figure_folder, f"real_eeg_phyaat_{subject.lower()}.pdf")
        appendix_pdf = os.path.join(args.figure_folder, f"real_eeg_phyaat_{subject.lower()}_mixed_o.pdf")
        make_main_figure(data, subject, "EOG2", main_pdf)
        make_four_output_figure(data, subject, "MIXED_O", appendix_pdf)
        print("wrote", main_pdf, appendix_pdf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Real-EEG figures (PhyAAt)")
    parser.add_argument("--input-folder", default="runs/phyaat")
    parser.add_argument("--figure-folder", default="paper_specwave/figures")
    main(parser.parse_args())
