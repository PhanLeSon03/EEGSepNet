"""Figure of the EEGDenoiseNet sources: average power spectra of the clean EEG, EOG and EMG segments, each segment
scaled to unit power.

    python report_scripts/make_eegdenoisenet_data_figure.py   -> paper_specwave/figures/eegdenoisenet_spectra.pdf
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

FIGURE_PATH = "paper_specwave/figures/eegdenoisenet_spectra.pdf"
SAMPLING_RATE = 256.0
SOURCE_COLORS = {"EEG": "#191919", "EOG": "#257de0", "EMG": "#f47230"}
SECONDARY_TEXT_COLOR = "#666666"
LABEL_FREQUENCIES_HZ = {"EEG": 100.0, "EOG": 25.0, "EMG": 100.0}


def unit_power(segments: np.ndarray) -> np.ndarray:
    """Scale every segment [N, T] to a mean power of one."""
    segment_power = np.mean(segments ** 2, axis=1, keepdims=True)
    return segments / np.sqrt(segment_power)


def mean_power_spectrum(segments: np.ndarray):
    """Welch power spectrum averaged over segments [N, T] -> (frequencies [F], power [F])."""
    frequencies, segment_power = welch(segments, fs=SAMPLING_RATE, nperseg=256, axis=-1)
    return frequencies, segment_power.mean(axis=0)


def main():
    eeg_segments = unit_power(np.load("data/EEG_all_epochs.npy").astype(np.float64))
    eog_segments = unit_power(np.load("data/EOG_all_epochs.npy").astype(np.float64))
    emg_segments = unit_power(np.load("data/EMG_all_epochs.npy").astype(np.float64))

    spectra = {
        "EEG": mean_power_spectrum(eeg_segments),
        "EOG": mean_power_spectrum(eog_segments),
        "EMG": mean_power_spectrum(emg_segments),
    }

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": SECONDARY_TEXT_COLOR})
    figure, spectrum_axis = plt.subplots(figsize=(4.6, 2.8))
    for source_name, (frequencies, power) in spectra.items():
        # skip the DC bin, which is near zero after the band-pass filters
        spectrum_axis.semilogy(frequencies[1:], power[1:], color=SOURCE_COLORS[source_name], linewidth=2)
        label_frequency = LABEL_FREQUENCIES_HZ[source_name]
        label_index = np.argmin(np.abs(frequencies - label_frequency))
        spectrum_axis.text(frequencies[label_index], power[label_index] * 3.0, source_name,
                           color=SOURCE_COLORS[source_name], fontsize=8, ha="left", va="bottom")
    spectrum_axis.axvline(80.0, color=SECONDARY_TEXT_COLOR, linestyle="--", linewidth=0.8)
    spectrum_axis.set_xlabel("Frequency (Hz)")
    spectrum_axis.set_ylabel("Power spectral density")
    spectrum_axis.set_xlim(0.0, 128.0)
    spectrum_axis.spines["top"].set_visible(False)
    spectrum_axis.spines["right"].set_visible(False)
    spectrum_axis.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    spectrum_axis.set_axisbelow(True)
    figure.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(FIGURE_PATH)), exist_ok=True)
    figure.savefig(FIGURE_PATH)
    print(f"Saved {FIGURE_PATH}")


if __name__ == "__main__":
    main()
