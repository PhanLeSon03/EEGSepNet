"""Near-duplicate check between the test and training segments of the EEGDenoiseNet pools (seed 42 split).

The split repeats load_dataset.EEGDenoiseNetBenchmark._split_pool: the EEG pool is permuted first and the EOG pool
second with numpy default_rng(42), so the EEG split is the same for C-EOG-1, C-EMG-1 and C-MIXED-1.

For every test segment, the highest Pearson correlation with any training segment is computed over all shifts that
leave at least MIN_OVERLAP samples of overlap (correlation over the overlapping part only). The same is done against
phase-randomized copies of the training segments (same power spectrum, no shared waveform) as a null reference.
For the matches above 0.9 at zero shift, the script reports how far apart the two segments are in the released file
and their amplitude ratio. A boundary-continuity test checks whether consecutive rows continue each other in time.

Usage (CPU only, about 3 minutes):  python report_scripts/check_eegdenoisenet_near_duplicates.py data
The numbers in Section "Datasets" of paper_specwave/main.tex come from this script.
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys

import numpy as np

SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
MIN_OVERLAP = 128
FFT_LENGTH = 1024


def split_pool(pool, rng):
    """Same permutation and 8:1:1 split as load_dataset.EEGDenoiseNetBenchmark._split_pool."""
    permutation = rng.permutation(pool.shape[0])
    num_epochs = pool.shape[0]
    num_train = int(round(num_epochs * TRAIN_RATIO))
    num_val = int(round(num_epochs * VAL_RATIO))
    train_indices = permutation[:num_train]
    test_indices = permutation[num_train + num_val:]
    return train_indices, test_indices


def phase_randomized(pool, rng):
    """Copies of the segments with the same amplitude spectrum and random phases."""
    spectrum = np.fft.rfft(pool, axis=1)
    random_phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=spectrum.shape))
    random_phase[:, 0] = 1.0
    random_phase[:, -1] = 1.0
    return np.fft.irfft(spectrum * random_phase, n=pool.shape[1], axis=1)


def overlap_sums(segments, lags):
    """Sum and sum of squares over the overlapping part, for the first segment (a) and the second (b), per lag.

    For lag k >= 0 the overlap is a[k:T] with b[0:T-k]; for k < 0 it is a[0:T+k] with b[-k:T].
    """
    signal_length = segments.shape[1]
    zero_column = np.zeros((segments.shape[0], 1))
    prefix_sum = np.concatenate([zero_column, np.cumsum(segments, axis=1)], axis=1)
    prefix_square = np.concatenate([zero_column, np.cumsum(segments ** 2, axis=1)], axis=1)
    as_first_sum = np.empty((segments.shape[0], lags.size))
    as_first_square = np.empty((segments.shape[0], lags.size))
    as_second_sum = np.empty((segments.shape[0], lags.size))
    as_second_square = np.empty((segments.shape[0], lags.size))
    for lag_index, lag in enumerate(lags):
        if lag >= 0:
            first_start, first_end = lag, signal_length
            second_start, second_end = 0, signal_length - lag
        else:
            first_start, first_end = 0, signal_length + lag
            second_start, second_end = -lag, signal_length
        as_first_sum[:, lag_index] = prefix_sum[:, first_end] - prefix_sum[:, first_start]
        as_first_square[:, lag_index] = prefix_square[:, first_end] - prefix_square[:, first_start]
        as_second_sum[:, lag_index] = prefix_sum[:, second_end] - prefix_sum[:, second_start]
        as_second_square[:, lag_index] = prefix_square[:, second_end] - prefix_square[:, second_start]
    return as_first_sum, as_first_square, as_second_sum, as_second_square


def best_shifted_correlation(test_pool, train_pool):
    """Per test segment: highest overlap correlation with any training segment, its lag and the training row."""
    signal_length = test_pool.shape[1]
    max_lag = signal_length - MIN_OVERLAP
    lags = np.arange(-max_lag, max_lag + 1)
    overlap_length = (signal_length - np.abs(lags)).astype(np.float64)
    test_first_sum, test_first_square, _, _ = overlap_sums(test_pool, lags)
    _, _, train_second_sum, train_second_square = overlap_sums(train_pool, lags)
    train_spectrum_conjugate = np.conj(np.fft.rfft(train_pool, n=FFT_LENGTH, axis=1))
    lag_positions = lags % FFT_LENGTH

    best_correlation = np.empty(test_pool.shape[0])
    best_lag = np.empty(test_pool.shape[0], dtype=int)
    best_train_row = np.empty(test_pool.shape[0], dtype=int)
    best_zero_lag_correlation = np.empty(test_pool.shape[0])
    for test_row in range(test_pool.shape[0]):
        test_spectrum = np.fft.rfft(test_pool[test_row, :], n=FFT_LENGTH)
        circular_cross = np.fft.irfft(test_spectrum[np.newaxis, :] * train_spectrum_conjugate, n=FFT_LENGTH, axis=1)
        cross_sum = circular_cross[:, lag_positions]
        test_sum = test_first_sum[test_row, :][np.newaxis, :]
        test_square = test_first_square[test_row, :][np.newaxis, :]
        covariance = cross_sum - test_sum * train_second_sum / overlap_length[np.newaxis, :]
        test_variance = test_square - test_sum ** 2 / overlap_length[np.newaxis, :]
        train_variance = train_second_square - train_second_sum ** 2 / overlap_length[np.newaxis, :]
        correlation = covariance / np.sqrt(np.maximum(test_variance * train_variance, 1e-12))
        flat_index = np.argmax(correlation)
        train_row, lag_index = np.unravel_index(flat_index, correlation.shape)
        best_correlation[test_row] = correlation[train_row, lag_index]
        best_lag[test_row] = lags[lag_index]
        best_train_row[test_row] = train_row
        best_zero_lag_correlation[test_row] = np.max(correlation[:, max_lag])
    return best_correlation, best_lag, best_train_row, best_zero_lag_correlation


def boundary_jump_ratio(pool, first_indices, second_indices):
    """Median |extrapolated next sample - actual first sample| of the following segment, over the sample-step RMS."""
    last_sample = pool[first_indices, -1]
    last_step = pool[first_indices, -1] - pool[first_indices, -2]
    predicted_next = last_sample + last_step
    actual_next = pool[second_indices, 0]
    step_rms = np.sqrt(np.mean(np.diff(pool[first_indices, :], axis=1) ** 2, axis=1))
    return np.median(np.abs(predicted_next - actual_next) / step_rms)


def describe_zero_lag_matches(pool, train_indices, test_indices):
    """File-row distance and amplitude ratio of each test segment's best zero-shift training match above 0.9."""
    centered = pool - pool.mean(axis=1, keepdims=True)
    normalized = centered / np.linalg.norm(centered, axis=1, keepdims=True)
    correlation = normalized[test_indices, :] @ normalized[train_indices, :].T
    best_column = np.argmax(correlation, axis=1)
    best_correlation = correlation[np.arange(test_indices.size), best_column]
    is_strong_match = best_correlation > 0.9
    matched_train_indices = train_indices[best_column[is_strong_match]]
    matched_test_indices = test_indices[is_strong_match]
    row_distance = np.abs(matched_train_indices - matched_test_indices)
    amplitude_ratio = pool[matched_test_indices, :].std(axis=1) / pool[matched_train_indices, :].std(axis=1)
    print(f"  zero-shift matches > 0.9: {is_strong_match.sum()} of {test_indices.size}")
    print(f"    file-row distance: median {np.median(row_distance):.0f}, share <= 3 rows: {100.0 * np.mean(row_distance <= 3):.1f}%")
    print(f"    amplitude ratio (test / train std): median {np.median(amplitude_ratio):.2f}, "
          f"p10 {np.percentile(amplitude_ratio, 10):.2f}, p90 {np.percentile(amplitude_ratio, 90):.2f}")
    neighbour_correlation = np.sum(normalized[:-1, :] * normalized[1:, :], axis=1)
    print(f"  correlation of file neighbours (row i, i+1): median {np.median(neighbour_correlation):.3f}, "
          f"share > 0.9: {100.0 * np.mean(neighbour_correlation > 0.9):.1f}%")


def describe(name, values):
    thresholds = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    shares = "  ".join(f">{threshold}: {100.0 * np.mean(values > threshold):5.1f}%" for threshold in thresholds)
    print(f"  {name:38s} median {np.median(values):.3f}  p95 {np.percentile(values, 95):.3f}  max {values.max():.3f}  | {shares}")


def main(data_directory):
    eeg_pool = np.load(f"{data_directory}/EEG_all_epochs.npy")
    eog_pool = np.load(f"{data_directory}/EOG_all_epochs.npy")
    split_rng = np.random.default_rng(SEED)
    eeg_train_indices, eeg_test_indices = split_pool(eeg_pool, split_rng)
    eog_train_indices, eog_test_indices = split_pool(eog_pool, split_rng)
    surrogate_rng = np.random.default_rng(0)

    for pool_name, pool, train_indices, test_indices in [
        ("EEG", eeg_pool, eeg_train_indices, eeg_test_indices),
        ("EOG", eog_pool, eog_train_indices, eog_test_indices),
    ]:
        train_pool = pool[train_indices, :]
        test_pool = pool[test_indices, :]
        print(f"\n=== {pool_name}: {train_pool.shape[0]} training, {test_pool.shape[0]} test segments")
        correlation, lag, train_row, zero_lag_correlation = best_shifted_correlation(test_pool, train_pool)
        surrogate_correlation, _, _, surrogate_zero_lag = best_shifted_correlation(test_pool, phase_randomized(train_pool, surrogate_rng))
        print("  best correlation with any training segment (per test segment):")
        describe("same time (no shift)", zero_lag_correlation)
        describe("null: phase-randomized train, no shift", surrogate_zero_lag)
        describe(f"any shift, overlap >= {MIN_OVERLAP} samples", correlation)
        describe("null: phase-randomized train, any shift", surrogate_correlation)
        strong_matches = correlation > 0.9
        if np.any(strong_matches):
            print(f"  lags of matches > 0.9: {np.unique(lag[strong_matches], return_counts=True)}")
        order = np.argsort(-correlation)
        print("  top 5 (test index, train index, correlation, lag):")
        for test_row in order[:5]:
            print(f"    {test_indices[test_row]:5d}  {train_indices[train_row[test_row]]:5d}  {correlation[test_row]:.4f}  {lag[test_row]:4d}")

        describe_zero_lag_matches(pool, train_indices, test_indices)

        consecutive_first = np.arange(pool.shape[0] - 1)
        consecutive_second = consecutive_first + 1
        random_second = np.random.default_rng(1).permutation(pool.shape[0])[: pool.shape[0] - 1]
        print(f"  boundary jump / step RMS, file order:   {boundary_jump_ratio(pool, consecutive_first, consecutive_second):.2f}")
        print(f"  boundary jump / step RMS, random pairs: {boundary_jump_ratio(pool, consecutive_first, random_second):.2f}")
        in_train = np.zeros(pool.shape[0], dtype=bool)
        in_train[train_indices] = True
        test_with_train_neighbour = np.mean([
            (index > 0 and in_train[index - 1]) or (index < pool.shape[0] - 1 and in_train[index + 1])
            for index in test_indices
        ])
        print(f"  test segments with a file neighbour in training: {100.0 * test_with_train_neighbour:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1])
