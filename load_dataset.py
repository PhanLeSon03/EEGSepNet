
import os
import numpy as np
import torch
from fractions import Fraction
from scipy.io import loadmat
from scipy.signal import resample_poly
from torch.utils.data import Dataset
from typing import List, Optional, Sequence


CROSS_EEG_DATA_FOLDER = "cross_data"
CROSS_EEG_SOURCE_FS = 200.0
CROSS_EEG_NUM_SUBJECTS = 54
CROSS_EEG_DATASET_CHANNELS = [
    "FP1", "FP2", "F3", "F4", "C3", "C4",
    "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4",
    "T5", "T6", "Fz", "Cz", "Pz",
]
CROSS_EEG_DEFAULT_CHANNELS = ["FP1", "FP2", "F3", "F4", "Fz", "F7", "F8", "T3", "T4"]


def _ensure_channels_first(data, n_channels=19):
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {data.shape}")
    if data.shape[0] == n_channels:
        return data
    if data.shape[1] == n_channels:
        return data.T
    raise ValueError(f"Cannot infer channel dimension from shape {data.shape}")


def _ensure_1d(data):
    data = np.asarray(data, dtype=np.float32).squeeze()
    if data.ndim != 1:
        raise ValueError(f"Expected 1D EOG signal after squeeze, got shape {data.shape}")
    return data


def _crop_to_same_length(*arrays):
    lengths = [array.shape[1] if array.ndim == 2 else array.shape[0] for array in arrays]
    minimum_length = min(lengths)
    return [
        array[:, :minimum_length] if array.ndim == 2 else array[:minimum_length]
        for array in arrays
    ]


def _resample_if_needed(data, source_fs, target_fs):
    if np.isclose(source_fs, target_fs):
        return data.astype(np.float32, copy=False)
    ratio = Fraction(float(target_fs) / float(source_fs)).limit_denominator(1000)
    axis = 1 if data.ndim == 2 else 0
    return resample_poly(
        data,
        ratio.numerator,
        ratio.denominator,
        axis=axis,
    ).astype(np.float32)


def _normalize_with_reference(data, reference, eps=1e-8):
    """Scale signals using the contaminated reference channel standard deviation."""
    std = reference.std(axis=1, keepdims=True)
    return data / (std + eps)


class CrossEEGDataset(Dataset):
    """Multi-channel windows from the paired CrossEEGDataset MATLAB files."""

    def __init__(
        self,
        data_folder=CROSS_EEG_DATA_FOLDER,
        subject_ids=None,
        channel_names=None,
        source_fs=CROSS_EEG_SOURCE_FS,
        target_fs=256.0,
        signal_length=512,
        stride=None,
        resample=False,
        normalize=True,
    ):
        super().__init__()
        self.data_folder = data_folder
        self.subject_ids = (
            list(subject_ids)
            if subject_ids is not None
            else list(range(1, CROSS_EEG_NUM_SUBJECTS + 1))
        )
        self.channel_names = (
            list(channel_names)
            if channel_names is not None
            else list(CROSS_EEG_DEFAULT_CHANNELS)
        )
        self.source_fs = float(source_fs)
        self.target_fs = float(target_fs)
        self.signal_length = int(signal_length)
        self.stride = int(stride) if stride is not None else self.signal_length
        self.resample = bool(resample)
        self.normalize = bool(normalize)
        self.samples = []

        if self.signal_length <= 0:
            raise ValueError("signal_length must be positive")
        if self.stride <= 0:
            raise ValueError("stride must be positive")
        unknown_channels = [
            channel
            for channel in self.channel_names
            if channel not in CROSS_EEG_DATASET_CHANNELS
        ]
        if unknown_channels:
            raise ValueError(f"Unknown channel names: {unknown_channels}")

        self._build_samples()

    def _build_samples(self):
        contaminated_data = loadmat(
            os.path.join(self.data_folder, "Contaminated_Data.mat")
        )
        pure_data = loadmat(os.path.join(self.data_folder, "Pure_Data.mat"))
        heog_data = loadmat(os.path.join(self.data_folder, "HEOG.mat"))
        veog_data = loadmat(os.path.join(self.data_folder, "VEOG.mat"))

        for subject_id in self.subject_ids:
            contaminated_key = f"sim{subject_id}_con"
            pure_key = f"sim{subject_id}_resampled"
            heog_key = f"heog_{subject_id}"
            veog_key = f"veog_{subject_id}"
            required = [
                (contaminated_key, contaminated_data),
                (pure_key, pure_data),
                (heog_key, heog_data),
                (veog_key, veog_data),
            ]
            missing = [key for key, source in required if key not in source]
            if missing:
                print(f"Subject {subject_id}: missing keys {missing}; skipping")
                continue

            contaminated = _ensure_channels_first(
                contaminated_data[contaminated_key],
                len(CROSS_EEG_DATASET_CHANNELS),
            )
            pure = _ensure_channels_first(
                pure_data[pure_key],
                len(CROSS_EEG_DATASET_CHANNELS),
            )
            heog = _ensure_1d(heog_data[heog_key])
            veog = _ensure_1d(veog_data[veog_key])
            contaminated, pure, _, _ = _crop_to_same_length(
                contaminated,
                pure,
                heog,
                veog,
            )

            if self.resample:
                contaminated = _resample_if_needed(
                    contaminated, self.source_fs, self.target_fs
                )
                pure = _resample_if_needed(pure, self.source_fs, self.target_fs)

            if self.normalize:
                pure = _normalize_with_reference(pure, contaminated)
                contaminated = _normalize_with_reference(contaminated, contaminated)

            num_samples = contaminated.shape[1]
            if num_samples < self.signal_length:
                print(
                    f"Subject {subject_id}: length {num_samples} < "
                    f"signal_length {self.signal_length}; skipping"
                )
                continue

            channel_indices = [
                CROSS_EEG_DATASET_CHANNELS.index(channel)
                for channel in self.channel_names
            ]
            for start in range(
                0,
                num_samples - self.signal_length + 1,
                self.stride,
            ):
                end = start + self.signal_length
                self.samples.append(
                    {
                        "x": contaminated[channel_indices, start:end].astype(np.float32),
                        "clean": pure[channel_indices, start:end].astype(np.float32),
                        "subject_id": subject_id,
                        "channel_indices": channel_indices,
                        "channel_index": (
                            channel_indices[0]
                            if len(channel_indices) == 1
                            else list(channel_indices)
                        ),
                        "channel_names": list(self.channel_names),
                        "start": start,
                    }
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        return {
            "x": torch.from_numpy(sample["x"]),
            "clean": torch.from_numpy(sample["clean"]),
            "subject_id": torch.tensor(sample["subject_id"], dtype=torch.long),
            "channel_index": torch.tensor(
                sample["channel_indices"],
                dtype=torch.long,
            ),
            "start": torch.tensor(sample["start"], dtype=torch.long),
        }


def create_cross_eeg_dataset(
    *,
    data_folder=CROSS_EEG_DATA_FOLDER,
    subject_ids=None,
    channel_names=None,
    source_fs=CROSS_EEG_SOURCE_FS,
    target_fs=256.0,
    signal_length=512,
    stride=None,
    resample=False,
    normalize=True,
):
    return CrossEEGDataset(
        data_folder=data_folder,
        subject_ids=subject_ids,
        channel_names=channel_names,
        source_fs=source_fs,
        target_fs=target_fs,
        signal_length=signal_length,
        stride=stride,
        resample=resample,
        normalize=normalize,
    )


# ============================================================
# EEGDenoiseNet benchmarks (C-EOG-1, C-EMG-1, C-MIXED-1)
# ============================================================
# Every SNR below is in power dB, 10*log10(P_signal / P_noise).
# A segment is   noisy = EEG + interference,
#   interference = EOG (C-EOG-1), EMG (C-EMG-1) or EOG + EMG of equal power (C-MIXED-1),
#   SNR          = 10*log10(P_EEG / P_interference), one of the levels -7, -6, ..., 2 dB.
# The EEG, EOG and EMG epochs are split 8:1:1 BEFORE pairing, so no epoch of the validation or test set occurs in
# training. Within a split, the larger artifact pool sets the number of pairs and the EEG (and EOG) epochs of that
# split are reused at random when there are fewer of them.

SNR_LEVELS_DB = [-7, -6, -5, -4, -3, -2, -1, 0, 1, 2]


def segment_rms(signal: torch.Tensor) -> torch.Tensor:
    """RMS over the last axis, [N, 1, T] -> [N, 1, 1]."""
    return torch.sqrt(signal.pow(2).mean(dim=-1, keepdim=True) + 1e-12)


def unit_rms(signal: torch.Tensor) -> torch.Tensor:
    return signal / segment_rms(signal)


def scale_to_snr_db(reference: torch.Tensor, component: torch.Tensor, snr_db: torch.Tensor) -> torch.Tensor:
    """Scale component so that 10*log10(P_reference / P_component) = snr_db. snr_db: [N, 1, 1]."""
    return component * segment_rms(reference) / (segment_rms(component) * torch.pow(10.0, snr_db / 20.0))


def make_snr_mixture(clean: torch.Tensor, eog: torch.Tensor, emg: torch.Tensor, snr_db: torch.Tensor) -> dict:
    """Mix clean EEG with EOG and/or EMG (all-zero rows are absent) at the given SNR.

    clean, eog, emg: [N, 1, T]; snr_db: [N, 1, 1]. Present artifacts get equal power, and their sum is scaled so that
    10*log10(P_clean / P(EOG + EMG)) = snr_db. Returns the unstandardized components: noisy, eog, emg ([N, 1, T]).
    """
    eog_present = (segment_rms(eog) > 1e-6).to(clean.dtype)
    emg_present = (segment_rms(emg) > 1e-6).to(clean.dtype)
    eog_unit = unit_rms(eog) * eog_present
    emg_unit = unit_rms(emg) * emg_present
    interference_unit = eog_unit + emg_unit
    gain = segment_rms(clean) / (segment_rms(interference_unit) * torch.pow(10.0, snr_db / 20.0))
    scaled_eog = eog_unit * gain
    scaled_emg = emg_unit * gain
    noisy = clean + scaled_eog + scaled_emg
    return {"noisy": noisy, "eog": scaled_eog, "emg": scaled_emg}


class EEGDenoiseNetDatasetBenchmark(Dataset):
    """One split of an EEGDenoiseNet benchmark (noise_type "EOG", "EMG" or "MIXED").

    Every pair of the split is mixed at all SNR levels; each segment is standardized by the std of its noisy
    signal. Attributes (torch tensors on the CPU):
        noisy [N, 1, T], clean [N, 1, T], eog [N, 1, T], emg [N, 1, T], snr_db [N]
    """

    def __init__(
        self,
        eeg_data,
        eog_data=None,
        emg_data=None,
        split: str = "train",
        noise_type: str = "EOG",
        snr_levels: Optional[Sequence[float]] = None,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        seed: int = 42,
    ):
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of {'train', 'val', 'test'}")
        noise_type = noise_type.upper()
        if noise_type not in {"EOG", "EMG", "MIXED"}:
            raise ValueError("noise_type must be one of {'EOG', 'EMG', 'MIXED'}")
        self.split = split
        self.noise_type = noise_type
        self.snr_levels = self._parse_snr_levels(snr_levels)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed

        rng = np.random.default_rng(seed)
        # every pool is permuted and split on its own (always in the same order, so all splits agree)
        eeg_split = self._split_pool(self._as_2d_array(eeg_data), rng)
        eog_split = None if eog_data is None else self._split_pool(self._as_2d_array(eog_data), rng)
        emg_split = None if emg_data is None else self._split_pool(self._as_2d_array(emg_data), rng)
        self._build(eeg_split, eog_split, emg_split, rng)

    @staticmethod
    def _parse_snr_levels(snr_levels) -> List[float]:
        if snr_levels is None:
            return [float(level) for level in SNR_LEVELS_DB]
        if isinstance(snr_levels, str):
            return [float(level.strip()) for level in snr_levels.split(",")]
        return [float(level) for level in snr_levels]

    @staticmethod
    def _as_2d_array(array) -> np.ndarray:
        array = np.asarray(array, dtype=np.float32)
        if array.ndim == 3 and array.shape[1] == 1:
            array = array[:, 0, :]
        if array.ndim != 2:
            raise ValueError(f"Expected [N, T] or [N, 1, T], got {array.shape}")
        return array

    def _split_pool(self, pool: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Permute the epochs of one pool and return the part of this split (8:1:1)."""
        permuted_pool = pool[rng.permutation(pool.shape[0]), :]
        num_epochs = permuted_pool.shape[0]
        num_train = int(round(num_epochs * self.train_ratio))
        num_val = int(round(num_epochs * self.val_ratio))
        if self.split == "train":
            return permuted_pool[:num_train, :]
        if self.split == "val":
            return permuted_pool[num_train:num_train + num_val, :]
        return permuted_pool[num_train + num_val:, :]

    @staticmethod
    def _match_count(pool: np.ndarray, target_count: int, rng: np.random.Generator) -> np.ndarray:
        """Shuffle a pool and truncate it, or reuse random epochs of the same pool, to target_count epochs."""
        shuffled_pool = pool[rng.permutation(pool.shape[0]), :]
        if shuffled_pool.shape[0] >= target_count:
            return shuffled_pool[:target_count, :]
        reuse_indices = rng.choice(shuffled_pool.shape[0], size=target_count - shuffled_pool.shape[0], replace=True)
        return np.concatenate([shuffled_pool, shuffled_pool[reuse_indices, :]], axis=0)

    def _build(self, eeg_split, eog_split, emg_split, rng: np.random.Generator):
        # number of pairs: the artifact pool of the benchmark (EMG for C-EMG-1 and C-MIXED-1)
        if self.noise_type == "EOG":
            num_pairs = eog_split.shape[0]
        else:
            num_pairs = emg_split.shape[0]
        clean = self._match_count(eeg_split, num_pairs, rng)
        signal_length = clean.shape[1]
        zeros = np.zeros_like(clean)
        eog = self._match_count(eog_split, num_pairs, rng) if self.noise_type in ("EOG", "MIXED") else zeros
        emg = self._match_count(emg_split, num_pairs, rng) if self.noise_type in ("EMG", "MIXED") else zeros

        # every pair at every SNR level
        num_levels = len(self.snr_levels)
        clean_all = torch.from_numpy(np.tile(clean, (num_levels, 1))).unsqueeze(1)
        eog_all = torch.from_numpy(np.tile(eog, (num_levels, 1))).unsqueeze(1)
        emg_all = torch.from_numpy(np.tile(emg, (num_levels, 1))).unsqueeze(1)
        snr_db = torch.tensor(np.repeat(self.snr_levels, num_pairs), dtype=torch.float32).view(-1, 1, 1)
        mixture = make_snr_mixture(clean_all, eog_all, emg_all, snr_db)

        noisy_std = mixture["noisy"].std(dim=-1, keepdim=True).clamp_min(1e-8)
        self.noisy = mixture["noisy"] / noisy_std
        self.clean = clean_all / noisy_std
        self.eog = mixture["eog"] / noisy_std
        self.emg = mixture["emg"] / noisy_std
        self.snr_db = snr_db.view(-1)
        self.signal_length = signal_length

    def __len__(self):
        return self.noisy.size(0)

    def __getitem__(self, index: int):
        return {
            "x": self.noisy[index],
            "clean": self.clean[index],
            "eog": self.eog[index],
            "emg": self.emg[index],
            "snr_db": self.snr_db[index],
        }


def create_benchmark_datasets(
    eeg_array,
    eog_array=None,
    emg_array=None,
    noise_type: str = "EOG",
    train_snr_levels=None,
    val_snr_levels=None,
    test_snr_levels=None,
    seed: int = 42,
):
    """Train, validation and test split of one EEGDenoiseNet benchmark (see EEGDenoiseNetDatasetBenchmark)."""
    split_datasets = []
    for split, snr_levels in [("train", train_snr_levels), ("val", val_snr_levels), ("test", test_snr_levels)]:
        split_datasets.append(
            EEGDenoiseNetDatasetBenchmark(
                eeg_data=eeg_array,
                eog_data=eog_array,
                emg_data=emg_array,
                split=split,
                noise_type=noise_type,
                snr_levels=snr_levels,
                seed=seed,
            )
        )
    return split_datasets[0], split_datasets[1], split_datasets[2]
