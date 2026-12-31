"""C-EOG-2 data (semi-simulated EEG/EOG of Klados and Bamidis): recording split and dataset construction."""

from __future__ import annotations

from typing import Any

import numpy as np

from load_dataset import (
    CROSS_EEG_NUM_SUBJECTS as NO_IDS,
    CrossEEGDataset,
    create_cross_eeg_dataset,
)


def split_subjects(
    num_subjects: int = NO_IDS,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Create deterministic, disjoint subject-level train/val/test splits."""
    if train_ratio < 0 or val_ratio < 0 or train_ratio + val_ratio > 1:
        raise ValueError("train_ratio and val_ratio must be non-negative and sum to <= 1")

    subjects = np.arange(1, num_subjects + 1)
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    num_train = int(round(num_subjects * train_ratio))
    num_val = int(round(num_subjects * val_ratio))
    return (
        subjects[:num_train].astype(int).tolist(),
        subjects[num_train:num_train + num_val].astype(int).tolist(),
        subjects[num_train + num_val:].astype(int).tolist(),
    )


def split_recordings_by_subject(
    num_subjects: int = NO_IDS // 2,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[int], list[int], list[int]]:
    """Subject-independent split: train, validation and test recordings come from different subjects.

    The 54 recordings come from 27 subjects, two per subject: subject k owns recordings 2k-1 and 2k
    (checked on the data: for 38 of the 54 recordings, the clean EEG with the most similar spectrum is its partner).
    The subjects are shuffled and split, then each subject is replaced by its two recordings.
    """
    if train_ratio < 0 or val_ratio < 0 or train_ratio + val_ratio > 1:
        raise ValueError("train_ratio and val_ratio must be non-negative and sum to <= 1")

    subject_ids = np.arange(1, num_subjects + 1)
    rng = np.random.default_rng(seed)
    rng.shuffle(subject_ids)
    num_train_subjects = int(round(num_subjects * train_ratio))
    num_val_subjects = int(round(num_subjects * val_ratio))
    train_subjects = subject_ids[:num_train_subjects]
    val_subjects = subject_ids[num_train_subjects:num_train_subjects + num_val_subjects]
    test_subjects = subject_ids[num_train_subjects + num_val_subjects:]

    def recordings_of(subjects: np.ndarray) -> list[int]:
        recording_ids = []
        for subject_id in subjects:
            recording_ids.append(int(2 * subject_id - 1))
            recording_ids.append(int(2 * subject_id))
        return recording_ids

    return recordings_of(train_subjects), recordings_of(val_subjects), recordings_of(test_subjects)


def make_dataset(args: Any, subject_ids: list[int]) -> CrossEEGDataset:
    """Build a CrossEEGDataset from the common training CLI arguments."""
    stride = args.stride if args.stride is not None else args.signal_length
    return create_cross_eeg_dataset(
        data_folder=args.data_folder,
        subject_ids=subject_ids,
        source_fs=args.source_fs,
        target_fs=args.target_fs,
        signal_length=args.signal_length,
        stride=stride,
        resample=not args.no_resample,
        normalize=not args.no_normalize,
    )


