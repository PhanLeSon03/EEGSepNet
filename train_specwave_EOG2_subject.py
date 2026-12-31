"""Train EEGSepNet on C-EOG-2 with a subject-independent split.

Same as train_specwave_EOG2.py, but the training, validation and test recordings come from different subjects.
The 54 recordings come from 27 subjects, two per subject (recordings 2k-1 and 2k). The 27 subjects are split 8:1:1
(22 / 3 / 2 subjects), so no recording of a validation or test subject is used for training.

Example:
    python train_specwave_EOG2_subject.py
    python train_specwave_EOG2_subject.py --seed 43 --save-dir runs/subject_split/specwave_seed43/EOG2
"""

from train_specwave_EOG2 import build_argument_parser, main

if __name__ == "__main__":
    parser = build_argument_parser()
    parser.set_defaults(split_by_subject=True, save_dir="runs/subject_split/specwave/EOG2")
    main(parser.parse_args())
