"""Cross-benchmark test: models trained on C-EOG-1 are tested on C-EOG-2 and the other way round.

No retraining: every model is loaded from its best checkpoint in runs/dynmix/<method>/<training dataset>.
Test sets:
    C-EOG-1                the EEGDenoiseNet EOG test set (segments standardized by their own noisy std)
    C-EOG-2                the C-EOG-2 test subjects as in the paper (recordings normalized per channel)

The method "noisy_input" scores the unprocessed input (the same for both training datasets).

Example:
    python report_scripts/eval_cross_benchmark.py --methods specwave eegifnet --save-dir runs/cross_benchmark
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import os
import types

import torch

from eeg_denoise.training import select_device
from model_specwave_unet import build_specwave_model
from train_sota_baselines import build_model, load_splits
from train_specwave_EEGDenoiseNet import evaluate

TRAINING_DATASETS = ["EOG", "EOG2"]
SUMMARY_KEYS = ["rrmse_temporal", "rrmse_spectral", "cc", "snr_improvement_db"]


def load_data_args(config_path: str, dataset: str, eval_batch_size: int) -> types.SimpleNamespace:
    """Data and evaluation settings of a baseline run (they hold both the EEGDenoiseNet and the C-EOG-2 options)."""
    with open(config_path) as file:
        settings = json.load(file)
    # older configs do not store the C-EOG-2 split seed; 42 is the default of the trainers
    settings.setdefault("split_seed", 42)
    data_args = types.SimpleNamespace(**settings)
    data_args.dataset = dataset
    data_args.eval_batch_size = eval_batch_size
    # evaluate() also computes a loss; only the EEG term is used for this comparison
    data_args.loss = "mae"
    data_args.lambda_eeg = 1.0
    data_args.lambda_artifact = 0.0
    data_args.lambda_spec = 0.0
    data_args.lambda_stage1 = 0.0
    data_args.lambda_independence = 0.0
    return data_args


def load_test_sets(args, device) -> dict:
    eog1_args = load_data_args(args.data_config, "EOG", args.eval_batch_size)
    eog2_args = load_data_args(args.data_config, "EOG2", args.eval_batch_size)
    _, _, eog1_test_data = load_splits(eog1_args, device)
    _, _, eog2_test_data = load_splits(eog2_args, device)
    print(f"Test segments: C-EOG-1 {eog1_test_data['noisy'].size(0)}, C-EOG-2 {eog2_test_data['noisy'].size(0)}")
    return {"EOG": eog1_test_data, "EOG2": eog2_test_data}, eog1_args


class NoisyInputModel(torch.nn.Module):
    """Returns the noisy input as the EEG estimate: the reference without any processing."""

    def forward(self, noisy_waveform: torch.Tensor) -> dict:
        empty_sources = torch.zeros_like(noisy_waveform).repeat(1, 3, 1)
        sources = torch.cat([noisy_waveform, empty_sources], dim=1)
        return {"y_hat": noisy_waveform, "sources": sources, "spectral_sources": sources, "source_masks": None}


def load_trained_model(method: str, training_dataset: str, run_root: str, data_args, device) -> torch.nn.Module:
    if method == "noisy_input":
        return NoisyInputModel()
    checkpoint_path = os.path.join(run_root, method, training_dataset, "best.pt")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if method == "specwave":
        model = build_specwave_model(checkpoint["config"])
    else:
        with open(os.path.join(run_root, method, training_dataset, "config.json")) as file:
            run_settings = json.load(file)
        model_args = types.SimpleNamespace(**run_settings)
        model, _ = build_model(model_args)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"Loaded {checkpoint_path} (epoch {checkpoint['epoch']})")
    return model


def summarize(metrics: dict) -> dict:
    return {key: metrics[key] for key in SUMMARY_KEYS}


def evaluate_on_test_set(model, test_name: str, test_sets: dict, data_args, device) -> dict:
    results = {}
    torch.manual_seed(42)
    with torch.no_grad():
        results["native"] = evaluate(model, test_sets[test_name], device, data_args, by_snr=False, include_frequency=True)
    return results


def main(args):
    device = select_device(False)
    os.makedirs(args.save_dir, exist_ok=True)
    test_sets, data_args = load_test_sets(args, device)

    for method in args.methods:
        for training_dataset in TRAINING_DATASETS:
            result_path = os.path.join(args.save_dir, f"{method}_{training_dataset}.json")
            if os.path.exists(result_path):
                print(f"skip {result_path} (done)")
                continue
            checkpoint_path = os.path.join(args.run_root, method, training_dataset, "best.pt")
            if method != "noisy_input" and not os.path.exists(checkpoint_path):
                print(f"skip {method} trained on {training_dataset}: {checkpoint_path} not found (not trained yet)")
                continue
            model = load_trained_model(method, training_dataset, args.run_root, data_args, device)
            method_results = {"method": method, "training_dataset": training_dataset, "test": {}}
            for test_name in TRAINING_DATASETS:
                if test_name == training_dataset and method == "eegdfus":
                    # in-domain results of EEGDfus are already in its test_metrics.json (sampling is slow)
                    continue
                test_results = evaluate_on_test_set(model, test_name, test_sets, data_args, device)
                method_results["test"][test_name] = test_results
                native_summary = summarize(test_results["native"])
                print(f"{method} trained on {training_dataset}, tested on {test_name}: {native_summary}")
            with open(result_path, "w") as file:
                json.dump(method_results, file, indent=2)
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Cross-benchmark test between C-EOG-1 and C-EOG-2")
    parser.add_argument("--methods", nargs="+", default=["noisy_input", "specwave", "eegifnet", "band2cleanformer", "eegdfus"])
    parser.add_argument("--run-root", type=str, default="runs/dynmix")
    parser.add_argument("--data-config", type=str, default="runs/dynmix/eegifnet/EOG2/config.json",
                        help="config.json of a baseline run, used for the data settings of both test sets")
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--save-dir", type=str, default="runs/cross_benchmark")
    main(parser.parse_args())
