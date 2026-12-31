"""Retrain the comparison methods under the protocol of EEGSepNet.

Every method sees the same training, validation and test segments as EEGSepNet and is scored
with the same evaluation code (evaluate() of train_specwave_EEGDenoiseNet.py). Each method keeps
its own training recipe:

    eegifnet  EEGIFNet (Cui et al., IEEE TIM 2024), official recipe: RMSprop (lr 5e-5, alpha 0.9),
              batch 256, 80 epochs, loss MSE(EEG branch) + MSE(artifact branch) + MSE(fused EEG),
              checkpoint with the lowest validation MSE of the fused EEG. The ocular variant is used
              for EOG artifacts and the muscle variant for EMG and mixed artifacts.
    eegdfus   EEGDfus (Huang et al., IEEE JBHI 2025), official recipe: Adam (lr 1e-3, step decay x0.1
              after 3/8 of the epochs), batch 512, gradient clipping 1.0, 500 diffusion steps, linear
              beta schedule, checkpoint with the lowest validation diffusion loss (checked every
              10 epochs). Inference runs all 500 reverse steps.
    band2cleanformer
              Band2CleanFormer (Ulziisaikhan et al., BSPC 2026), re-implemented
              (benchmark_models/band2cleanformer.py), recipe of the paper: Adam (lr 1e-3), batch 128,
              MSE loss, 200 epochs for ocular (EOG, EOG2) and 100 for muscle and mixed artifacts,
              checkpoint with the lowest validation MSE.
    fcnn, simplecnn, complexcnn, rnnlstm, det, lrr_unet, deepseparator
              classic baselines (benchmark_models/classic_baselines.py), trained with the common recipe
              of this benchmark: AdamW (lr 1e-3, weight decay 1e-4, cosine decay), MSE loss, 60 epochs
              (100 on C-EOG-2), checkpoint with the lowest validation Rt + Rs - CC.

Datasets: EOG, EMG, MIXED (EEGDenoiseNet, SNR -7..2 dB, 8:1:1) and EOG2 (semi-simulated EEG/EOG,
subject-wise split, natural SNR, plus a controlled-SNR test set).

Example:
    python train_sota_baselines.py --model eegifnet --dataset EOG --save-dir runs/sota/eegifnet/EOG
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from benchmark_models.band2cleanformer import Band2CleanFormer
from benchmark_models.classic_baselines import CLASSIC_MODEL_BUILDERS
from benchmark_models.sota.eegdfus import EEGDfus
from benchmark_models.sota.eegifnet import EEGIFNet
from recording_artifacts import CONDITION_NAMES, corrupt_batch, make_corrupted_set
from eeg_denoise.eog2_data import make_dataset
from eeg_denoise.training import model_selection_score, select_device, set_seed
from load_dataset import CROSS_EEG_NUM_SUBJECTS, create_benchmark_datasets
from train_specwave_EOG2 import evaluate_all, make_recording_split, stack_eog2_dataset
from train_specwave_EEGDenoiseNet import dynamic_remix, evaluate, is_eegdenoisenet_benchmark, stack_dataset

CLASSIC_MODELS = ["fcnn", "simplecnn", "complexcnn", "rnnlstm", "det", "lrr_unet", "deepseparator"]


class SourceDictWrapper(torch.nn.Module):
    """Gives an EEG-only denoiser the output dict that evaluate() expects (artifact sources are zero)."""

    def __init__(self, denoiser: torch.nn.Module):
        super().__init__()
        self.denoiser = denoiser

    def forward(self, noisy_waveform: torch.Tensor) -> dict:
        denoiser_output = self.denoiser(noisy_waveform)
        predicted_eeg = denoiser_output["y_hat"].reshape(noisy_waveform.shape)
        empty_sources = torch.zeros_like(predicted_eeg).repeat(1, 3, 1)
        sources = torch.cat([predicted_eeg, empty_sources], dim=1)
        result = dict(denoiser_output)
        result.update({
            "y_hat": predicted_eeg,
            "sources": sources,
            "spectral_sources": sources,
            "source_masks": None,
        })
        return result


# ============================================================
# Data
# ============================================================

def load_splits(args, device):
    if args.dataset == "EOG2":
        # split by recording (paper), or by subject with --split-by-subject (same split as train_specwave_EOG2.py)
        train_ids, val_ids, test_ids = make_recording_split(args)
        print(f"C-EOG-2 split by {'subject' if args.split_by_subject else 'recording'}; test recordings: {test_ids}")
        splits = [stack_eog2_dataset(make_dataset(args, subject_ids)) for subject_ids in [train_ids, val_ids, test_ids]]
    else:
        datasets = create_benchmark_datasets(
            eeg_array=np.load(args.eeg_npy),
            eog_array=np.load(args.eog_npy),
            emg_array=np.load(args.emg_npy),
            noise_type=args.dataset,
            train_snr_levels=args.snr_levels,
            val_snr_levels=args.snr_levels,
            test_snr_levels=args.snr_levels,
            seed=args.seed,
        )
        splits = [stack_dataset(dataset, args.dataset) for dataset in datasets]
    train_data, val_data, test_data = [
        {name: tensor.to(device) for name, tensor in split.items()} for split in splits
    ]
    return train_data, val_data, test_data


# ============================================================
# Models
# ============================================================

def eegdfus_settings(dataset: str) -> dict:
    """Network size of the official configurations: EEGDenoiseNet EOG, SSED, and the larger EMG setting."""
    if dataset == "EOG":
        return {"feats": 64, "key_dim": 64, "num_heads": 1, "feedforward_dim": 512}
    if dataset == "EOG2":
        return {"feats": 64, "key_dim": 32, "num_heads": 1, "feedforward_dim": 512}
    return {"feats": 128, "key_dim": 64, "num_heads": 2, "feedforward_dim": 2048}


def build_model(args):
    if args.model == "eegifnet":
        variant = "ocular" if args.dataset in ("EOG", "EOG2") else "muscle"
        return SourceDictWrapper(EEGIFNet(variant=variant, signal_length=args.signal_length)), {"variant": variant}
    if args.model == "eegdfus":
        settings = eegdfus_settings(args.dataset)
        network = EEGDfus(signal_length=args.signal_length, num_steps=args.diffusion_steps, **settings)
        return SourceDictWrapper(network), settings
    if args.model == "band2cleanformer":
        return SourceDictWrapper(Band2CleanFormer(signal_length=args.signal_length, fs=args.fs)), {}
    return SourceDictWrapper(CLASSIC_MODEL_BUILDERS[args.model](args.signal_length)), {}


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def count_used_parameters(model: torch.nn.Module, example_input: torch.Tensor) -> int:
    """Parameters of the leaf modules that run in a forward pass (the official EEGIFNet code keeps unused layers)."""
    used_modules = []
    hooks = []
    for module in model.modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(lambda module, inputs, output: used_modules.append(module)))
    model.eval()
    with torch.no_grad():
        if isinstance(model.denoiser, EEGDfus):
            model.denoiser.model(example_input, example_input, torch.ones(example_input.size(0), 1, device=example_input.device))
        else:
            model(example_input)
    for hook in hooks:
        hook.remove()
    unique_modules = {id(module): module for module in used_modules}
    return sum(parameter.numel() for module in unique_modules.values() for parameter in module.parameters(recurse=False))


# ============================================================
# Training recipes
# ============================================================

def iterate_batches(num_samples, batch_size, generator, device, drop_last=False):
    permutation = torch.randperm(num_samples, generator=generator, device=device)
    for start in range(0, num_samples, batch_size):
        batch_indices = permutation[start:start + batch_size]
        if drop_last and batch_indices.numel() < batch_size:
            break
        yield batch_indices


def augment_with_recording_artifacts(noisy, sources, args, generator):
    """C-MIXED-1-O training augmentation (unchanged batch when --corruption-prob is 0)."""
    return corrupt_batch(noisy, sources, args.corruption_prob, args, generator)


def augment_with_dynamic_mixing(noisy, sources, data, args, generator):
    """Dynamic mixing as for EEGSepNet (unchanged batch when --dynamic-mix-prob is 0).

    EEGDenoiseNet benchmarks: SNR uniform in the training range. C-EOG-2: SNR drawn from the SNRs of the training segments.
    """
    return dynamic_remix(
        noisy,
        sources,
        data["sources"],
        args.dynamic_mix_prob,
        args.dynamic_mix_snr_min,
        args.dynamic_mix_snr_max,
        generator,
        data["snr_db"] if args.dataset == "EOG2" else None,
        is_eegdenoisenet_benchmark(args),
    )


def eegifnet_epoch(model, data, optimizer, args, generator):
    model.train()
    loss_sum = 0.0
    num_seen = 0
    for batch_indices in iterate_batches(data["noisy"].size(0), args.batch_size, generator, data["noisy"].device):
        noisy = data["noisy"][batch_indices, :, :]
        sources = data["sources"][batch_indices, :, :]
        noisy, sources = augment_with_dynamic_mixing(noisy, sources, data, args, generator)
        noisy, sources = augment_with_recording_artifacts(noisy, sources, args, generator)
        clean = sources[:, 0:1, :]
        artifact = noisy - clean
        optimizer.zero_grad(set_to_none=True)
        output = model(noisy)
        loss = (
            F.mse_loss(output["branch_eeg"], clean)
            + F.mse_loss(output["branch_artifact"], artifact)
            + F.mse_loss(output["y_hat"], clean)
        )
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * noisy.size(0)
        num_seen += noisy.size(0)
    return {"loss": loss_sum / num_seen}


@torch.no_grad()
def fused_mse(model, data, args):
    model.eval()
    squared_error_sum = 0.0
    num_values = 0
    for start in range(0, data["noisy"].size(0), args.eval_batch_size):
        noisy = data["noisy"][start:start + args.eval_batch_size, :, :]
        clean = data["sources"][start:start + args.eval_batch_size, 0:1, :]
        squared_error_sum += (model(noisy)["y_hat"] - clean).pow(2).sum().item()
        num_values += clean.numel()
    return squared_error_sum / num_values


def eegdfus_epoch(model, data, optimizer, args, generator):
    model.train()
    loss_sum = 0.0
    num_batches = 0
    for batch_indices in iterate_batches(data["noisy"].size(0), args.batch_size, generator, data["noisy"].device, drop_last=True):
        noisy = data["noisy"][batch_indices, :, :]
        sources = data["sources"][batch_indices, :, :]
        noisy, sources = augment_with_dynamic_mixing(noisy, sources, data, args, generator)
        noisy, sources = augment_with_recording_artifacts(noisy, sources, args, generator)
        clean = sources[:, 0:1, :]
        optimizer.zero_grad(set_to_none=True)
        loss = model.denoiser.diffusion_loss(clean, noisy)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.denoiser.model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item()
        num_batches += 1
    return {"loss": loss_sum / max(num_batches, 1)}


@torch.no_grad()
def eegdfus_validation_loss(model, data, args):
    """Mean diffusion loss per batch of args.batch_size, as the official code (full batches only)."""
    model.eval()
    loss_sum = 0.0
    num_batches = 0
    for start in range(0, data["noisy"].size(0), args.batch_size):
        noisy = data["noisy"][start:start + args.batch_size, :, :]
        clean = data["sources"][start:start + args.batch_size, 0:1, :]
        if noisy.size(0) < args.batch_size and num_batches > 0:
            break
        loss_sum += model.denoiser.diffusion_loss(clean, noisy).item()
        num_batches += 1
    return loss_sum / max(num_batches, 1)


def classic_epoch(model, data, optimizer, args, generator):
    model.train()
    loss_sum = 0.0
    num_seen = 0
    for batch_indices in iterate_batches(data["noisy"].size(0), args.batch_size, generator, data["noisy"].device):
        noisy = data["noisy"][batch_indices, :, :]
        sources = data["sources"][batch_indices, :, :]
        noisy, sources = augment_with_dynamic_mixing(noisy, sources, data, args, generator)
        noisy, sources = augment_with_recording_artifacts(noisy, sources, args, generator)
        clean = sources[:, 0:1, :]
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(noisy)["y_hat"], clean)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        loss_sum += loss.item() * noisy.size(0)
        num_seen += noisy.size(0)
    return {"loss": loss_sum / num_seen}


def apply_recipe_defaults(args):
    """Fill the recipe of each method unless given on the command line."""
    if args.model == "eegifnet":
        defaults = {"epochs": 80, "batch_size": 256, "lr": 5e-5}
    elif args.model == "eegdfus":
        defaults = {"epochs": 4000, "batch_size": 512, "lr": 1e-3}
    elif args.model == "band2cleanformer":
        defaults = {"epochs": 200 if args.dataset in ("EOG", "EOG2") else 100, "batch_size": 128, "lr": 1e-3}
    else:
        defaults = {"epochs": 100 if args.dataset == "EOG2" else 60, "batch_size": 288 if args.dataset == "EOG2" else 32, "lr": 1e-3}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)


# ============================================================
# Main
# ============================================================

def main(args):
    apply_recipe_defaults(args)
    set_seed(args.seed)
    device = select_device(args.cpu)
    os.makedirs(args.save_dir, exist_ok=True)
    # evaluate() computes a separation loss; only the EEG term is meaningful for these models
    args.lambda_eeg = 1.0
    args.lambda_artifact = 0.0
    args.lambda_stage1 = 0.0

    train_data, val_data, test_data = load_splits(args, device)
    if args.corruption_prob > 0:
        # validation: half of the samples with recording artifacts, as for EEGSepNet
        val_data = make_corrupted_set(val_data, "mixed", args)
    print(f"Train/val/test segments: {train_data['noisy'].size(0)} / {val_data['noisy'].size(0)} / {test_data['noisy'].size(0)}")

    model, model_settings = build_model(args)
    model = model.to(device)
    example_input = test_data["noisy"][0:4, :, :]
    num_parameters = count_parameters(model)
    num_used_parameters = count_used_parameters(model, example_input)
    print(f"Model {args.model} {model_settings}: {num_parameters} parameters ({num_used_parameters} used in the forward pass)")

    if args.model == "eegifnet":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr, alpha=0.9)
        scheduler = None
    elif args.model == "eegdfus":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        step_size = max(1, round(args.epochs * 1500 / 4000))
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    elif args.model == "band2cleanformer":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = None
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    best_path = os.path.join(args.save_dir, "best.pt")
    last_path = os.path.join(args.save_dir, "last.pt")
    history = []
    best_score = float("inf")
    best_epoch = 0
    start_epoch = 1

    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        best_score = state["best_score"]
        best_epoch = state["best_epoch"]
        history = state["history"]
        start_epoch = state["epoch"] + 1
        print(f"Resumed from epoch {state['epoch']}")

    for epoch in range(start_epoch, args.epochs + 1):
        start_time = time.time()
        if args.model == "eegifnet":
            train_metrics = eegifnet_epoch(model, train_data, optimizer, args, generator)
            score = fused_mse(model, val_data, args)
        elif args.model == "eegdfus":
            train_metrics = eegdfus_epoch(model, train_data, optimizer, args, generator)
            if epoch % 10 != 0:
                score = None
            else:
                score = eegdfus_validation_loss(model, val_data, args)
        elif args.model == "band2cleanformer":
            train_metrics = classic_epoch(model, train_data, optimizer, args, generator)
            score = fused_mse(model, val_data, args)
        else:
            train_metrics = classic_epoch(model, train_data, optimizer, args, generator)
            score = model_selection_score(evaluate(model, val_data, device, args, by_snr=False, include_frequency=False))
        if scheduler is not None:
            scheduler.step()

        is_best = score is not None and score < best_score
        if is_best:
            best_score = score
            best_epoch = epoch
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "settings": model_settings}, best_path)
        history.append({"epoch": epoch, "train_loss": train_metrics["loss"], "val_score": score})

        if epoch % args.log_every == 0 or is_best or epoch == args.epochs:
            score_text = "-" if score is None else f"{score:.5f}"
            print(
                f"[Epoch {epoch:04d}/{args.epochs:04d}] time={time.time() - start_time:.1f}s | "
                f"train_loss={train_metrics['loss']:.5f} | val_score={score_text} {'BEST' if is_best else ''}",
                flush=True,
            )
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "history": history,
                    "epoch": epoch,
                },
                last_path,
            )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    # fixed seed so the stochastic sampling of EEGDfus is reproducible
    torch.manual_seed(args.seed)
    results = {
        "model": args.model,
        "dataset": args.dataset,
        "settings": model_settings,
        "num_parameters": num_parameters,
        "num_used_parameters": num_used_parameters,
        "best_epoch": checkpoint["epoch"],
        "epochs": args.epochs,
    }
    if args.dataset == "EOG2":
        results.update(evaluate_all(model, test_data, device, args))
    else:
        results["test"] = evaluate(model, test_data, device, args, by_snr=True, include_frequency=True)
    if args.corruption_prob > 0:
        results["test_corrupted"] = {}
        for condition_name in CONDITION_NAMES:
            corrupted_test_data = make_corrupted_set(test_data, condition_name, args)
            torch.manual_seed(args.seed)
            condition_metrics = evaluate(model, corrupted_test_data, device, args, by_snr=False, include_frequency=True)
            results["test_corrupted"][condition_name] = condition_metrics
            print(f"TEST {condition_name}: Rt={condition_metrics['rrmse_temporal']:.4f} CC={condition_metrics['cc']:.4f}")

    test_metrics = results["test"]
    print(
        f"TEST {args.model} {args.dataset}: Rt={test_metrics['rrmse_temporal']:.4f} Rs={test_metrics['rrmse_spectral']:.4f} "
        f"CC={test_metrics['cc']:.4f} dSNR={test_metrics['snr_improvement_db']:.3f}"
    )
    with open(os.path.join(args.save_dir, "test_metrics.json"), "w") as file:
        json.dump(results, file, indent=2)
    with open(os.path.join(args.save_dir, "history.json"), "w") as file:
        json.dump(history, file, indent=2)
    with open(os.path.join(args.save_dir, "config.json"), "w") as file:
        json.dump(vars(args), file, indent=2)
    print(f"Saved to: {args.save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Retrain comparison methods under the EEGSepNet protocol")
    parser.add_argument("--model", type=str, required=True, choices=["eegifnet", "eegdfus", "band2cleanformer"] + CLASSIC_MODELS)
    parser.add_argument("--dataset", type=str, required=True, choices=["EOG", "EMG", "MIXED", "EOG2"])
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--resume", action="store_true", default=False)

    # EEGDenoiseNet data
    parser.add_argument("--eeg-npy", type=str, default="data/EEG_all_epochs.npy")
    parser.add_argument("--eog-npy", type=str, default="data/EOG_all_epochs.npy")
    parser.add_argument("--emg-npy", type=str, default="data/EMG_all_epochs.npy")
    parser.add_argument("--snr-levels", type=str, default="-7,-6,-5,-4,-3,-2,-1,0,1,2")

    # C-EOG-2 data (same defaults as train_specwave_EOG2.py)
    parser.add_argument("--data-folder", type=str, default="cross_data")
    parser.add_argument("--source-fs", type=float, default=200.0)
    parser.add_argument("--target-fs", type=float, default=256.0)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--no-resample", action="store_true")
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--num-subjects", type=int, default=CROSS_EEG_NUM_SUBJECTS)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--split-by-subject", action="store_true", default=False,
                        help="C-EOG-2 only: train, val and test recordings come from different subjects "
                             "(the ratios then apply to the 27 subjects)")
    parser.add_argument("--controlled-snr-levels", type=float, nargs="+", default=[-7, -6, -5, -4, -3, -2, -1, 0, 1, 2])

    # training (None = the method's own recipe)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-min", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--diffusion-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42, help="seed of the C-EOG-2 subject split")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--fs", type=float, default=256.0)
    parser.add_argument("--signal-length", type=int, default=512)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=50)

    # dynamic mixing is always used (paper protocol): p = 0.5, SNR uniform in [-7, 2] dB (C-EOG-2: training SNRs)
    parser.add_argument("--dynamic-mix-prob", type=float, default=0.5)
    parser.add_argument("--dynamic-mix-snr-min", type=float, default=-7.0)
    parser.add_argument("--dynamic-mix-snr-max", type=float, default=2.0)

    # recording-artifact augmentation (C-MIXED-1-O), as in train_specwave_EEGDenoiseNet.py
    parser.add_argument("--corruption-prob", type=float, default=0.0)
    parser.add_argument("--other-snr-min", type=float, default=-5.0)
    parser.add_argument("--other-snr-max", type=float, default=5.0)
    parser.add_argument("--movement-snr-min", type=float, default=-5.0)
    parser.add_argument("--movement-snr-max", type=float, default=5.0)

    main(parser.parse_args())
