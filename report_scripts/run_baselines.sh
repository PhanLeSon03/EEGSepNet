#!/usr/bin/env bash
# Train every comparison method of the paper with dynamic mixing (p = 0.5; SNR uniform in [-7, 2] dB on the
# EEGDenoiseNet benchmarks; on C-EOG-2 the SNR is drawn from the SNRs of the training segments).
# Results in runs/dynmix/<model>/<benchmark>, benchmarks EOG, EMG, MIXED (C-*-1), MIXED_O (C-MIXED-1-O) and EOG2.
# Finished runs are skipped; unfinished runs resume from last.pt. A finished run without test_metrics.json is only
# evaluated again (used for the C-EOG-2 runs, whose data did not change).
#
# Two lanes in parallel:
#   lane 1: EEGDfus (200 epochs; the official recipe uses 4000), then EEGDfus on C-EMG-1 with the checkpoint chosen
#           by the RRMSE_t of sampled validation outputs (runs/dynmix/eegdfus_valrrmse)
#   lane 2: EEGIFNet, Band2CleanFormer, then the seven re-implemented classic baselines
# Usage (Git Bash): bash report_scripts/run_baselines.sh
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
mkdir -p runs/logs
DYNMIX="--dynamic-mix-prob 0.5 --dynamic-mix-snr-min -7 --dynamic-mix-snr-max 2"
BENCHMARKS="EOG2 EOG EMG MIXED MIXED_O"

# model name, run name (benchmark), extra options; RUN_GROUP changes the run folder
train_baseline() {
    local model_name=$1
    local run_name=$2
    shift 2
    local dataset=$run_name
    local corruption_options=""
    if [ "$run_name" = "MIXED_O" ]; then
        dataset=MIXED
        corruption_options="--corruption-prob 0.5"
    fi
    local run_group=${RUN_GROUP:-$model_name}
    local save_dir=runs/dynmix/${run_group}/${run_name}
    if [ -f "${save_dir}/test_metrics.json" ]; then
        echo "skip ${run_group} ${run_name} (done)"
        return
    fi
    echo "start ${run_group} ${run_name} $(date)"
    "$PYTHON" -u train_sota_baselines.py --model "$model_name" --dataset "$dataset" $DYNMIX $corruption_options \
        --save-dir "$save_dir" --resume "$@" >> "runs/logs/dynmix_${run_group}_${run_name}.log" 2>&1
    echo "done ${run_group} ${run_name} $(date)"
}

lane_one() {
    for run_name in $BENCHMARKS; do
        train_baseline eegdfus "$run_name" --epochs 200
    done
    RUN_GROUP=eegdfus_valrrmse train_baseline eegdfus EMG --epochs 200 --eegdfus-selection rrmse --num-selection-segments 1000
    echo "lane 1 finished $(date)"
}

lane_two() {
    for run_name in $BENCHMARKS; do
        train_baseline eegifnet "$run_name"
    done
    for run_name in $BENCHMARKS; do
        train_baseline band2cleanformer "$run_name"
    done
    for model_name in complexcnn det deepseparator lrr_unet simplecnn rnnlstm fcnn; do
        for run_name in $BENCHMARKS; do
            train_baseline "$model_name" "$run_name"
        done
    done
    echo "lane 2 finished $(date)"
}

echo "queue started $(date)"
lane_one &
lane_two &
wait
echo "queue finished $(date)"
