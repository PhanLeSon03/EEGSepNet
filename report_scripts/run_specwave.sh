#!/usr/bin/env bash
# Train every EEGSepNet run of the paper: full model = 5 U-Net levels (32, 48, 64, 96, 128 channels) with
# multi-level attention (MultiStageAttention in the code), lambda_a = 0.2, dynamic mixing. C-EOG-1, C-EMG-1 and
# C-MIXED-1 mix EEG and artifacts at SNRs of -7..2 dB (load_dataset.py); C-MIXED-1-O adds the recording artifacts of
# recording_artifacts.py.
#
# Three lanes in parallel:
#   lane 1: C-EOG-2 full model, without multi-level attention, and ablation (3 seeds each)
#   lane 2: C-EOG-2 depth study (3 seeds), then the C-EOG-1 ablation
#   lane 3: C-MIXED-1, C-EOG-1, C-EMG-1, C-MIXED-1-O, then with and without multi-level attention on the three
#           EEGDenoiseNet benchmarks (seeds 42, 43, 44)
# Finished runs (with test_metrics.json) are skipped.
# Usage (Git Bash): bash report_scripts/run_specwave.sh
set -u
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python}
mkdir -p runs/logs
DYNMIX="--dynamic-mix-prob 0.5 --dynamic-mix-snr-min -7 --dynamic-mix-snr-max 2"

# C-EOG-2: run name, seed, extra options
train_eog2() {
    local run_name=$1
    local seed=$2
    shift 2
    local save_name=$run_name
    if [ "$seed" != "42" ]; then
        save_name=${run_name}_seed${seed}
    fi
    local save_dir=runs/dynmix/specwave/${save_name}
    if [ -f "${save_dir}/test_metrics.json" ]; then
        echo "skip specwave ${save_name} (done)"
        return
    fi
    echo "start specwave ${save_name} $(date)"
    "$PYTHON" -u train_specwave_EOG2.py $DYNMIX \
        --seed "$seed" --save-dir "$save_dir" "$@" > "runs/logs/dynmix_specwave_${save_name}.log" 2>&1
    echo "done specwave ${save_name} $(date)"
}

# EEGDenoiseNet benchmarks: run name, noise type, extra options
train_eegdenoisenet() {
    local run_name=$1
    local noise_type=$2
    shift 2
    local save_dir=runs/dynmix/specwave/${run_name}
    if [ -f "${save_dir}/test_metrics.json" ]; then
        echo "skip specwave ${run_name} (done)"
        return
    fi
    echo "start specwave ${run_name} $(date)"
    "$PYTHON" -u train_specwave_EEGDenoiseNet.py --noise-type "$noise_type" $DYNMIX \
        --epochs 60 --save-dir "$save_dir" "$@" > "runs/logs/dynmix_specwave_${run_name}.log" 2>&1
    echo "done specwave ${run_name} $(date)"
}

lane_one() {
    for seed in 42 43 44; do
        train_eog2 EOG2 "$seed"
        train_eog2 EOG2_no_multistage_attention "$seed" --no-multistage-attention
    done
    for seed in 42 43 44; do
        train_eog2 EOG2_no_spectrum "$seed" --no-spectrum-branch
        train_eog2 EOG2_no_waveform "$seed" --no-waveform-branch
        train_eog2 EOG2_no_cross_attention "$seed" --no-cross-domain-attention
        train_eog2 EOG2_no_consistency "$seed" --no-mixture-consistency
    done
    echo "lane 1 finished $(date)"
}

lane_two() {
    for seed in 42 43 44; do
        train_eog2 EOG2_depth2 "$seed" --unet-channels 32,48
        train_eog2 EOG2_depth3 "$seed" --unet-channels 32,48,64
        train_eog2 EOG2_depth4 "$seed" --unet-channels 32,48,64,96
    done
    train_eegdenoisenet EOG_no_spectrum EOG --no-spectrum-branch
    train_eegdenoisenet EOG_no_waveform EOG --no-waveform-branch
    train_eegdenoisenet EOG_no_cross_attention EOG --no-cross-domain-attention
    train_eegdenoisenet EOG_no_consistency EOG --no-mixture-consistency
    echo "lane 2 finished $(date)"
}

lane_three() {
    train_eegdenoisenet MIXED MIXED
    train_eegdenoisenet EOG EOG
    train_eegdenoisenet EMG EMG
    train_eegdenoisenet MIXED_O MIXED --corruption-prob 0.5
    for noise_type in EOG EMG MIXED; do
        train_eegdenoisenet ${noise_type}_no_multistage_attention "$noise_type" --no-multistage-attention
        for seed in 43 44; do
            train_eegdenoisenet ${noise_type}_seed${seed} "$noise_type" --seed "$seed"
            train_eegdenoisenet ${noise_type}_no_multistage_attention_seed${seed} "$noise_type" \
                --no-multistage-attention --seed "$seed"
        done
    done
    echo "lane 3 finished $(date)"
}

echo "queue started $(date)"
lane_one &
lane_two &
lane_three &
wait
echo "queue finished $(date)"
