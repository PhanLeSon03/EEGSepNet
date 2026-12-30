#!/usr/bin/env bash
# Train and test EEGSepNet and every baseline on the five benchmarks, one run after the other.
#   EOG2     C-EOG-2      (semi-simulated EEG/EOG, split by recording)
#   EOG      C-EOG-1      (EEGDenoiseNet)
#   EMG      C-EMG-1      (EEGDenoiseNet)
#   MIXED    C-MIXED-1    (EEGDenoiseNet)
#   MIXED_O  C-MIXED-1-O  (C-MIXED-1 plus recording artifacts)
# All runs use dynamic mixing (p = 0.5) and seed 42. Results: runs/dynmix/<method>/<benchmark>/test_metrics.json.
# Finished runs are skipped.
# Usage (Git Bash): bash run_all.sh            (set PYTHON to choose the interpreter)
set -u
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
mkdir -p runs/logs
DYNMIX="--dynamic-mix-prob 0.5 --dynamic-mix-snr-min -7 --dynamic-mix-snr-max 2"
BENCHMARKS="EOG2 EOG EMG MIXED MIXED_O"
BASELINES="eegifnet eegdfus band2cleanformer fcnn simplecnn complexcnn rnnlstm det deepseparator lrr_unet"

# EEGSepNet on one benchmark
train_eegsepnet() {
    local benchmark=$1
    local save_dir=runs/dynmix/specwave/${benchmark}
    local log_file=runs/logs/specwave_${benchmark}.log
    if [ -f "${save_dir}/test_metrics.json" ]; then
        echo "skip EEGSepNet ${benchmark} (done)"
        return
    fi
    echo "start EEGSepNet ${benchmark} $(date)"
    if [ "$benchmark" = "EOG2" ]; then
        "$PYTHON" -u train_specwave_EOG2.py $DYNMIX --save-dir "$save_dir" > "$log_file" 2>&1
    elif [ "$benchmark" = "MIXED_O" ]; then
        "$PYTHON" -u train_specwave_EEGDenoiseNet.py --noise-type MIXED --corruption-prob 0.5 $DYNMIX \
            --epochs 60 --save-dir "$save_dir" > "$log_file" 2>&1
    else
        "$PYTHON" -u train_specwave_EEGDenoiseNet.py --noise-type "$benchmark" $DYNMIX \
            --epochs 60 --save-dir "$save_dir" > "$log_file" 2>&1
    fi
}

# one baseline on one benchmark (each baseline keeps its own recipe, see train_sota_baselines.py)
train_baseline() {
    local model_name=$1
    local benchmark=$2
    local save_dir=runs/dynmix/${model_name}/${benchmark}
    local log_file=runs/logs/${model_name}_${benchmark}.log
    local dataset=$benchmark
    local extra_options=""
    if [ "$benchmark" = "MIXED_O" ]; then
        dataset=MIXED
        extra_options="--corruption-prob 0.5"
    fi
    if [ "$model_name" = "eegdfus" ]; then
        # 200 epochs instead of the official 4000, as in the paper
        extra_options="$extra_options --epochs 200"
    fi
    if [ -f "${save_dir}/test_metrics.json" ]; then
        echo "skip ${model_name} ${benchmark} (done)"
        return
    fi
    echo "start ${model_name} ${benchmark} $(date)"
    "$PYTHON" -u train_sota_baselines.py --model "$model_name" --dataset "$dataset" $DYNMIX $extra_options \
        --save-dir "$save_dir" --resume > "$log_file" 2>&1
}

for benchmark in $BENCHMARKS; do
    train_eegsepnet "$benchmark"
done
for model_name in $BASELINES; do
    for benchmark in $BENCHMARKS; do
        train_baseline "$model_name" "$benchmark"
    done
done
echo "all runs finished $(date)"
