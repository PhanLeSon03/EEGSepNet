"""Build the LaTeX tables and figures for paper_specwave/ from the saved results.

Inputs (every method trained with dynamic mixing: report_scripts/run_specwave.sh, report_scripts/run_baselines.sh):
    runs/dynmix/specwave/{EOG,EMG,MIXED,MIXED_O,EOG2}/   EEGSepNet (U-Net version)
    runs/dynmix/specwave/EOG_<variant>/                  EEGSepNet ablations on C-EOG-1
    runs/dynmix/specwave/MIXED_examples.npz              example decompositions (make_specwave_examples.py)
    runs/dynmix/<method run group>/<dataset>/            retrained comparison methods (train_sota_baselines.py);
                                                         MIXED_O is C-MIXED-1-O
Outputs:
    paper_specwave/tables/*.tex
    paper_specwave/figures/*.pdf

Methods whose runs have not finished are shown as "--" in the tables and left out of the figures.
"""

import os
import sys

# run from the project root (python report_scripts/<script>.py): import the project modules from there
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch


PAPER_DIR = "paper_specwave"
TABLE_DIR = os.path.join(PAPER_DIR, "tables")
FIGURE_DIR = os.path.join(PAPER_DIR, "figures")
DYNMIX_DIR = os.path.join("runs", "dynmix")
OURS_DIR = os.path.join(DYNMIX_DIR, "specwave")
# run folder of each comparison method in DYNMIX_DIR when it differs from the method key
# (e.g. "eegdfus_valrrmse" for EEGDfus selected by validation RRMSE once all its runs are done)
RUN_GROUPS = {"eegdfus": "eegdfus"}
# (method key, dataset) -> run folder, for single datasets that use another run group than RUN_GROUPS
# EEGDfus on C-EMG-1: checkpoint chosen by the validation R_t of sampled outputs instead of the diffusion loss
RUN_GROUP_OVERRIDES = {("eegdfus", "EMG"): "eegdfus_valrrmse"}
# methods whose used-parameter count is too low: the forward hooks miss the weights that torch's
# MultiheadAttention holds itself (in_proj) and the layers its fast path skips, but all parameters are used
METHODS_WITH_ALL_PARAMETERS_USED = {"band2cleanformer"}
# U-Net depth ablation on C-EOG-2 and C-EOG-1: (depth, run-name suffix, channels per level); depth 5 is the full model
DEPTH_VARIANTS = [
    (2, "_depth2", "32, 48"),
    (3, "_depth3", "32, 48, 64"),
    (4, "_depth4", "32, 48, 64, 96"),
    (5, "", "32, 48, 64, 96, 128"),
]
# extra training seeds of EEGSepNet on C-EOG-2 (run_specwave.sh); seed 42 is the plain run
EXTRA_SEEDS = [43, 44]
DATASETS = ["EOG", "EMG", "MIXED"]
ALL_DATASETS = ["EOG", "EOG2", "EMG", "MIXED"]
DATASET_LABELS = {"EOG": "C-EOG-1", "EOG2": "C-EOG-2", "EMG": "C-EMG-1", "MIXED": "C-MIXED-1", "MIXED_O": "C-MIXED-1-O"}
# column order of the tables that cover every benchmark: the two realistic benchmarks first, then the controlled ones
TABLE_DATASET_ORDER = ["EOG2", "MIXED_O", "EOG", "EMG", "MIXED"]
METRIC_KEYS = ["rrmse_temporal", "rrmse_spectral", "cc", "snr_improvement_db"]
LOWER_IS_BETTER = {"rrmse_temporal": True, "rrmse_spectral": True, "cc": False, "snr_improvement_db": False}
BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]

# retrained comparison methods: (run key, table label, bibtex key)
BASELINES = [
    ("fcnn", "FCNN", "zhang2021eegdenoisenet"),
    ("simplecnn", "Simple-CNN", "zhang2021eegdenoisenet"),
    ("complexcnn", "1D-ResCNN", "sun2020rescnn"),
    ("rnnlstm", "RNN-LSTM", "zhang2021eegdenoisenet"),
    ("det", "EEGDNet", "pu2022eegdnet"),
    ("deepseparator", "DeepSeparator", "yu2022deepseparator"),
    ("lrr_unet", "LRR-UNet", "yue2025lrrunet"),
    ("eegifnet", "EEGIFNet", "cui2024eegifnet"),
    ("eegdfus", "EEGDfus", "huang2025eegdfus"),
    ("band2cleanformer", "Band2CleanFormer", "ulziisaikhan2026band2cleanformer"),
]
OURS_NAME = "SpecWave"
OURS_LABEL = r"\textbf{EEGSepNet (Ours)}"
# methods drawn in the figures: (key, label, color, marker, line style)
FIGURE_METHODS = [
    ("eegifnet", "EEGIFNet", "#7f7f7f", "s", "--"),
    ("eegdfus", "EEGDfus", "#e6862a", "D", "-."),
    ("band2cleanformer", "Band2CleanFormer", "#2e9e4f", "^", ":"),
    (OURS_NAME, "EEGSepNet (ours)", "#1f5fbf", "o", "-"),
]


def load_json(path):
    with open(path, "r") as file:
        return json.load(file)


def load_if_exists(path):
    if os.path.exists(path):
        return load_json(path)
    return None


def format_number(value, digits=4):
    return f"{value:.{digits}f}"


def rank_marks(values, lower_is_better):
    """'best', 'second' or '' for each value; None values are not ranked."""
    present_indices = [i for i, value in enumerate(values) if value is not None]
    order = sorted(present_indices, key=lambda i: values[i], reverse=not lower_is_better)
    marks = ["" for _ in values]
    if len(order) > 0:
        marks[order[0]] = "best"
    if len(order) > 1:
        marks[order[1]] = "second"
    return marks


def decorate(text, mark):
    if mark == "best":
        return r"\textbf{" + text + "}"
    if mark == "second":
        return r"\underline{" + text + "}"
    return text


def metric_tuple(metrics):
    return tuple(metrics[key] for key in METRIC_KEYS)


def macro_band_power_error(metrics):
    errors = [metrics[f"band_power_absolute_error_{band}"] for band in BAND_NAMES]
    return float(np.mean(errors))


def format_millions(num_parameters):
    millions = num_parameters / 1e6
    if millions >= 10:
        return f"{millions:.1f}"
    return f"{millions:.2f}"


# ============================================================
# Loading
# ============================================================

def use_all_artifacts_test(run):
    """C-MIXED-1-O run: its 'test' becomes the test copy with all four recording-artifact groups."""
    run["test_without_recording_artifacts"] = run["test"]
    run["test"] = run["test_corrupted"]["all"]
    return run


def load_all_results():
    """results[dataset][method] = run dict with 'test' (and 'num_parameters', optionally 'test_other').

    results["MIXED_O"] holds the runs retrained on C-MIXED-1-O, with 'test' = the test copy with all four
    recording-artifact groups.
    """
    loaded_datasets = ALL_DATASETS + ["MIXED_O"]
    results = {dataset: {} for dataset in loaded_datasets}
    for dataset in loaded_datasets:
        ours = load_if_exists(os.path.join(OURS_DIR, dataset, "test_metrics.json"))
        if ours is not None:
            if dataset == "MIXED_O":
                ours = use_all_artifacts_test(ours)
            results[dataset][OURS_NAME] = ours

    for dataset in loaded_datasets:
        for method_key, _, _ in BASELINES:
            run_group = RUN_GROUPS.get(method_key, method_key)
            run_group = RUN_GROUP_OVERRIDES.get((method_key, dataset), run_group)
            run = load_if_exists(os.path.join(DYNMIX_DIR, run_group, dataset, "test_metrics.json"))
            if run is not None:
                # report the parameters that are actually used in the forward pass
                if method_key not in METHODS_WITH_ALL_PARAMETERS_USED:
                    run["num_parameters"] = run.get("num_used_parameters", run["num_parameters"])
                if dataset == "MIXED_O":
                    run = use_all_artifacts_test(run)
                results[dataset][method_key] = run
    return results


# ============================================================
# Tables
# ============================================================

def write_comparison_table(path, results, datasets, caption, label, wide=True, digits=4, font_size=r"\small", column_separation="3pt", snr_digits=None):
    """One row per method, four metrics per dataset; missing runs are shown as '--'."""
    rows = []
    for method_key, method_label, citation in BASELINES:
        rows.append((method_label + r"~\cite{" + citation + "}", method_key))
    rows.append((r"\midrule " + OURS_LABEL, OURS_NAME))

    def values_of(method_key, dataset):
        run = results[dataset].get(method_key)
        if run is None:
            return [None, None, None, None]
        return list(metric_tuple(run["test"]))

    marks = {}
    for dataset in datasets:
        for metric_index, metric_key in enumerate(METRIC_KEYS):
            column = [values_of(method_key, dataset)[metric_index] for _, method_key in rows]
            marks[(dataset, metric_index)] = rank_marks(column, LOWER_IS_BETTER[metric_key])

    environment = "table*" if wide else "table"
    column_spec = "l c " + " ".join(["cccc" for _ in datasets])
    lines = [r"\begin{" + environment + "}[t]", r"\centering", font_size, r"\setlength{\tabcolsep}{" + column_separation + "}"]
    lines.append(r"\begin{tabular}{" + column_spec + "}")
    lines.append(r"\toprule")
    header = r"\multirow{2}{*}{Method} & \multirow{2}{*}{Params (M)}"
    for dataset in datasets:
        header += r" & \multicolumn{4}{c}{" + DATASET_LABELS[dataset] + "}"
    lines.append(header + r" \\")
    rule_parts = []
    for i in range(len(datasets)):
        first_column = 3 + 4 * i
        rule_parts.append(r"\cmidrule(lr){" + f"{first_column}-{first_column + 3}" + "}")
    lines.append(" ".join(rule_parts))
    sub_header = " & "
    for _ in datasets:
        sub_header += r" & $R_t\downarrow$ & $R_s\downarrow$ & CC$\uparrow$ & $\Delta$SNR$\uparrow$"
    lines.append(sub_header + r" \\")
    lines.append(r"\midrule")

    for row_index, (row_label, method_key) in enumerate(rows):
        if row_label.startswith(r"\midrule"):
            lines.append(r"\midrule")
            row_label = row_label[len(r"\midrule "):]
        parameter_texts = []
        for dataset in datasets:
            run = results[dataset].get(method_key)
            if run is not None:
                parameter_texts.append(format_millions(run["num_parameters"]))
        unique_parameter_texts = list(dict.fromkeys(parameter_texts))
        params_text = "/".join(unique_parameter_texts) if unique_parameter_texts else "--"
        cells = [row_label, params_text]
        for dataset in datasets:
            values = values_of(method_key, dataset)
            for metric_index in range(4):
                if values[metric_index] is None:
                    cells.append("--")
                else:
                    metric_digits = digits
                    if metric_index == 3 and snr_digits is not None:
                        metric_digits = snr_digits
                    text = format_number(values[metric_index], metric_digits)
                    cells.append(decorate(text, marks[(dataset, metric_index)][row_index]))
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{" + caption + "}")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\end{" + environment + "}")
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


def write_separation_table(path, results):
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}"]
    lines.append(r"\begin{tabular}{l l c c c}")
    lines.append(r"\toprule")
    lines.append(r"Test set & Source & CC$\uparrow$ & $R_t\downarrow$ & Leak.$\downarrow$ \\")
    lines.append(r"\midrule")
    case_metrics = []
    for dataset in TABLE_DATASET_ORDER:
        if OURS_NAME in results[dataset]:
            case_metrics.append((DATASET_LABELS[dataset], results[dataset][OURS_NAME]["test"]))
    for label, metrics in case_metrics:
        first_row = True
        for source_name, source_label in [("eog", "EOG"), ("emg", "EMG"), ("other", "Other")]:
            source_cc = metrics[f"{source_name}_cc"]
            source_rrmse = metrics[f"{source_name}_rrmse_temporal"]
            leakage = metrics[f"{source_name}_leakage_when_absent"]
            if source_cc is None and leakage is None:
                continue
            cc_text = "--" if source_cc is None else format_number(source_cc, 4)
            rrmse_text = "--" if source_rrmse is None else format_number(source_rrmse, 4)
            leakage_text = "--" if leakage is None else f"{leakage:.1e}"
            row_label = label if first_row else ""
            lines.append(f"{row_label} & {source_label} & {cc_text} & {rrmse_text} & {leakage_text}" + r" \\")
            first_row = False
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Artifact-source estimates of EEGSepNet. CC and $R_t$ are computed on samples where the "
        r"source is present; Leak. is the energy of the estimate, relative to the input energy, on samples where "
        r"the source is absent (ideal value 0). The C-MIXED-1-O row uses the model retrained on C-MIXED-1-O, tested with all four artifact groups.}"
    )
    lines.append(r"\label{tab:separation}")
    lines.append(r"\end{table}")
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


def write_ablation_table(path, results):
    """Ablation on C-EOG-2 (main), C-EOG-1 and C-MIXED-1; variants not run or not finished are shown as '--'."""
    variants = [
        ("full", "Full model"),
        ("no_spectrum", "w/o spectral U-Net"),
        ("no_waveform", "w/o waveform U-Net"),
        ("no_cross_attention", "w/o cross-domain attn."),
        ("no_multistage_attention", "w/o multi-stage attn."),
        ("no_consistency", "w/o mixture consistency"),
        ("eeg_only", "w/o artifact supervision"),
    ]
    # (dataset, label, metric columns): metric columns are (key, label, lower_is_better)
    dataset_columns = [
        ("EOG2", "C-EOG-2", [("rrmse_temporal", r"$R_t\downarrow$", True), ("cc", r"CC$\uparrow$", False), ("eog_cc", r"EOG CC$\uparrow$", False)]),
        ("EOG", "C-EOG-1", [("rrmse_temporal", r"$R_t\downarrow$", True), ("cc", r"CC$\uparrow$", False), ("eog_cc", r"EOG CC$\uparrow$", False)]),
        ("MIXED", "C-MIXED-1", [("rrmse_temporal", r"$R_t\downarrow$", True), ("cc", r"CC$\uparrow$", False)]),
    ]

    def variant_runs(dataset, variant):
        """Seed-42 run and, if present, the runs with more training seeds (<name>_seed<seed>)."""
        run_name = dataset if variant == "full" else f"{dataset}_{variant}"
        seed_runs = []
        for suffix in [""] + [f"_seed{seed}" for seed in EXTRA_SEEDS]:
            run = load_if_exists(os.path.join(OURS_DIR, run_name + suffix, "test_metrics.json"))
            if run is not None:
                seed_runs.append(run)
        test_subject_lists = [run["splits"]["test_subjects"] for run in seed_runs if "splits" in run]
        if any(subjects != test_subject_lists[0] for subjects in test_subject_lists):
            raise ValueError(f"{run_name}: the seeds were tested on different subjects")
        return seed_runs

    def metric_values(seed_runs, metric_key):
        return [run["test"][metric_key] for run in seed_runs if run["test"].get(metric_key) is not None]

    def metric_mean(seed_runs, metric_key):
        values = metric_values(seed_runs, metric_key)
        if len(values) == 0:
            return None
        return float(np.mean(values))

    runs = {}
    for dataset, _, _ in dataset_columns:
        for variant, _ in variants:
            runs[(dataset, variant)] = variant_runs(dataset, variant)

    marks = {}
    for dataset, _, metric_columns in dataset_columns:
        for metric_key, _, lower_is_better in metric_columns:
            column = [metric_mean(runs[(dataset, variant)], metric_key) for variant, _ in variants]
            marks[(dataset, metric_key)] = rank_marks(column, lower_is_better)

    num_metric_columns = sum(len(metric_columns) for _, _, metric_columns in dataset_columns)
    column_spec = "l c " + " ".join("c" * len(metric_columns) for _, _, metric_columns in dataset_columns)
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}"]
    lines.append(r"\begin{tabular}{" + column_spec + "}")
    lines.append(r"\toprule")
    header = r"\multirow{2}{*}{Variant} & \multirow{2}{*}{Params (M)}"
    rule_parts = []
    first_column = 3
    for _, dataset_label, metric_columns in dataset_columns:
        header += r" & \multicolumn{" + str(len(metric_columns)) + "}{c}{" + dataset_label + "}"
        last_column = first_column + len(metric_columns) - 1
        rule_parts.append(r"\cmidrule(lr){" + f"{first_column}-{last_column}" + "}")
        first_column = last_column + 1
    lines.append(header + r" \\")
    lines.append(" ".join(rule_parts))
    sub_header = " & "
    for _, _, metric_columns in dataset_columns:
        for _, metric_label, _ in metric_columns:
            sub_header += " & " + metric_label
    lines.append(sub_header + r" \\")
    lines.append(r"\midrule")
    for row_index, (variant, variant_label) in enumerate(variants):
        num_parameters = None
        for dataset, _, _ in dataset_columns:
            seed_runs = runs[(dataset, variant)]
            if len(seed_runs) > 0 and num_parameters is None:
                num_parameters = seed_runs[0]["num_parameters"]
        cells = [variant_label, "--" if num_parameters is None else f"{num_parameters / 1e6:.2f}"]
        for dataset, _, metric_columns in dataset_columns:
            for metric_key, _, _ in metric_columns:
                values = metric_values(runs[(dataset, variant)], metric_key)
                if len(values) == 0:
                    cells.append("--")
                    continue
                cell_text = format_number(float(np.mean(values)), 3)
                cell_text = decorate(cell_text, marks[(dataset, metric_key)][row_index])
                if len(values) > 1:
                    cell_text += r"{\scriptsize$\pm$" + format_number(float(np.std(values)), 3) + "}"
                cells.append(cell_text)
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Ablation study of EEGSepNet on C-EOG-2 and on C-EOG-1 and C-MIXED-1. "
        r"Every variant is retrained with the same protocol; on C-MIXED-1 only the spectral U-Net and the cross-domain "
        r"attention are ablated. EOG CC is the correlation of the EOG output with the true EOG. C-EOG-2 entries are "
        r"the mean $\pm$ standard deviation over three training seeds (same split). Best and "
        r"second-best results are in bold and underlined.}"
    )
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\end{table*}")
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


def write_depth_table(path):
    """U-Net depth ablation: C-EOG-2 over three seeds (mean +- std) and C-EOG-1 (seed 42); missing runs are '--'."""
    dataset_columns = [("EOG2", "C-EOG-2"), ("EOG", "C-EOG-1")]
    metric_columns = [
        ("rrmse_temporal", r"$R_t\downarrow$", True),
        ("cc", r"CC$\uparrow$", False),
        ("eog_cc", r"EOG CC$\uparrow$", False),
    ]

    def depth_runs(dataset, run_suffix):
        """Seed-42 run and the runs with more training seeds (<name>_seed<seed>) that exist."""
        seed_runs = []
        for seed_suffix in [""] + [f"_seed{seed}" for seed in EXTRA_SEEDS]:
            run = load_if_exists(os.path.join(OURS_DIR, dataset + run_suffix + seed_suffix, "test_metrics.json"))
            if run is not None:
                seed_runs.append(run)
        test_subject_lists = [run["splits"]["test_subjects"] for run in seed_runs if "splits" in run]
        if any(subjects != test_subject_lists[0] for subjects in test_subject_lists):
            raise ValueError(f"{dataset}{run_suffix}: the seeds were tested on different subjects")
        return seed_runs

    def metric_values(seed_runs, metric_key):
        return [run["test"][metric_key] for run in seed_runs if run["test"].get(metric_key) is not None]

    runs = {}
    for dataset, _ in dataset_columns:
        for depth, run_suffix, _ in DEPTH_VARIANTS:
            runs[(dataset, depth)] = depth_runs(dataset, run_suffix)
    # show a dataset only when every depth has finished on it
    complete_dataset_columns = []
    for dataset, dataset_label in dataset_columns:
        if all(len(runs[(dataset, depth)]) > 0 for depth, _, _ in DEPTH_VARIANTS):
            complete_dataset_columns.append((dataset, dataset_label))
    dataset_columns = complete_dataset_columns

    marks = {}
    for dataset, _ in dataset_columns:
        for metric_key, _, lower_is_better in metric_columns:
            column = []
            for depth, _, _ in DEPTH_VARIANTS:
                values = metric_values(runs[(dataset, depth)], metric_key)
                column.append(float(np.mean(values)) if len(values) > 0 else None)
            marks[(dataset, metric_key)] = rank_marks(column, lower_is_better)

    column_spec = "c l c " + " ".join(["ccc"] * len(dataset_columns))
    lines = [r"\begin{table*}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}"]
    lines.append(r"\begin{tabular}{" + column_spec + "}")
    lines.append(r"\toprule")
    header = r"\multirow{2}{*}{Levels} & \multirow{2}{*}{Channels} & \multirow{2}{*}{Params (M)}"
    rule_parts = []
    for dataset_index, (_, dataset_label) in enumerate(dataset_columns):
        header += r" & \multicolumn{3}{c}{" + dataset_label + "}"
        first_column = 4 + 3 * dataset_index
        rule_parts.append(r"\cmidrule(lr){" + f"{first_column}-{first_column + 2}" + "}")
    lines.append(header + r" \\")
    lines.append(" ".join(rule_parts))
    sub_header = " & & "
    for _ in dataset_columns:
        for _, metric_label, _ in metric_columns:
            sub_header += " & " + metric_label
    lines.append(sub_header + r" \\")
    lines.append(r"\midrule")
    for row_index, (depth, _, channels_text) in enumerate(DEPTH_VARIANTS):
        num_parameters = None
        for dataset, _ in dataset_columns:
            if len(runs[(dataset, depth)]) > 0 and num_parameters is None:
                num_parameters = runs[(dataset, depth)][0]["num_parameters"]
        depth_text = str(depth) if depth != 5 else str(depth) + " (default)"
        cells = [depth_text, channels_text, "--" if num_parameters is None else f"{num_parameters / 1e6:.2f}"]
        for dataset, _ in dataset_columns:
            for metric_key, _, _ in metric_columns:
                values = metric_values(runs[(dataset, depth)], metric_key)
                if len(values) == 0:
                    cells.append("--")
                    continue
                cell_text = format_number(float(np.mean(values)), 3)
                cell_text = decorate(cell_text, marks[(dataset, metric_key)][row_index])
                if len(values) > 1:
                    cell_text += r"{\scriptsize$\pm$" + format_number(float(np.std(values)), 3) + "}"
                cells.append(cell_text)
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Number of U-Net levels of EEGSepNet (both U-Nets, same channels per level; every other "
        r"setting unchanged). C-EOG-2 entries are the mean $\pm$ standard deviation over three training seeds (same "
        r"split)"
        + (", C-EOG-1 entries a single run (seed 42)" if len(dataset_columns) > 1 else "")
        + r". Best and second-best results are in bold and underlined.}"
    )
    lines.append(r"\label{tab:depth}")
    lines.append(r"\end{table*}")
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


CROSS_BENCHMARK_DIR = os.path.join("runs", "cross_benchmark")


def write_cross_benchmark_table(path):
    """Rt and CC of models trained on one ocular benchmark (C-EOG-1, C-EOG-2) and tested on the other
    (eval_cross_benchmark.py)."""
    methods = [("noisy_input", "Noisy input"), ("eegifnet", "EEGIFNet"), ("eegdfus", "EEGDfus"),
               ("band2cleanformer", "Band2CleanFormer"), ("specwave", "EEGSepNet")]
    # (training dataset, test dataset, result entry, column label)
    test_columns = [
        ("EOG", "EOG2", "native", r"C-EOG-1 $\rightarrow$ C-EOG-2"),
        ("EOG2", "EOG", "native", r"C-EOG-2 $\rightarrow$ C-EOG-1"),
    ]
    metric_columns = [("rrmse_temporal", True), ("cc", False)]

    values = []
    for method_key, _ in methods:
        row_values = []
        for training_dataset, test_dataset, result_entry, _ in test_columns:
            run = load_if_exists(os.path.join(CROSS_BENCHMARK_DIR, f"{method_key}_{training_dataset}.json"))
            entry = None
            if run is not None and test_dataset in run["test"]:
                entry = run["test"][test_dataset].get(result_entry)
            for metric_key, _ in metric_columns:
                row_values.append(None if entry is None else entry[metric_key])
        values.append(row_values)

    # best and second best among the trained methods (the noisy input is only a reference)
    marks = [["" for _ in row_values] for row_values in values]
    num_columns = len(test_columns) * len(metric_columns)
    for column_index in range(num_columns):
        lower_is_better = metric_columns[column_index % len(metric_columns)][1]
        column_values = [values[row_index][column_index] for row_index in range(1, len(methods))]
        column_marks = rank_marks(column_values, lower_is_better)
        for row_index in range(1, len(methods)):
            marks[row_index][column_index] = column_marks[row_index - 1]

    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{l " + " ".join(["cc"] * len(test_columns)) + "}", r"\toprule"]
    header = r"\multirow{2}{*}{Method}"
    rules = []
    for column_index, (_, _, _, column_label) in enumerate(test_columns):
        header += r" & \multicolumn{2}{c}{" + column_label + "}"
        first_column = 2 + 2 * column_index
        rules.append(r"\cmidrule(lr){" + f"{first_column}-{first_column + 1}" + "}")
    lines.append(header + r" \\")
    lines.append(" ".join(rules))
    lines.append("".join(r" & $R_t\downarrow$ & CC$\uparrow$" for _ in test_columns) + r" \\")
    lines.append(r"\midrule")
    for row_index, (_, method_label) in enumerate(methods):
        cells = [method_label]
        for column_index in range(num_columns):
            value = values[row_index][column_index]
            if value is None:
                cells.append("--")
                continue
            cell = format_number(value, 3)
            if marks[row_index][column_index] == "best":
                cell = r"\textbf{" + cell + "}"
            elif marks[row_index][column_index] == "second":
                cell = r"\underline{" + cell + "}"
            cells.append(cell)
        lines.append(" & ".join(cells) + r" \\")
        if row_index == 0:
            lines.append(r"\midrule")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{Cross-benchmark test between the two ocular benchmarks: models trained on C-EOG-1 and "
                 r"tested on C-EOG-2, and the other way round, without retraining. The noisy input is the reference without processing. "
                 r"Best results are in bold and second-best results are underlined.}")
    lines.append(r"\label{tab:cross_benchmark}")
    lines.append(r"\end{table*}")
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


def write_band_power_table(path, results):
    rows = [(method_label, method_key) for method_key, method_label, _ in BASELINES]
    rows.append((OURS_LABEL, OURS_NAME))
    values = []
    for _, method_key in rows:
        row_values = []
        for dataset in TABLE_DATASET_ORDER:
            run = results[dataset].get(method_key)
            row_values.append(None if run is None else macro_band_power_error(run["test"]))
        values.append(row_values)
    marks = []
    for column_index in range(len(TABLE_DATASET_ORDER)):
        marks.append(rank_marks([row_values[column_index] for row_values in values], True))

    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}"]
    lines.append(r"\begin{tabular}{l " + " ".join(["c"] * len(TABLE_DATASET_ORDER)) + "}")
    lines.append(r"\toprule")
    lines.append("Model & " + " & ".join(DATASET_LABELS[dataset] for dataset in TABLE_DATASET_ORDER) + r" \\")
    lines.append(r"\midrule")
    for row_index, (row_label, method_key) in enumerate(rows):
        if method_key == OURS_NAME:
            lines.append(r"\midrule")
        cells = [row_label]
        for column_index in range(len(TABLE_DATASET_ORDER)):
            value = values[row_index][column_index]
            if value is None:
                cells.append("--")
            else:
                cells.append(decorate(format_number(value, 4), marks[column_index][row_index]))
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(
        r"\caption{Macro-averaged absolute band-power error over the $\delta,\theta,\alpha,\beta,\gamma$ bands "
        r"(lower is better). C-MIXED-1-O: models retrained on C-MIXED-1-O, tested with all four recording-artifact "
        r"groups. Best results are in bold and second-best results are underlined.}"
    )
    lines.append(r"\label{tab:bandpower}")
    lines.append(r"\end{table}")
    with open(path, "w") as file:
        file.write("\n".join(lines) + "\n")


# ============================================================
# Figures
# ============================================================

METRIC_LABELS = {
    "rrmse_temporal": r"$R_t$",
    "rrmse_spectral": r"$R_s$",
    "cc": "CC",
    "snr_improvement_db": r"$\Delta$SNR (dB)",
}


def plot_curves(axis, by_snr, metric_key, color, marker, line_style, label):
    snr_levels = sorted(by_snr.keys(), key=lambda value: int(value))
    x_values = [int(value) for value in snr_levels]
    y_values = [by_snr[value][metric_key] for value in snr_levels]
    axis.plot(x_values, y_values, color=color, marker=marker, linestyle=line_style,
              markersize=3.5, linewidth=1.4, label=label)


def plot_cross_by_snr(path, results):
    methods = list(FIGURE_METHODS)
    figure, axes = plt.subplots(1, len(METRIC_KEYS), figsize=(11, 2.8))
    for column_index, metric_key in enumerate(METRIC_KEYS):
        axis = axes[column_index]
        for method_key, method_label, color, marker, line_style in methods:
            if method_key not in results["EOG2"]:
                continue
            plot_curves(axis, results["EOG2"][method_key]["test_by_controlled_snr"], metric_key,
                        color, marker, line_style, method_label)
        axis.set_title(METRIC_LABELS[metric_key], fontsize=10)
        axis.set_xlabel("Input SNR (dB)", fontsize=9)
        axis.grid(alpha=0.3)
        axis.tick_params(labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.88))
    figure.savefig(path)
    plt.close(figure)


def plot_band_power_errors(path, results):
    figure, axes = plt.subplots(1, len(DATASETS), figsize=(11, 2.8), sharey=False)
    band_positions = np.arange(len(BAND_NAMES))
    for dataset_index, dataset in enumerate(DATASETS):
        axis = axes[dataset_index]
        methods = [method for method in FIGURE_METHODS if method[0] in results[dataset]]
        bar_width = 0.8 / max(len(methods), 1)
        for method_index, (method_key, method_label, color, _, _) in enumerate(methods):
            metrics = results[dataset][method_key]["test"]
            errors = [metrics[f"band_power_absolute_error_{band}"] for band in BAND_NAMES]
            offset = (method_index - (len(methods) - 1) / 2) * bar_width
            axis.bar(band_positions + offset, errors, width=bar_width, color=color, label=method_label)
        axis.set_xticks(band_positions)
        axis.set_xticklabels([band.capitalize() for band in BAND_NAMES], fontsize=8)
        axis.set_title(DATASET_LABELS[dataset], fontsize=10)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Abs. band-power error", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(path)
    plt.close(figure)


# EEG estimates of baselines drawn under the EEGSepNet EEG row when the example file has them
# (make_specwave_examples.py stores them as <prefix>_eeg_<name>)
BASELINE_EXAMPLE_STYLES = [("EEGIFNet", "#7f7f7f"), ("Band2CleanFormer", "#e6862a")]


def relative_rms_error(estimate, reference):
    return float(np.sqrt(np.mean((estimate - reference) ** 2)) / np.sqrt(np.mean(reference ** 2)))


def plot_separation_example(path, examples_path, prefix, example_index, title):
    examples = np.load(examples_path)
    noisy = examples[f"{prefix}_noisy"][example_index, 0, :]
    true_sources = examples[f"{prefix}_true_sources"][example_index, :, :]
    model_key = f"{prefix}_pred_{OURS_NAME}"
    predicted_sources = examples[model_key][example_index, :, :]
    snr_db = float(examples[f"{prefix}_snr_db"][example_index])
    time_axis = np.arange(noisy.shape[0]) / 256.0
    baseline_styles = [
        (baseline_name, color) for baseline_name, color in BASELINE_EXAMPLE_STYLES
        if f"{prefix}_eeg_{baseline_name}" in examples.files
    ]

    # rows: input, EEG of EEGSepNet, EEG of each baseline, then the EOG, EMG and other outputs of EEGSepNet
    row_labels = ["Input", "EEG"] + [f"EEG\n{name}" for name, _ in baseline_styles] + ["EOG", "EMG", "Other"]
    source_rows = [1] + [len(baseline_styles) + 2 + source_index for source_index in range(3)]
    num_rows = len(row_labels)
    figure, axes = plt.subplots(num_rows, 2, figsize=(11, 1.6 * num_rows), gridspec_kw={"width_ratios": [3, 1]})
    axes[0, 0].plot(time_axis, noisy, color="#444444", linewidth=0.8)
    frequencies, noisy_psd = welch(noisy, fs=256.0, nperseg=256)
    axes[0, 1].semilogy(frequencies, noisy_psd, color="#444444", linewidth=0.9)
    for source_index in range(4):
        row = source_rows[source_index]
        axis = axes[row, 0]
        axis.plot(time_axis, true_sources[source_index, :], color="#222222", linewidth=1.0, label="ground truth")
        axis.plot(time_axis, predicted_sources[source_index, :], color="#d62728", linewidth=0.9,
                  alpha=0.85, label="EEGSepNet")
        _, true_psd = welch(true_sources[source_index, :], fs=256.0, nperseg=256)
        _, predicted_psd = welch(predicted_sources[source_index, :], fs=256.0, nperseg=256)
        axes[row, 1].semilogy(frequencies, true_psd + 1e-12, color="#222222", linewidth=1.0)
        axes[row, 1].semilogy(frequencies, predicted_psd + 1e-12, color="#d62728", linewidth=0.9, alpha=0.85)
    clean_eeg = true_sources[0, :]
    _, clean_psd = welch(clean_eeg, fs=256.0, nperseg=256)
    eeg_rows = [(1, predicted_sources[0, :])]
    for baseline_offset, (baseline_name, color) in enumerate(baseline_styles):
        row = 2 + baseline_offset
        baseline_eeg = examples[f"{prefix}_eeg_{baseline_name}"][example_index, :]
        axes[row, 0].plot(time_axis, clean_eeg, color="#222222", linewidth=1.0)
        axes[row, 0].plot(time_axis, baseline_eeg, color=color, linewidth=0.9, alpha=0.9, label=baseline_name)
        _, baseline_psd = welch(baseline_eeg, fs=256.0, nperseg=256)
        axes[row, 1].semilogy(frequencies, clean_psd + 1e-12, color="#222222", linewidth=1.0)
        axes[row, 1].semilogy(frequencies, baseline_psd + 1e-12, color=color, linewidth=0.9, alpha=0.9)
        eeg_rows.append((row, baseline_eeg))
    for row, eeg_estimate in eeg_rows:
        axes[row, 0].text(0.99, 0.95, rf"$R_t$={relative_rms_error(eeg_estimate, clean_eeg):.2f}",
                          transform=axes[row, 0].transAxes, ha="right", va="top", fontsize=8,
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8})
        # the clean EEG has almost no power above 80 Hz; cut the axis so the 1-80 Hz band stays readable
        axes[row, 1].set_ylim(bottom=1e-6)
    for row_index in range(num_rows):
        axes[row_index, 0].set_ylabel(row_labels[row_index], fontsize=9)
        axes[row_index, 0].tick_params(labelsize=8)
        axes[row_index, 1].tick_params(labelsize=8)
        axes[row_index, 0].grid(alpha=0.3)
        axes[row_index, 1].grid(alpha=0.3)
        axes[row_index, 1].set_xlim(0, 128)
        # upper edge of the EEGDenoiseNet EEG band-pass filter (1-80 Hz); the EOG is filtered at 0.3-10 Hz
        axes[row_index, 1].axvline(80.0, color="#888888", linestyle="--", linewidth=0.8)
    axes[num_rows - 1, 0].set_xlabel("Time (s)", fontsize=9)
    axes[num_rows - 1, 1].set_xlabel("Frequency (Hz)", fontsize=9)
    axes[0, 1].set_title("PSD", fontsize=10)
    axes[0, 0].set_title(f"{title} (input SNR {snr_db:.0f} dB)", fontsize=10)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    for baseline_offset in range(len(baseline_styles)):
        baseline_handles, baseline_labels = axes[2 + baseline_offset, 0].get_legend_handles_labels()
        handles = handles + baseline_handles
        labels = labels + baseline_labels
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / (1.6 * num_rows)))
    figure.savefig(path)
    plt.close(figure)


# ============================================================
# Main
# ============================================================

def main():
    os.makedirs(TABLE_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)
    results = load_all_results()

    caption_end = r" All methods are retrained on the same splits and scored with the same code. Best results are in bold and second-best results are underlined."
    write_comparison_table(
        os.path.join(TABLE_DIR, "main_controlled.tex"), results, ["EOG", "EMG", "MIXED"],
        r"Results on the three EEGDenoiseNet benchmarks C-EOG-1, C-EMG-1 and C-MIXED-1." + caption_end,
        "tab:main_controlled", digits=3, font_size=r"\footnotesize", column_separation="1.5pt", snr_digits=2,
    )
    write_comparison_table(
        os.path.join(TABLE_DIR, "cross.tex"), results, ["EOG2", "MIXED_O"],
        r"Results on the two benchmarks closest to real recordings: C-EOG-2 (semi-simulated multichannel EEG/EOG, "
        r"unseen test recordings) and C-MIXED-1-O (EOG, EMG and recording artifacts; models retrained on "
        r"C-MIXED-1-O and tested with all four recording-artifact groups present)." + caption_end,
        "tab:cross",
    )
    write_separation_table(os.path.join(TABLE_DIR, "separation.tex"), results)
    write_ablation_table(os.path.join(TABLE_DIR, "ablation.tex"), results)
    write_depth_table(os.path.join(TABLE_DIR, "depth.tex"))
    write_band_power_table(os.path.join(TABLE_DIR, "band_power.tex"), results)
    write_cross_benchmark_table(os.path.join(TABLE_DIR, "cross_benchmark.tex"))

    plot_cross_by_snr(os.path.join(FIGURE_DIR, "cross_by_snr.pdf"), results)
    plot_band_power_errors(os.path.join(FIGURE_DIR, "band_power_errors.pdf"), results)
    examples_path = os.path.join(OURS_DIR, "MIXED_examples.npz")
    if os.path.exists(examples_path):
        plot_separation_example(os.path.join(FIGURE_DIR, "separation_mixed.pdf"), examples_path, "clean", 0, "C-MIXED-1")
        if "other_noisy" in np.load(examples_path).files:
            plot_separation_example(os.path.join(FIGURE_DIR, "separation_mixed_other.pdf"), examples_path, "other", 0, "C-MIXED-1-O")
        else:
            print("No C-MIXED-1-O example decompositions yet")
    # more test segments for the appendix (make_specwave_examples.py --example-snr-levels -7 -3 0 2)
    more_examples_path = os.path.join(OURS_DIR, "MIXED_examples_more.npz")
    if os.path.exists(more_examples_path):
        more_examples = np.load(more_examples_path)
        for example_index, snr_db in enumerate(more_examples["clean_snr_db"]):
            snr_text = f"{int(round(float(snr_db)))}"
            plot_separation_example(os.path.join(FIGURE_DIR, f"separation_mixed_snr{snr_text}.pdf"),
                                    more_examples_path, "clean", example_index, "C-MIXED-1")
            if "other_noisy" in more_examples.files:
                plot_separation_example(os.path.join(FIGURE_DIR, f"separation_mixed_other_snr{snr_text}.pdf"),
                                        more_examples_path, "other", example_index, "C-MIXED-1-O")
    else:
        print("No example decompositions yet; run make_specwave_examples.py")

    # numbers quoted in the text
    summary = {}
    for dataset in ALL_DATASETS:
        summary[dataset] = {}
        for method_key, run in results[dataset].items():
            entry = {key: run["test"][key] for key in METRIC_KEYS}
            entry["macro_band_power_error"] = macro_band_power_error(run["test"])
            entry["num_parameters"] = run.get("num_parameters")
            if "test_other" in run:
                entry["test_other_rrmse_temporal"] = run["test_other"]["rrmse_temporal"]
            summary[dataset][method_key] = entry
    print(json.dumps(summary, indent=2))
    print("Tables and figures written to", PAPER_DIR)


if __name__ == "__main__":
    main()
