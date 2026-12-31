# EEGSepNet: hybrid spectrogram–waveform source separation for EEG artifact removal

EEGSepNet removes artifacts from single-channel EEG by separating each 2 s segment into four sources:
EEG, EOG, EMG and residual interference (*other*). The four outputs add up to the input, and the removed artifacts
can be inspected.

- A spectral U-Net over the STFT frames and a waveform U-Net over the samples, five levels each
  (32, 48, 64, 96, 128 channels), share a cross-domain transformer at their bottleneck.
- In each U-Net, a multi-level attention links the skip features of all levels.
- The spectral decoder estimates each source with a time–frequency mask; the waveform decoder corrects the
  estimates; a learned mixture-consistency projection makes them add up to the input.
- 1.20 M parameters, one forward pass.

In the code, the model is called `specwave` (`model_specwave_unet.py`, `SpecWaveUNet`).

## Repository layout

```text
model_specwave_unet.py            EEGSepNet
modules/basic_blocks.py           convolution and Inception blocks
load_dataset.py                   EEGDenoiseNet benchmarks (C-EOG-1, C-EMG-1, C-MIXED-1)
recording_artifacts.py            recording artifacts of C-MIXED-1-O
eeg_denoise/eog2_data.py          C-EOG-2 data (semi-simulated, split by recording)
eeg_denoise/training.py           seeds, device, model selection
metrics.py, utils.py              evaluation metrics
benchmark_models/                 baselines
train_specwave_EEGDenoiseNet.py   train and test EEGSepNet on C-EOG-1, C-EMG-1, C-MIXED-1, C-MIXED-1-O
train_specwave_EOG2.py            train and test EEGSepNet on C-EOG-2
train_specwave_EOG2_subject.py    the same with a subject-independent split
train_sota_baselines.py           train and test a baseline on any benchmark
run_all.sh                        every method on all five benchmarks
report_scripts/                   figures and tables of the paper (optional)
```

## Data

The datasets are not included. Download them into these folders:

| Folder | Files | Source |
|---|---|---|
| `data/` | `EEG_all_epochs.npy`, `EOG_all_epochs.npy`, `EMG_all_epochs.npy` | [EEGDenoiseNet](https://github.com/ncclabsustech/EEGdenoiseNet) |
| `cross_data/` | `Contaminated_Data.mat`, `Pure_Data.mat`, `HEOG.mat`, `VEOG.mat` | [Klados and Bamidis, semi-simulated EEG/EOG](https://data.mendeley.com/datasets/wb6yvr725d/1) |
| `data/phyaat/` | `S1/S1_Signals.csv`, `S2/S2_Signals.csv`, `S3/S3_Signals.csv` | [PhyAAt](https://phyaat.github.io), real EEG without ground truth; only for `report_scripts/eval_phyaat_real_eeg.py` |

## Benchmarks

| Name in the code | Benchmark | Contamination | Split |
|---|---|---|---|
| `EOG` | C-EOG-1 | EOG | by segment |
| `EMG` | C-EMG-1 | EMG | by segment |
| `MIXED` | C-MIXED-1 | EOG + EMG (equal power) | by segment |
| `MIXED_O` | C-MIXED-1-O | C-MIXED-1 + recording artifacts | by segment |
| `EOG2` | C-EOG-2 | EOG spread by a head model | by recording |

- **EEGDenoiseNet benchmarks:** the EEG, EOG and EMG pools are split 8:1:1 before pairing. Each mixture is
  `EEG + gain * artifact` at one of ten SNRs from −7 to 2 dB (power ratio).
- **C-MIXED-1-O:** adds interference (line noise, drift, white noise), electrode movement, impedance variation and
  amplifier saturation. The *other* target is everything these change.
- **C-EOG-2:** nine frontal and temporal channels at 256 Hz; 54 recordings split 8:1:1 by recording.
- **Dynamic mixing** (all methods, p = 0.5): the clean EEG of a training sample is mixed with the artifacts of other
  training samples at a new SNR.

## Running

Run from the repository root, inside your Python environment.

All methods on all five benchmarks (Bash; Git Bash on Windows):

```bash
bash run_all.sh                 # or: PYTHON=/path/to/python bash run_all.sh
```

One run of EEGSepNet:

```bash
# C-EOG-1, C-EMG-1, C-MIXED-1: --noise-type EOG | EMG | MIXED
python train_specwave_EEGDenoiseNet.py --noise-type EOG --save-dir runs/dynmix/specwave/EOG

# C-MIXED-1-O
python train_specwave_EEGDenoiseNet.py --noise-type MIXED --corruption-prob 0.5 --save-dir runs/dynmix/specwave/MIXED_O

# C-EOG-2
python train_specwave_EOG2.py --save-dir runs/dynmix/specwave/EOG2

# C-EOG-2, subject-independent: train, validation and test recordings come from different subjects
python train_specwave_EOG2_subject.py --save-dir runs/subject_split/specwave/EOG2
```

The defaults are the settings of the paper: 60 epochs (100 on C-EOG-2), L1 loss, λ_a = 0.2 and dynamic mixing
with p = 0.5. Add `--seed 43` for another training seed. Ablations: `--no-spectrum-branch`, `--no-waveform-branch`,
`--no-cross-domain-attention`, `--no-multistage-attention`, `--no-mixture-consistency`, and
`--unet-channels 32,48,64` for fewer levels.

One run of a baseline (each keeps its own recipe; see the header of `train_sota_baselines.py`):

```bash
python train_sota_baselines.py --model eegifnet --dataset EOG2 --save-dir runs/dynmix/eegifnet/EOG2
```

`--model`: `eegifnet`, `eegdfus`, `band2cleanformer`, `fcnn`, `simplecnn`, `complexcnn` (1D-ResCNN), `rnnlstm`,
`det` (EEGDNet), `deepseparator`, `lrr_unet`. `--dataset`: `EOG2`, `EOG`, `EMG`, `MIXED`; add
`--corruption-prob 0.5` with `MIXED` for C-MIXED-1-O. Add `--split-by-subject` with `EOG2` for the
subject-independent split of `train_specwave_EOG2_subject.py`.

Each run writes `best.pt` (best checkpoint), `test_metrics.json`, `history.json` and `config.json` to its `--save-dir`.

## Figures and tables

`report_scripts/` holds the scripts that make the figures and tables of the paper from the finished runs. They are
not needed to train or test. The figure scripts write into `paper_specwave/figures/` by default (created if missing; most take
`--output` or `--figure-folder`). Run them from the repository root, for example:

```bash
python report_scripts/make_band_error_figure.py            # band-power error per EEG band
python report_scripts/eval_cross_benchmark.py              # C-EOG-1 <-> C-EOG-2 transfer
python report_scripts/check_eegdenoisenet_near_duplicates.py data   # near copies of test EEG in training
```

## Metrics

`metrics.py`: temporal and spectral RRMSE, correlation, SNR improvement, and the absolute band-power error over the
δ (0.5–4 Hz), θ (4–8 Hz), α (8–12 Hz), β (12–30 Hz) and γ (30–45 Hz) bands. For the artifact outputs: correlation
and RRMSE where the source is present, and leakage where it is absent.

## Baselines

- **EEGIFNet** and **EEGDfus**: ports of the official code with unchanged layers. EEGDfus uses its official 4000 epochs
  (the default); on one RTX 5060 Ti the five benchmarks take about 8 days in total.
- **Band2CleanFormer** and **LRR-UNet**: re-implemented from their papers (no public code).
- **FCNN, Simple-CNN, RNN-LSTM, 1D-ResCNN**: ports of the EEGDenoiseNet code; **EEGDNet** and **DeepSeparator**:
  ports of their official code.
