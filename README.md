# EEGSepNet: hybrid spectrogram–waveform source separation for EEG artifact removal

EEGSepNet removes artifacts from single-channel EEG by separating each 2 s segment into four sources:
EEG, EOG, EMG and residual interference (*other*). 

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
```



## Running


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


One run of a baseline (each keeps its own recipe; see the header of `train_sota_baselines.py`):

```bash
python train_sota_baselines.py --model eegifnet --dataset EOG2 --save-dir runs/dynmix/eegifnet/EOG2
```
