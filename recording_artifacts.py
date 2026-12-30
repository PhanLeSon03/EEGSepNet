import math

import torch

ARTIFACT_NAMES = ["interference", "movement", "impedance", "saturation"]
CONDITION_NAMES = ARTIFACT_NAMES + ["all"]


def uniform(low, high, batch_size, generator, device):
    values = torch.rand(batch_size, 1, 1, generator=generator, device=device)
    return low + (high - low) * values


def scale_to_snr(artifact, clean, snr_min_db, snr_max_db, generator):
    """Scale artifact [B, 1, T] to a random SNR (power dB) relative to clean."""
    batch_size = artifact.size(0)
    target_snr_db = uniform(snr_min_db, snr_max_db, batch_size, generator, artifact.device)
    clean_rms = torch.sqrt(clean.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    artifact_rms = torch.sqrt(artifact.pow(2).mean(dim=-1, keepdim=True) + 1e-12)
    scale = clean_rms / (artifact_rms * torch.pow(10.0, target_snr_db / 20.0) + 1e-12)
    return artifact * scale


def make_other_artifacts(clean, fs, snr_min_db, snr_max_db, generator):
    """Interference: power-line noise, baseline drift, white noise.

    clean: [B, 1, T]. Every sample gets a random subset (at least one) of the three artifact types,
    scaled to a random SNR relative to the clean EEG. Returns [B, 1, T].
    """
    device = clean.device
    batch_size = clean.size(0)
    signal_length = clean.size(-1)
    time_axis = torch.arange(signal_length, device=device, dtype=clean.dtype) / fs
    time_axis = time_axis.view(1, 1, signal_length)

    # power-line interference at 50 Hz or 60 Hz with a weak harmonic
    use_60_hz = torch.rand(batch_size, 1, 1, generator=generator, device=device) < 0.5
    line_frequency = 50.0 + 10.0 * use_60_hz.to(clean.dtype)
    line_phase = uniform(0.0, 2.0 * math.pi, batch_size, generator, device)
    line_noise = torch.sin(2.0 * math.pi * line_frequency * time_axis + line_phase)
    line_noise = line_noise + 0.2 * torch.sin(4.0 * math.pi * line_frequency * time_axis + line_phase)

    # slow baseline drift: very-low-frequency sine plus a linear trend
    drift_frequency = uniform(0.05, 0.5, batch_size, generator, device)
    drift_phase = uniform(0.0, 2.0 * math.pi, batch_size, generator, device)
    drift_slope = uniform(-1.0, 1.0, batch_size, generator, device)
    baseline_drift = torch.sin(2.0 * math.pi * drift_frequency * time_axis + drift_phase)
    baseline_drift = baseline_drift + drift_slope * (time_axis / time_axis.max() - 0.5)

    # broadband sensor noise
    white_noise = torch.randn(batch_size, 1, signal_length, generator=generator, device=device, dtype=clean.dtype)

    def unit_rms(signal):
        return signal / torch.sqrt(signal.pow(2).mean(dim=-1, keepdim=True) + 1e-12)

    component_list = [unit_rms(line_noise), unit_rms(baseline_drift), unit_rms(white_noise)]
    component_presence = torch.rand(batch_size, 3, 1, generator=generator, device=device) < 0.5
    no_component = component_presence.sum(dim=1, keepdim=True) == 0
    component_presence[:, 0:1, :] = component_presence[:, 0:1, :] | no_component
    component_weights = uniform(0.5, 1.5, batch_size, generator, device).expand(batch_size, 3, 1) * component_presence.to(clean.dtype)

    other_artifact = torch.zeros_like(clean)
    for i in range(3):
        other_artifact = other_artifact + component_weights[:, i:i + 1, :] * component_list[i]
    return scale_to_snr(other_artifact, clean, snr_min_db, snr_max_db, generator)


def make_electrode_movement(clean, fs, snr_min_db, snr_max_db, generator):
    """1-3 decaying baseline steps (electrode movement / electrode pop). Returns [B, 1, T]."""
    batch_size = clean.size(0)
    signal_length = clean.size(-1)
    device = clean.device
    time_axis = torch.arange(signal_length, device=device, dtype=clean.dtype).view(1, 1, signal_length) / fs
    max_num_events = 3
    movement = torch.zeros_like(clean)
    num_events = torch.randint(1, max_num_events + 1, (batch_size, 1, 1), generator=generator, device=device)
    for event_index in range(max_num_events):
        is_active = (num_events > event_index).to(clean.dtype)
        onset_time = uniform(0.0, signal_length / fs, batch_size, generator, device)
        decay_time = uniform(0.05, 0.5, batch_size, generator, device)
        step_sign = torch.where(torch.rand(batch_size, 1, 1, generator=generator, device=device) < 0.5, -1.0, 1.0)
        step_amplitude = step_sign * uniform(0.5, 1.5, batch_size, generator, device)
        time_since_onset = time_axis - onset_time
        is_after_onset = (time_since_onset >= 0).to(clean.dtype)
        decaying_step = torch.exp(-time_since_onset.clamp_min(0.0) / decay_time) * is_after_onset
        movement = movement + is_active * step_amplitude * decaying_step
    return scale_to_snr(movement, clean, snr_min_db, snr_max_db, generator)


def apply_impedance_variation(noisy, fs, generator):
    """Multiply by a slowly varying electrode gain."""
    batch_size = noisy.size(0)
    signal_length = noisy.size(-1)
    device = noisy.device
    time_axis = torch.arange(signal_length, device=device, dtype=noisy.dtype).view(1, 1, signal_length) / fs
    modulation_depth = uniform(0.2, 0.5, batch_size, generator, device)
    modulation_frequency = uniform(0.2, 2.0, batch_size, generator, device)
    modulation_phase = uniform(0.0, 2.0 * math.pi, batch_size, generator, device)
    gain = 1.0 + modulation_depth * torch.sin(2.0 * math.pi * modulation_frequency * time_axis + modulation_phase)
    return noisy * gain


def apply_amplifier_saturation(noisy, generator):
    """Clip every sample at a random quantile of its absolute amplitude."""
    batch_size = noisy.size(0)
    signal_length = noisy.size(-1)
    device = noisy.device
    clip_quantile = uniform(0.85, 0.97, batch_size, generator, device)
    sorted_amplitude, _ = noisy.abs().sort(dim=-1)
    quantile_index = (clip_quantile * (signal_length - 1)).round().long()
    clip_level = torch.gather(sorted_amplitude, dim=-1, index=quantile_index)
    return torch.maximum(torch.minimum(noisy, clip_level), -clip_level)


def apply_recording_artifacts(noisy, sources, artifact_presence, args, generator):
    """Apply the artifacts marked in artifact_presence [B, 4] (bool, order of ARTIFACT_NAMES).

    noisy: [B, 1, T], sources: [B, 4, T]. Uses args.fs, args.other_snr_min/max (interference) and
    args.movement_snr_min/max. Returns new (noisy, sources).
    """
    batch_size = noisy.size(0)
    presence_view = artifact_presence.view(batch_size, len(ARTIFACT_NAMES), 1)
    use_interference = presence_view[:, 0:1, :]
    use_movement = presence_view[:, 1:2, :]
    use_impedance = presence_view[:, 2:3, :]
    use_saturation = presence_view[:, 3:4, :]

    clean = sources[:, 0:1, :]
    # every artifact is drawn for the whole batch and kept only where selected
    interference = make_other_artifacts(clean, args.fs, args.other_snr_min, args.other_snr_max, generator)
    corrupted = noisy + interference * use_interference.to(noisy.dtype)
    movement = make_electrode_movement(clean, args.fs, args.movement_snr_min, args.movement_snr_max, generator)
    corrupted = corrupted + movement * use_movement.to(noisy.dtype)
    corrupted = torch.where(use_impedance, apply_impedance_variation(corrupted, args.fs, generator), corrupted)
    corrupted = torch.where(use_saturation, apply_amplifier_saturation(corrupted, generator), corrupted)

    new_sources = sources.clone()
    known_sources_sum = sources[:, 0:3, :].sum(dim=1, keepdim=True)
    new_sources[:, 3:4, :] = corrupted - known_sources_sum
    corrupted_std = corrupted.std(dim=-1, keepdim=True).clamp_min(1e-8)
    return corrupted / corrupted_std, new_sources / corrupted_std


def random_artifact_presence(batch_size, probability, generator, device):
    """With the given probability a sample gets a random non-empty subset of the artifacts, otherwise none."""
    artifact_presence = torch.rand(batch_size, len(ARTIFACT_NAMES), generator=generator, device=device) < 0.5
    random_choice = torch.randint(0, len(ARTIFACT_NAMES), (batch_size,), generator=generator, device=device)
    is_empty = artifact_presence.sum(dim=1) == 0
    # an empty subset gets one random artifact instead
    one_hot_choice = torch.nn.functional.one_hot(random_choice, len(ARTIFACT_NAMES)).bool()
    artifact_presence = torch.where(is_empty.view(batch_size, 1), one_hot_choice, artifact_presence)
    is_selected = torch.rand(batch_size, generator=generator, device=device) < probability
    return artifact_presence & is_selected.view(batch_size, 1)


def corrupt_batch(noisy, sources, probability, args, generator):
    """Training augmentation: a random fraction of the batch gets random recording artifacts."""
    if probability <= 0.0:
        return noisy, sources
    artifact_presence = random_artifact_presence(noisy.size(0), probability, generator, noisy.device)
    return apply_recording_artifacts(noisy, sources, artifact_presence, args, generator)


def make_corrupted_set(data, condition_name, args):
    """Deterministic set for one test condition (CONDITION_NAMES), or 'mixed': half of the samples
    unchanged and the other half with random artifacts, as in training (used for validation)."""
    device = data["noisy"].device
    num_samples = data["noisy"].size(0)
    generator = torch.Generator(device=device)
    if condition_name == "mixed":
        generator.manual_seed(args.seed + 3000)
        artifact_presence = random_artifact_presence(num_samples, 0.5, generator, device)
    else:
        generator.manual_seed(args.seed + 3001 + CONDITION_NAMES.index(condition_name))
        artifact_presence = torch.zeros(num_samples, len(ARTIFACT_NAMES), dtype=torch.bool, device=device)
        if condition_name == "all":
            artifact_presence[:, :] = True
        else:
            artifact_presence[:, ARTIFACT_NAMES.index(condition_name)] = True
    noisy, sources = apply_recording_artifacts(data["noisy"], data["sources"], artifact_presence, args, generator)
    return {"noisy": noisy, "sources": sources, "snr_db": data["snr_db"]}
