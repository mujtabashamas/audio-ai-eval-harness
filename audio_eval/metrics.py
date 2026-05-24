from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio_io import align_pair, load_wav_mono


EPS = 1e-8


@dataclass(frozen=True)
class AudioStats:
    duration_seconds: float
    rms: float
    peak: float
    clipped_ratio: float


def audio_stats(path: str | Path) -> AudioStats:
    audio, sample_rate = load_wav_mono(path)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    clipped = float(np.mean(np.abs(audio) >= 0.999)) if len(audio) else 0.0
    return AudioStats(
        duration_seconds=float(len(audio) / sample_rate),
        rms=float(np.sqrt(np.mean(np.square(audio))) if len(audio) else 0.0),
        peak=peak,
        clipped_ratio=clipped,
    )


def si_sdr(reference_path: str | Path, estimate_path: str | Path) -> float:
    """Compute scale-invariant SDR for paired mono WAV files."""
    reference, reference_sr = load_wav_mono(reference_path)
    estimate, estimate_sr = load_wav_mono(estimate_path)
    if reference_sr != estimate_sr:
        raise ValueError(f"Sample-rate mismatch: {reference_sr} != {estimate_sr}")

    reference, estimate = align_pair(reference, estimate)
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)

    projection = np.dot(estimate, reference) * reference / (np.dot(reference, reference) + EPS)
    noise = estimate - projection
    ratio = (np.sum(projection**2) + EPS) / (np.sum(noise**2) + EPS)
    return float(10 * np.log10(ratio + EPS))


def speaker_similarity(reference_path: str | Path, estimate_path: str | Path) -> float | None:
    """Optional speaker similarity adapter placeholder.

    In production, wire this to SpeechBrain ECAPA, Resemblyzer, or an internal speaker
    verifier. Returning None keeps the harness CI-friendly without downloading models.
    """
    _ = (reference_path, estimate_path)
    return None


def frechet_audio_distance(baseline_dir: str | Path, candidate_dir: str | Path) -> float | None:
    """Optional FAD adapter placeholder.

    In production, wire this to `frechet-audio-distance` or Microsoft's `fadtk`.
    """
    _ = (baseline_dir, candidate_dir)
    return None
