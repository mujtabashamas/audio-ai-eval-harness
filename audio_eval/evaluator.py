from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .manifest import EvalItem, EvalManifest
from .metrics import audio_stats, si_sdr, speaker_similarity


@dataclass(frozen=True)
class ItemResult:
    id: str
    modality: str
    baseline_duration: float
    candidate_duration: float
    baseline_rms: float
    candidate_rms: float
    baseline_peak: float
    candidate_peak: float
    baseline_clipped_ratio: float
    candidate_clipped_ratio: float
    baseline_si_sdr: float | None
    candidate_si_sdr: float | None
    si_sdr_delta: float | None
    baseline_speaker_similarity: float | None
    candidate_speaker_similarity: float | None
    speaker_similarity_delta: float | None
    passed: bool
    notes: list[str]


def evaluate_item(item: EvalItem, thresholds: dict[str, float]) -> ItemResult:
    baseline_stats = audio_stats(item.baseline)
    candidate_stats = audio_stats(item.candidate)
    notes: list[str] = []

    baseline_si_sdr = None
    candidate_si_sdr = None
    si_sdr_delta = None
    baseline_speaker = None
    candidate_speaker = None
    speaker_delta = None

    if item.reference:
        reference = Path(item.reference)
        baseline_si_sdr = si_sdr(reference, item.baseline)
        candidate_si_sdr = si_sdr(reference, item.candidate)
        si_sdr_delta = candidate_si_sdr - baseline_si_sdr
        baseline_speaker = speaker_similarity(reference, item.baseline)
        candidate_speaker = speaker_similarity(reference, item.candidate)
        if baseline_speaker is not None and candidate_speaker is not None:
            speaker_delta = candidate_speaker - baseline_speaker

    passed = True
    min_si_sdr_delta = thresholds.get("si_sdr_delta_min")
    if min_si_sdr_delta is not None and si_sdr_delta is not None and si_sdr_delta < min_si_sdr_delta:
        passed = False
        notes.append(f"SI-SDR regression below threshold: {si_sdr_delta:.3f} < {min_si_sdr_delta:.3f}")

    min_speaker_delta = thresholds.get("speaker_similarity_delta_min")
    if min_speaker_delta is not None and speaker_delta is not None and speaker_delta < min_speaker_delta:
        passed = False
        notes.append(
            f"Speaker similarity regression below threshold: {speaker_delta:.3f} < {min_speaker_delta:.3f}",
        )

    max_clip_ratio = thresholds.get("candidate_clipped_ratio_max", 0.001)
    if candidate_stats.clipped_ratio > max_clip_ratio:
        passed = False
        notes.append(f"Candidate clipping ratio too high: {candidate_stats.clipped_ratio:.5f}")

    return ItemResult(
        id=item.id,
        modality=item.modality,
        baseline_duration=baseline_stats.duration_seconds,
        candidate_duration=candidate_stats.duration_seconds,
        baseline_rms=baseline_stats.rms,
        candidate_rms=candidate_stats.rms,
        baseline_peak=baseline_stats.peak,
        candidate_peak=candidate_stats.peak,
        baseline_clipped_ratio=baseline_stats.clipped_ratio,
        candidate_clipped_ratio=candidate_stats.clipped_ratio,
        baseline_si_sdr=baseline_si_sdr,
        candidate_si_sdr=candidate_si_sdr,
        si_sdr_delta=si_sdr_delta,
        baseline_speaker_similarity=baseline_speaker,
        candidate_speaker_similarity=candidate_speaker,
        speaker_similarity_delta=speaker_delta,
        passed=passed,
        notes=notes,
    )


def evaluate_manifest(manifest: EvalManifest) -> list[ItemResult]:
    return [evaluate_item(item, manifest.thresholds) for item in manifest.items]
