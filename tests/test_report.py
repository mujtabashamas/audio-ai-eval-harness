from __future__ import annotations

from audio_eval.evaluator import ItemResult
from audio_eval.manifest import EvalManifest
from audio_eval.report import render_markdown


def test_report_contains_status() -> None:
    manifest = EvalManifest(suite="demo", items=[], thresholds={"si_sdr_delta_min": -0.5})
    result = ItemResult(
        id="x",
        modality="voice",
        baseline_duration=1.0,
        candidate_duration=1.0,
        baseline_rms=0.1,
        candidate_rms=0.1,
        baseline_peak=0.5,
        candidate_peak=0.5,
        baseline_clipped_ratio=0.0,
        candidate_clipped_ratio=0.0,
        baseline_si_sdr=10.0,
        candidate_si_sdr=11.0,
        si_sdr_delta=1.0,
        baseline_speaker_similarity=None,
        candidate_speaker_similarity=None,
        speaker_similarity_delta=None,
        passed=True,
        notes=[],
    )
    report = render_markdown(manifest, [result])
    assert "**Status:** PASS" in report
    assert "| x | voice | 1.000 | n/a |" in report
