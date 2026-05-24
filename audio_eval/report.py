from __future__ import annotations

from .evaluator import ItemResult
from .manifest import EvalManifest


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown(manifest: EvalManifest, results: list[ItemResult]) -> str:
    passed = sum(1 for result in results if result.passed)
    failed = len(results) - passed
    status = "PASS" if failed == 0 else "FAIL"

    lines = [
        f"# Audio Eval Report: {manifest.suite}",
        "",
        f"**Status:** {status}",
        "",
        f"- Items evaluated: {len(results)}",
        f"- Passed: {passed}",
        f"- Failed: {failed}",
        "",
        "## Results",
        "",
        "| ID | Modality | SI-SDR Δ | Speaker Δ | Candidate RMS | Candidate Peak | Clipped | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for result in results:
        lines.append(
            "| "
            + " | ".join(
                [
                    result.id,
                    result.modality,
                    _fmt(result.si_sdr_delta),
                    _fmt(result.speaker_similarity_delta),
                    _fmt(result.candidate_rms),
                    _fmt(result.candidate_peak),
                    _fmt(result.candidate_clipped_ratio, 5),
                    "PASS" if result.passed else "FAIL",
                ],
            )
            + " |",
        )

    notes = [(result.id, note) for result in results for note in result.notes]
    if notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- `{item_id}`: {note}" for item_id, note in notes)

    lines.extend(
        [
            "",
            "## Thresholds",
            "",
        ],
    )
    if manifest.thresholds:
        lines.extend(f"- `{key}`: {value}" for key, value in manifest.thresholds.items())
    else:
        lines.append("- No custom thresholds supplied.")

    return "\n".join(lines) + "\n"
