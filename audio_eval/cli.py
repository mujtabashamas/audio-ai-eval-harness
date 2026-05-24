from __future__ import annotations

import argparse
from pathlib import Path

from .evaluator import evaluate_manifest
from .manifest import load_manifest
from .report import render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an audio AI regression evaluation.")
    parser.add_argument("--manifest", required=True, help="Path to evaluation manifest JSON.")
    parser.add_argument("--out", default="reports/audio-eval-report.md", help="Markdown report output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_manifest(args.manifest)
    results = evaluate_manifest(manifest)
    report = render_markdown(manifest, results)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)

    failed = [result for result in results if not result.passed]
    print(f"Wrote report: {out_path}")
    print(f"Status: {'FAIL' if failed else 'PASS'} ({len(results) - len(failed)}/{len(results)} passed)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
