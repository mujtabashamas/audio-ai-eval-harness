# Audio AI Eval Harness

Production-style evaluation harness for voice cloning, music generation, and stem separation systems.

This repo is designed as a small, practical demo for audio AI teams moving from "sounds good to me" to repeatable quality checks. It gives a clean CLI, metric abstraction, paired-file evaluation, regression thresholds, and Markdown reports.

## Why This Exists

Audio model changes are easy to ship and hard to trust without measurement. A voice conversion patch, MusicGen continuation change, or Demucs/UVR model swap can improve one sample while quietly regressing another.

This harness creates a repeatable baseline/candidate comparison:

- Voice cloning: speaker similarity and formant/prosody hooks.
- Music generation: FAD/CLAP hooks for distribution and prompt alignment.
- Stem separation: SI-SDR on paired references.
- Production checks: thresholds, pass/fail status, and report output.

The default implementation stays lightweight. Heavy libraries such as `speechbrain`, `frechet-audio-distance`, and `torchmetrics` are optional adapters so the harness can run in CI without a GPU.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python scripts/create_demo_wavs.py
python -m audio_eval --manifest examples/manifest.json --out reports/demo-report.md
```

## Manifest Format

```json
{
  "suite": "voice-regression",
  "items": [
    {
      "id": "voice_001",
      "modality": "voice",
      "reference": "samples/reference/voice_001.wav",
      "baseline": "samples/baseline/voice_001.wav",
      "candidate": "samples/candidate/voice_001.wav"
    }
  ],
  "thresholds": {
    "si_sdr_delta_min": -0.5,
    "speaker_similarity_delta_min": -0.02
  }
}
```

## Supported Metrics

| Metric | Use | Default |
|---|---|---|
| SI-SDR | Stem separation and paired waveform quality | Implemented with NumPy |
| RMS / peak | Sanity checks for silence/clipping | Implemented with NumPy |
| Speaker similarity | Voice cloning identity preservation | Optional adapter hook |
| FAD | Music generation distribution quality | Optional adapter hook |
| CLAP score | Prompt/audio alignment | Optional adapter hook |

## Suggested Production Flow

1. Keep fixed evaluation sets for voice, music, and stems.
2. Run this harness before every model or inference change.
3. Fail CI on major metric regressions.
4. Attach the generated report to deploy notes.
5. Pair objective metrics with a small MOS panel for customer-facing releases.

## Roadmap

- Add SpeechBrain ECAPA adapter for speaker similarity.
- Add FAD adapter using `frechet-audio-distance` or `fadtk`.
- Add Modal batch runner for GPU-backed evaluation jobs.
- Add HTML report output with waveform thumbnails.
- Add MOS panel export/import flow.

## License

MIT
