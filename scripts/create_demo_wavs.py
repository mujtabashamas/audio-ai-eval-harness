from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16_000
DURATION_SECONDS = 1.5


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def tone(freq: float, noise: float = 0.0, phase: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.linspace(0, DURATION_SECONDS, int(SAMPLE_RATE * DURATION_SECONDS), endpoint=False)
    signal = 0.35 * np.sin(2 * math.pi * freq * t + phase)
    if noise:
        signal = signal + noise * rng.normal(size=signal.shape)
    return signal.astype(np.float32)


def main() -> None:
    reference = tone(220.0, noise=0.0)
    baseline = tone(220.0, noise=0.035, phase=0.02)
    candidate = tone(220.0, noise=0.015, phase=0.01)

    write_wav(ROOT / "samples/reference/stem_001.wav", reference)
    write_wav(ROOT / "samples/baseline/stem_001.wav", baseline)
    write_wav(ROOT / "samples/candidate/stem_001.wav", candidate)
    print("Created demo WAV files under samples/")


if __name__ == "__main__":
    main()
