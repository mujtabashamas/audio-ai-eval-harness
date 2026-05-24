from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def load_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Load a PCM WAV file as mono float32 in [-1, 1]."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())

    if sample_width == 1:
        dtype = np.uint8
        audio = np.frombuffer(frames, dtype=dtype).astype(np.float32)
        audio = (audio - 128.0) / 128.0
    elif sample_width == 2:
        dtype = np.int16
        audio = np.frombuffer(frames, dtype=dtype).astype(np.float32) / 32768.0
    elif sample_width == 4:
        dtype = np.int32
        audio = np.frombuffer(frames, dtype=dtype).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    return audio.astype(np.float32), sample_rate


def align_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim two arrays to their shared length."""
    size = min(len(a), len(b))
    if size == 0:
        raise ValueError("Cannot compare empty audio arrays")
    return a[:size], b[:size]
