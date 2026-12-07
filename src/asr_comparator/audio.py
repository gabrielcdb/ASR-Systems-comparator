"""WAV helpers (standard library only) and optional microphone recording."""

from __future__ import annotations

import logging
import wave
from pathlib import Path

SAMPLE_RATE = 16_000

log = logging.getLogger(__name__)


def wav_duration(path: Path) -> float | None:
    """Duration in seconds of a PCM WAV file, or ``None`` if it cannot be read."""
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / float(wav.getframerate())
    except (wave.Error, OSError, EOFError):
        return None


def write_wav(path: Path, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    """Write mono 16-bit little-endian PCM samples to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16)


def read_wav_float32(path: Path):  # -> numpy.ndarray | None
    """Load a 16 kHz mono 16-bit WAV as a float32 numpy array in [-1, 1].

    Returns ``None`` if numpy is missing or the file has another format, so callers can
    fall back to letting the engine decode the file itself.
    """
    try:
        import numpy as np
    except ImportError:
        return None
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
                return None
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, OSError, EOFError):
        return None
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def record_until_enter(sample_rate: int = SAMPLE_RATE) -> bytes:  # pragma: no cover - needs a mic
    """Record mono 16-bit audio from the default microphone until Enter is pressed.

    Requires the optional ``sounddevice`` dependency (``pip install .[record]``).
    """
    import sounddevice as sd

    chunks: list[bytes] = []

    def callback(indata, frames, time_info, status) -> None:
        if status:
            log.warning("Audio input status: %s", status)
        chunks.append(bytes(indata))

    with sd.RawInputStream(samplerate=sample_rate, channels=1, dtype="int16", callback=callback):
        input("  Recording... press Enter when done. ")
    return b"".join(chunks)
