from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from pathlib import Path

import pytest

from asr_comparator.audio import SAMPLE_RATE, write_wav
from asr_comparator.engines import Engine, register_engine, unregister_engine


def make_tone(path: Path, seconds: float = 0.5, freq: float = 440.0) -> Path:
    """Write a short sine-wave WAV (stand-in for a spoken sentence)."""
    n = int(SAMPLE_RATE * seconds)
    samples = (int(8000 * math.sin(2 * math.pi * freq * i / SAMPLE_RATE)) for i in range(n))
    write_wav(path, b"".join(struct.pack("<h", s) for s in samples))
    return path


class FakeEngine(Engine):
    """Returns scripted transcripts keyed by WAV file name; ``fail`` makes it raise."""

    name = "fake"
    description = "test double"
    transcripts: dict[str, str] = {}  # noqa: RUF012 - set per test

    def __init__(self, **options: str) -> None:
        super().__init__(**options)
        self.loaded = self.closed = False
        self.calls: list[tuple[Path, str | None]] = []

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        self.calls.append((audio, language))
        if self.options.get("fail") == audio.name:
            raise RuntimeError("boom")
        return self.transcripts.get(f"{audio.parent.name}/{audio.name}", "")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def fake_engine() -> Iterator[type[FakeEngine]]:
    register_engine(FakeEngine)
    FakeEngine.transcripts = {}
    yield FakeEngine
    unregister_engine(FakeEngine.name)
