"""Sentence datasets: plain-text files with one sentence to read aloud per line."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_LANG_SUFFIX = re.compile(r"_([a-z]{2})(?:_\d+)?$")


@dataclass(frozen=True)
class Dataset:
    name: str
    sentences: tuple[str, ...]
    language: str | None = None

    def __len__(self) -> int:
        return len(self.sentences)


def guess_language(name: str) -> str | None:
    """Return the ISO 639-1 code encoded in a dataset name like ``story_fr``, if any."""
    match = _LANG_SUFFIX.search(name)
    return match.group(1) if match else None


def load_dataset(path: Path, language: str | None = None) -> Dataset:
    """Load a UTF-8 sentence file; blank lines are ignored, surrounding spaces stripped."""
    text = path.read_text(encoding="utf-8-sig")
    sentences = tuple(line.strip() for line in text.splitlines() if line.strip())
    return Dataset(path.stem, sentences, language or guess_language(path.stem))


def audio_path(audio_dir: Path, dataset: Dataset, index: int) -> Path:
    """Location of the recording of sentence ``index`` (0-based) of ``dataset``.

    Layout: ``<audio_dir>/<dataset name>/<1-based index, 3 digits>.wav``.
    """
    return audio_dir / dataset.name / f"{index + 1:03d}.wav"
