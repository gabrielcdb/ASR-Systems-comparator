"""Run engines over recorded datasets and collect scored results."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from asr_comparator.audio import wav_duration
from asr_comparator.datasets import Dataset, audio_path
from asr_comparator.engines import Engine
from asr_comparator.results import Report, UtteranceResult

log = logging.getLogger(__name__)

Clock = Callable[[], float]


def run_comparison(
    engines: Iterable[Engine],
    datasets: Iterable[Dataset],
    audio_dir: Path,
    *,
    clock: Clock = time.perf_counter,
) -> Report:
    """Transcribe every recorded sentence with every engine and score the transcripts.

    Sentences without a recording are skipped with a warning. An engine failing on one
    file is recorded as a failure (empty hypothesis) and the run continues.
    """
    engines = list(engines)
    datasets = list(datasets)
    report = Report()
    report.metadata["audio_dir"] = str(audio_dir)
    report.metadata["languages"] = {d.name: d.language for d in datasets}
    for engine in engines:
        log.info("Loading engine %s", engine.name)
        engine.load()
    try:
        for dataset in datasets:
            missing = 0
            for index, reference in enumerate(dataset.sentences):
                wav = audio_path(audio_dir, dataset, index)
                if not wav.is_file():
                    log.debug("No recording for %s #%d (%s)", dataset.name, index + 1, wav)
                    missing += 1
                    continue
                duration = wav_duration(wav)
                for engine in engines:
                    report.add(
                        _transcribe_one(engine, dataset, index, reference, wav, duration, clock)
                    )
            if missing:
                log.warning(
                    "%s: %d of %d sentences have no recording in %s and were skipped",
                    dataset.name,
                    missing,
                    len(dataset),
                    audio_dir / dataset.name,
                )
    finally:
        for engine in engines:
            engine.close()
    return report


def _transcribe_one(
    engine: Engine,
    dataset: Dataset,
    index: int,
    reference: str,
    wav: Path,
    duration: float | None,
    clock: Clock,
) -> UtteranceResult:
    start = clock()
    error: str | None = None
    try:
        hypothesis = engine.transcribe(wav, dataset.language)
    except Exception as exc:
        log.error("%s failed on %s: %s", engine.name, wav, exc)
        hypothesis, error = "", f"{type(exc).__name__}: {exc}"
    latency = clock() - start
    result = UtteranceResult.score(
        engine.name,
        dataset.name,
        index,
        reference,
        hypothesis,
        latency_s=latency,
        audio_duration_s=duration,
        error=error,
    )
    log.info(
        "[%s] %s #%d WER %.0f%%: %s",
        engine.name,
        dataset.name,
        index + 1,
        result.words.rate * 100,
        hypothesis,
    )
    return result
