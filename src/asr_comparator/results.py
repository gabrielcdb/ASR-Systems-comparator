"""Result data model and aggregation."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from asr_comparator.metrics import ErrorCounts, char_errors, word_errors

ALL_DATASETS = "ALL"


@dataclass
class UtteranceResult:
    """One engine's transcription of one sentence."""

    engine: str
    dataset: str
    index: int
    reference: str
    hypothesis: str
    words: ErrorCounts
    chars: ErrorCounts
    latency_s: float | None = None
    audio_duration_s: float | None = None
    error: str | None = None

    @classmethod
    def score(
        cls,
        engine: str,
        dataset: str,
        index: int,
        reference: str,
        hypothesis: str,
        *,
        latency_s: float | None = None,
        audio_duration_s: float | None = None,
        error: str | None = None,
    ) -> UtteranceResult:
        """Build a result, computing word and character errors after normalisation."""
        return cls(
            engine,
            dataset,
            index,
            reference,
            hypothesis,
            word_errors(reference, hypothesis),
            char_errors(reference, hypothesis),
            latency_s,
            audio_duration_s,
            error,
        )

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["wer"] = self.words.rate
        data["cer"] = self.chars.rate
        return data


@dataclass(frozen=True)
class Summary:
    """Corpus-level metrics for one engine on one dataset (or all datasets)."""

    engine: str
    dataset: str
    utterances: int
    failures: int
    words: ErrorCounts
    chars: ErrorCounts
    mean_latency_s: float | None
    median_latency_s: float | None
    real_time_factor: float | None

    @property
    def wer(self) -> float:
        return self.words.rate

    @property
    def cer(self) -> float:
        return self.chars.rate

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["wer"] = self.wer
        data["cer"] = self.cer
        return data


def summarize(engine: str, dataset: str, items: list[UtteranceResult]) -> Summary:
    """Aggregate utterances. WER/CER are corpus-level: total errors / total reference length."""
    words = sum((r.words for r in items), ErrorCounts())
    chars = sum((r.chars for r in items), ErrorCounts())
    latencies = [r.latency_s for r in items if r.latency_s is not None and r.error is None]
    timed = [r for r in items if r.latency_s is not None and r.audio_duration_s and r.error is None]
    rtf = (
        sum(r.latency_s for r in timed) / sum(r.audio_duration_s for r in timed)  # type: ignore[misc]
        if timed
        else None
    )
    return Summary(
        engine=engine,
        dataset=dataset,
        utterances=len(items),
        failures=sum(1 for r in items if r.error is not None),
        words=words,
        chars=chars,
        mean_latency_s=statistics.fmean(latencies) if latencies else None,
        median_latency_s=statistics.median(latencies) if latencies else None,
        real_time_factor=rtf,
    )


@dataclass
class Report:
    """All results of a comparison run."""

    results: list[UtteranceResult] = field(default_factory=list)
    engines: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    metadata: dict[str, object] = field(default_factory=dict)

    def add(self, result: UtteranceResult) -> None:
        self.results.append(result)
        if result.engine not in self.engines:
            self.engines.append(result.engine)
        if result.dataset not in self.datasets:
            self.datasets.append(result.dataset)

    def summaries(self) -> list[Summary]:
        """Per (dataset, engine) summaries followed by an all-datasets summary per engine."""
        out = []
        for dataset in [*self.datasets, ALL_DATASETS]:
            for engine in self.engines:
                items = [
                    r
                    for r in self.results
                    if r.engine == engine and (dataset == ALL_DATASETS or r.dataset == dataset)
                ]
                if items:
                    out.append(summarize(engine, dataset, items))
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "created_at": self.created_at,
            "metadata": self.metadata,
            "engines": self.engines,
            "datasets": self.datasets,
            "summaries": [s.to_dict() for s in self.summaries()],
            "results": [r.to_dict() for r in self.results],
        }
