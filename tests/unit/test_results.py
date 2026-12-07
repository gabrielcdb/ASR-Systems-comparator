import pytest

from asr_comparator.results import ALL_DATASETS, Report, UtteranceResult


def test_corpus_level_aggregation() -> None:
    report = Report()
    report.add(
        UtteranceResult.score(
            "e", "d1", 0, "a b c d", "a b c d", latency_s=1.0, audio_duration_s=2.0
        )
    )
    report.add(UtteranceResult.score("e", "d2", 0, "a b", "x", latency_s=3.0, audio_duration_s=2.0))
    by_key = {(s.dataset, s.engine): s for s in report.summaries()}
    total = by_key[(ALL_DATASETS, "e")]
    # 2 errors (1 sub + 1 del) over 6 reference words, not the mean of per-sentence rates.
    assert total.wer == pytest.approx(2 / 6)
    assert total.mean_latency_s == pytest.approx(2.0)
    assert total.real_time_factor == pytest.approx(1.0)
    assert by_key[("d1", "e")].wer == 0.0


def test_failures_excluded_from_latency() -> None:
    report = Report()
    report.add(UtteranceResult.score("e", "d", 0, "a", "", latency_s=9.0, error="boom"))
    (summary, _all) = report.summaries()
    assert summary.failures == 1
    assert summary.mean_latency_s is None
    assert summary.wer == 1.0
