"""Writers for comparison reports: JSON (full detail), Markdown and CSV (summary tables)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from asr_comparator.results import Report, Summary

CSV_FIELDS = (
    "dataset",
    "engine",
    "utterances",
    "failures",
    "reference_words",
    "wer",
    "substitutions",
    "deletions",
    "insertions",
    "cer",
    "mean_latency_s",
    "median_latency_s",
    "real_time_factor",
)


def _row(summary: Summary) -> dict[str, object]:
    return {
        "dataset": summary.dataset,
        "engine": summary.engine,
        "utterances": summary.utterances,
        "failures": summary.failures,
        "reference_words": summary.words.reference_length,
        "wer": round(summary.wer, 4),
        "substitutions": summary.words.substitutions,
        "deletions": summary.words.deletions,
        "insertions": summary.words.insertions,
        "cer": round(summary.cer, 4),
        "mean_latency_s": _round(summary.mean_latency_s),
        "median_latency_s": _round(summary.median_latency_s),
        "real_time_factor": _round(summary.real_time_factor),
    }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def to_json(report: Report) -> str:
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"


def to_csv(report: Report) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for summary in report.summaries():
        writer.writerow(_row(summary))
    return buffer.getvalue()


def _pct(value: float) -> str:
    return f"{value * 100:.1f} %"


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} s"


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def to_markdown(report: Report, title: str = "ASR comparison") -> str:
    lines = [f"# {title}", "", f"Generated {report.created_at}.", ""]
    lines += [
        "| Dataset | Engine | Utt. | Failures | Words | WER | S / D / I | CER "
        "| Mean latency | Median latency | RTF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report.summaries():
        w = s.words
        lines.append(
            f"| {s.dataset} | {s.engine} | {s.utterances} | {s.failures} | "
            f"{w.reference_length} | {_pct(s.wer)} | "
            f"{w.substitutions} / {w.deletions} / {w.insertions} | {_pct(s.cer)} | "
            f"{_seconds(s.mean_latency_s)} | {_seconds(s.median_latency_s)} | "
            f"{_ratio(s.real_time_factor)} |"
        )
    lines += [
        "",
        "WER/CER are corpus-level ((S + D + I) / N, after lower-casing and removing "
        "punctuation) and can exceed 100 %. RTF = processing time / audio duration.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: Report, output_dir: Path, title: str = "ASR comparison") -> list[Path]:
    """Write ``report.json``, ``summary.md`` and ``summary.csv`` into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "report.json": to_json(report),
        "summary.md": to_markdown(report, title),
        "summary.csv": to_csv(report),
    }
    paths = []
    for name, content in files.items():
        path = output_dir / name
        path.write_text(content, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths
