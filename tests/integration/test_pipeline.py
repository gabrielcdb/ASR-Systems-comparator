"""End-to-end: datasets + generated WAV files + fake engine -> CLI -> report files."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from asr_comparator.cli import main
from asr_comparator.datasets import load_dataset
from asr_comparator.engines import create_engine
from asr_comparator.runner import run_comparison
from tests.conftest import make_tone

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def workspace(tmp_path: Path, fake_engine):
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "demo_en.txt").write_text(
        "Once upon a time.\nThe dragon flew away.\nThe end.\n", encoding="utf-8"
    )
    audio = tmp_path / "recordings"
    make_tone(audio / "demo_en" / "001.wav", seconds=0.5)
    make_tone(audio / "demo_en" / "002.wav", seconds=1.0)
    # 003.wav intentionally missing: the sentence must be skipped.
    fake_engine.transcripts = {
        "demo_en/001.wav": "once upon a time",
        "demo_en/002.wav": "the dragon flew",
    }
    return tmp_path, datasets, audio


def test_cli_run_writes_reports(workspace, capsys) -> None:
    tmp_path, datasets, audio = workspace
    out = tmp_path / "results"
    code = main(
        ["run", str(datasets), "--audio-dir", str(audio), "-e", "fake", "--output", str(out)]
    )
    assert code == 0

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["engines"] == ["fake"]
    assert report["metadata"]["languages"] == {"demo_en": "en"}
    assert len(report["results"]) == 2
    first, second = report["results"]
    assert first["wer"] == 0.0
    assert second["words"] == {
        "substitutions": 0,
        "deletions": 1,
        "insertions": 0,
        "reference_length": 4,
    }
    assert second["audio_duration_s"] == pytest.approx(1.0)
    assert second["latency_s"] >= 0

    overall = next(s for s in report["summaries"] if s["dataset"] == "ALL")
    assert overall["wer"] == pytest.approx(1 / 8)
    assert overall["failures"] == 0

    rows = list(csv.DictReader((out / "summary.csv").open(encoding="utf-8")))
    assert [(r["dataset"], r["engine"]) for r in rows] == [("demo_en", "fake"), ("ALL", "fake")]
    assert float(rows[1]["wer"]) == pytest.approx(0.125)

    markdown = (out / "summary.md").read_text(encoding="utf-8")
    assert "| demo_en | fake | 2 | 0 | 8 | 12.5 % |" in markdown
    assert "12.5 %" in capsys.readouterr().out


def test_engine_failure_is_recorded(workspace) -> None:
    _tmp_path, datasets, audio = workspace
    engine = create_engine("fake", fail="002.wav")
    dataset = load_dataset(datasets / "demo_en.txt")
    ticks = iter([0.0, 0.25, 1.0, 1.5])
    report = run_comparison([engine], [dataset], audio, clock=lambda: next(ticks))
    assert engine.loaded and engine.closed
    assert [c[1] for c in engine.calls] == ["en", "en"]
    ok, failed = report.results
    assert ok.latency_s == pytest.approx(0.25)
    assert failed.error == "RuntimeError: boom"
    assert failed.hypothesis == ""
    (summary, _all) = report.summaries()
    assert summary.failures == 1
    assert summary.mean_latency_s == pytest.approx(0.25)
    assert summary.real_time_factor == pytest.approx(0.5)


def test_cli_without_recordings_fails(tmp_path: Path, fake_engine) -> None:
    (tmp_path / "x_en.txt").write_text("hello\n", encoding="utf-8")
    code = main(
        [
            "run",
            str(tmp_path / "x_en.txt"),
            "--audio-dir",
            str(tmp_path),
            "-e",
            "fake",
            "--output",
            str(tmp_path / "out"),
        ]
    )
    assert code == 1


def test_cli_unavailable_engine(tmp_path: Path) -> None:
    assert main(["run", "--audio-dir", str(tmp_path), "-e", "command"]) == 2


def test_cli_bad_option() -> None:
    with pytest.raises(SystemExit):
        main(["run", "-o", "no-dot=1"])


def test_rescore_legacy_example(tmp_path: Path, capsys) -> None:
    code = main(
        [
            "rescore-legacy",
            str(REPO / "examples" / "legacy_results.json"),
            "--output",
            str(tmp_path),
        ]
    )
    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["engines"] == ["julius-grammar", "lee-ueno", "openai-whisper-api"]
    assert report["datasets"] == ["story_long_en", "story_short_en", "story_fr", "commands_en"]
    assert len(report["results"]) == (20 + 35 + 19 + 50) * 3
    summaries = {(s["dataset"], s["engine"]): s for s in report["summaries"]}
    # The grammar-constrained recogniser wins on the command set, Whisper on stories.
    commands = {e: summaries[("commands_en", e)]["wer"] for e in report["engines"]}
    assert min(commands, key=commands.get) == "julius-grammar"
    story = {e: summaries[("story_long_en", e)]["wer"] for e in report["engines"]}
    assert min(story, key=story.get) == "openai-whisper-api"
    assert "Re-scored legacy results" in capsys.readouterr().out


def test_module_entry_point() -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "asr_comparator", "list-engines"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "whisper" in completed.stdout
    assert "julius" in completed.stdout
