import sys
from pathlib import Path

from asr_comparator.engines import create_engine
from asr_comparator.engines.external import parse_julius_output


def test_parse_julius_output() -> None:
    stdout = (
        "### read waveform input\n"
        "pass1_best: <s> all group retreat </s>\n"
        "sentence1: <s> all group retreat </s>\n"
        "wseq1: <s> all group retreat </s>\n"
    )
    assert parse_julius_output(stdout) == "all group retreat"
    assert parse_julius_output("<search failed>") == ""


def test_command_engine_runs_template(tmp_path: Path) -> None:
    script = tmp_path / "recogniser.py"
    script.write_text(
        "import sys, pathlib\nprint('heard', pathlib.Path(sys.argv[1]).name, sys.argv[2])\n"
    )
    engine = create_engine("command", cmd=f'"{sys.executable}" "{script}" {{audio}} {{language}}')
    assert engine.transcribe(tmp_path / "001.wav", "fr") == "heard 001.wav fr"
