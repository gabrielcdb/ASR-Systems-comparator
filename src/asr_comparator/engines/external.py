"""Engines that call external programs: Julius and any command-line recogniser."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from asr_comparator.engines.base import Engine, EngineError, register_engine

_JULIUS_SENTENCE = re.compile(r"^sentence1:\s*(.*)$", re.MULTILINE)
_SILENCE_TOKEN = re.compile(r"^<[^>]*>$")


def _split_args(args: str) -> list[str]:
    """Split a command line; on Windows backslashes are kept and quotes removed."""
    if os.name != "nt":
        return shlex.split(args)
    tokens = shlex.split(args, posix=False)
    return [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in tokens]


def _run(command: list[str], timeout: float) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EngineError(f"Failed to run {command[0]!r}: {exc}") from exc
    if completed.returncode != 0:
        raise EngineError(
            f"{command[0]!r} exited with code {completed.returncode}: {completed.stderr.strip()}"
        )
    return completed.stdout


def parse_julius_output(stdout: str) -> str:
    """Extract the best hypothesis from Julius output, dropping ``<s>``/``</s>`` tokens."""
    match = _JULIUS_SENTENCE.search(stdout)
    if not match:
        return ""
    return " ".join(tok for tok in match.group(1).split() if not _SILENCE_TOKEN.match(tok))


@register_engine
class JuliusEngine(Engine):
    """Julius large-vocabulary / grammar-based recogniser, run on a WAV file.

    Options: ``bin`` (path to the executable; default ``$JULIUS_BIN`` or ``julius`` on
    PATH), ``args`` (model arguments, e.g. ``-C main.jconf`` or
    ``-h hmmdefs -hlist tiedlist -gram mygrammar``), ``timeout`` (seconds, default 120).
    The model is reloaded for every file, so latency includes start-up time.
    """

    name = "julius"
    description = "Julius recogniser (grammar or dictation model, local executable)"
    required_options = ("args",)

    @classmethod
    def _executable(cls, configured: str | None = None) -> str | None:
        candidate = configured or os.environ.get("JULIUS_BIN") or "julius"
        return shutil.which(candidate)

    @classmethod
    def unavailable_reason(cls) -> str | None:
        if cls._executable() is None:
            return "Julius executable not found (put it on PATH or set JULIUS_BIN)"
        return None

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        executable = self._executable(self.options.get("bin"))
        if executable is None:
            raise EngineError("Julius executable not found")
        with tempfile.TemporaryDirectory() as tmp:
            filelist = Path(tmp) / "files.txt"
            filelist.write_text(f"{audio.resolve()}\n", encoding="utf-8")
            command = [
                executable,
                *_split_args(self.options["args"]),
                "-input",
                "rawfile",
                "-filelist",
                str(filelist),
                "-nostrip",
            ]
            stdout = _run(command, float(self.option("timeout", "120")))
        return parse_julius_output(stdout)


@register_engine
class CommandEngine(Engine):
    """Any recogniser exposed as a command that prints the transcript on stdout.

    Option ``cmd`` is a command template where ``{audio}`` is replaced by the WAV path and
    ``{language}`` by the dataset language (empty if unknown), e.g.
    ``--option "command.cmd=python my_recogniser.py {audio}"``. Option ``timeout``
    (seconds, default 120).
    """

    name = "command"
    description = "Generic external command printing a transcript (custom recognisers)"
    required_options = ("cmd",)

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        template = self.options["cmd"]
        command = [
            token.replace("{audio}", str(audio)).replace("{language}", language or "")
            for token in _split_args(template)
        ]
        return _run(command, float(self.option("timeout", "120"))).strip()
