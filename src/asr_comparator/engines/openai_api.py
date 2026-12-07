"""OpenAI hosted transcription API (``whisper-1``, ``gpt-4o-transcribe``, ...)."""

from __future__ import annotations

import os
from pathlib import Path

from asr_comparator.engines.base import Engine, register_engine


@register_engine
class OpenAIEngine(Engine):
    """Options: ``model`` (default ``whisper-1``). Needs ``OPENAI_API_KEY`` in the environment."""

    name = "openai"
    description = "OpenAI transcription API (cloud)"
    requires = ("openai",)
    install_hint = "pip install 'asr-systems-comparator[openai]'"

    @classmethod
    def unavailable_reason(cls) -> str | None:
        reason = super().unavailable_reason()
        if reason is None and not os.environ.get("OPENAI_API_KEY"):
            reason = "OPENAI_API_KEY environment variable is not set"
        return reason

    def load(self) -> None:
        from openai import OpenAI

        self._client = OpenAI()

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        if not hasattr(self, "_client"):
            self.load()
        kwargs = {"language": language} if language else {}
        with audio.open("rb") as fh:
            result = self._client.audio.transcriptions.create(
                model=self.option("model", "whisper-1"), file=fh, **kwargs
            )
        return result.text.strip()
