"""Local Whisper models: ``openai-whisper`` and ``faster-whisper``."""

from __future__ import annotations

from pathlib import Path

from asr_comparator.audio import read_wav_float32
from asr_comparator.engines.base import Engine, register_engine


@register_engine
class WhisperEngine(Engine):
    """Reference ``openai-whisper`` implementation. Options: ``model`` (default ``base``)."""

    name = "whisper"
    description = "openai-whisper running locally (PyTorch)"
    requires = ("whisper",)
    install_hint = "pip install 'asr-systems-comparator[whisper]'"

    def load(self) -> None:
        import whisper

        self._model = whisper.load_model(self.option("model", "base"))

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        if not hasattr(self, "_model"):
            self.load()
        # Passing samples avoids the ffmpeg dependency for 16 kHz mono WAV files.
        samples = read_wav_float32(audio)
        source = samples if samples is not None else str(audio)
        result = self._model.transcribe(source, language=language, fp16=False)
        return str(result["text"]).strip()


@register_engine
class FasterWhisperEngine(Engine):
    """CTranslate2 Whisper.

    Options: ``model`` (``base``), ``device`` (``cpu``; ``cuda`` or ``auto`` for GPU),
    ``compute_type`` (``default``), ``beam_size`` (``5``).
    """

    name = "faster-whisper"
    description = "faster-whisper running locally (CTranslate2)"
    requires = ("faster_whisper",)
    install_hint = "pip install 'asr-systems-comparator[faster-whisper]'"

    def load(self) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.option("model", "base"),
            device=self.option("device", "cpu"),
            compute_type=self.option("compute_type", "default"),
        )

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        if not hasattr(self, "_model"):
            self.load()
        # Decoding 16 kHz WAV ourselves sidesteps PyAV, whose API changes have broken
        # faster-whisper's file loading in the past.
        samples = read_wav_float32(audio)
        segments, _info = self._model.transcribe(
            samples if samples is not None else str(audio),
            language=language,
            beam_size=int(self.option("beam_size", "5")),
        )
        return " ".join(segment.text.strip() for segment in segments).strip()
