"""Compare automatic speech recognition (ASR) systems on read-aloud sentence datasets."""

from asr_comparator.metrics import ErrorCounts, cer, edit_operations, wer
from asr_comparator.text import normalize

__all__ = ["ErrorCounts", "cer", "edit_operations", "normalize", "wer"]
__version__ = "1.0.0"
