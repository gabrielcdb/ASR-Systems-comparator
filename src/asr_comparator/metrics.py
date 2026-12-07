"""Word and character error rates computed from a Levenshtein alignment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from asr_comparator.text import normalize


@dataclass(frozen=True)
class ErrorCounts:
    """Edit operations needed to turn a reference into a hypothesis."""

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference_length: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        """Error rate ``(S + D + I) / N``; can exceed 1.0 when there are many insertions.

        For an empty reference the rate is 0.0 for an empty hypothesis and 1.0 otherwise.
        """
        if self.reference_length == 0:
            return 0.0 if self.errors == 0 else 1.0
        return self.errors / self.reference_length

    def __add__(self, other: ErrorCounts) -> ErrorCounts:
        return ErrorCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference_length + other.reference_length,
        )


def edit_operations(reference: Sequence[object], hypothesis: Sequence[object]) -> ErrorCounts:
    """Minimum-edit alignment of two sequences, returning S/D/I counts.

    Uses the classic dynamic programme (O(n*m) time, O(m) memory). Ties between
    alignments of equal cost are broken deterministically, preferring a match or
    substitution, then a deletion, then an insertion.
    """
    n, m = len(reference), len(hypothesis)
    # Each cell holds (cost, substitutions, deletions, insertions).
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        ref_item = reference[i - 1]
        for j in range(1, m + 1):
            diag = prev[j - 1]
            if ref_item == hypothesis[j - 1]:
                best = diag
            else:
                best = (diag[0] + 1, diag[1] + 1, diag[2], diag[3])
            up = prev[j]  # deletion of reference[i-1]
            if up[0] + 1 < best[0]:
                best = (up[0] + 1, up[1], up[2] + 1, up[3])
            left = cur[j - 1]  # insertion of hypothesis[j-1]
            if left[0] + 1 < best[0]:
                best = (left[0] + 1, left[1], left[2], left[3] + 1)
            cur.append(best)
        prev = cur
    _, subs, dels, ins = prev[m]
    return ErrorCounts(subs, dels, ins, n)


def word_errors(reference: str, hypothesis: str, *, normalise: bool = True) -> ErrorCounts:
    if normalise:
        reference, hypothesis = normalize(reference), normalize(hypothesis)
    return edit_operations(reference.split(), hypothesis.split())


def char_errors(reference: str, hypothesis: str, *, normalise: bool = True) -> ErrorCounts:
    """Character-level errors; spaces between words count as characters."""
    if normalise:
        reference, hypothesis = normalize(reference), normalize(hypothesis)
    else:
        reference, hypothesis = " ".join(reference.split()), " ".join(hypothesis.split())
    return edit_operations(reference, hypothesis)


def wer(reference: str, hypothesis: str, *, normalise: bool = True) -> float:
    """Word error rate of ``hypothesis`` against ``reference``."""
    return word_errors(reference, hypothesis, normalise=normalise).rate


def cer(reference: str, hypothesis: str, *, normalise: bool = True) -> float:
    """Character error rate of ``hypothesis`` against ``reference``."""
    return char_errors(reference, hypothesis, normalise=normalise).rate
