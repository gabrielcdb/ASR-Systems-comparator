import pytest

from asr_comparator.metrics import ErrorCounts, cer, char_errors, edit_operations, wer, word_errors


def test_identical_sequences() -> None:
    assert edit_operations("abc", "abc") == ErrorCounts(0, 0, 0, 3)


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        (["a", "b", "c"], ["a", "x", "c"], ErrorCounts(1, 0, 0, 3)),
        (["a", "b", "c"], ["a", "c"], ErrorCounts(0, 1, 0, 3)),
        (["a", "b", "c"], ["a", "b", "x", "c"], ErrorCounts(0, 0, 1, 3)),
        ([], ["a", "b"], ErrorCounts(0, 0, 2, 0)),
        (["a", "b"], [], ErrorCounts(0, 2, 0, 2)),
        ("kitten", "sitting", ErrorCounts(2, 0, 1, 6)),
    ],
)
def test_edit_operations(ref, hyp, expected) -> None:
    assert edit_operations(ref, hyp) == expected


def test_shifted_words_are_not_all_errors() -> None:
    # The original script compared words position by position, so a single missing word
    # at the start made every following word an error. Levenshtein alignment does not.
    ref = "once upon a time there was a village"
    hyp = "upon a time there was a village"
    assert word_errors(ref, hyp) == ErrorCounts(0, 1, 0, 8)
    assert wer(ref, hyp) == pytest.approx(1 / 8)


def test_wer_ignores_case_and_punctuation() -> None:
    assert wer("Once upon a time, Lily.", " once upon a time lily") == 0.0


def test_wer_can_exceed_one() -> None:
    assert wer("yes", "no no no") == pytest.approx(3.0)


def test_wer_without_normalisation() -> None:
    assert wer("Hello world", "hello world", normalise=False) == pytest.approx(0.5)


def test_cer() -> None:
    assert char_errors("abcd", "abxd") == ErrorCounts(1, 0, 0, 4)
    assert cer("abcd", "abxd") == pytest.approx(0.25)
    # Spaces count as characters: "a b" vs "ab" is one deletion out of three.
    assert cer("a b", "ab") == pytest.approx(1 / 3)


def test_empty_reference_rate() -> None:
    assert ErrorCounts().rate == 0.0
    assert ErrorCounts(0, 0, 2, 0).rate == 1.0


def test_error_counts_add() -> None:
    total = ErrorCounts(1, 2, 3, 10) + ErrorCounts(1, 0, 0, 5)
    assert total == ErrorCounts(2, 2, 3, 15)
    assert total.errors == 7
    assert total.rate == pytest.approx(7 / 15)
