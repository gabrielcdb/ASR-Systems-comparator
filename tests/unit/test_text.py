import pytest

from asr_comparator.text import normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Once upon a time, in a village.", "once upon a time in a village"),
        ("  multiple   spaces\tand\nnewlines ", "multiple spaces and newlines"),
        ("The villagers didn't know.", "the villagers didn't know"),
        ("Lily's songs", "lily's songs"),
        ("décida d" + chr(0x2019) + "agir", "décida d'agir"),
        ("'quoted' words", "quoted words"),
        ("group four shoot_at orange mothership", "group four shoot at orange mothership"),
        ("grand-mère", "grand mère"),
        ("", ""),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def test_normalize_unicode_composition() -> None:
    assert normalize("été") == "été"


def test_normalize_options() -> None:
    assert normalize("Hello, World!", lowercase=False) == "Hello World"
    assert normalize("Hello,  World!", strip_punctuation=False) == "hello, world!"
