from pathlib import Path

from asr_comparator.datasets import audio_path, guess_language, load_dataset

DATASETS = Path(__file__).resolve().parents[2] / "datasets"


def test_guess_language() -> None:
    assert guess_language("story_fr") == "fr"
    assert guess_language("story_long_en") == "en"
    assert guess_language("story_en_2") == "en"
    assert guess_language("commands") is None


def test_load_dataset(tmp_path: Path) -> None:
    f = tmp_path / "demo_fr.txt"
    f.write_text("﻿Bonjour.  \r\n\r\nAu revoir.\r\n", encoding="utf-8")
    ds = load_dataset(f)
    assert ds.sentences == ("Bonjour.", "Au revoir.")
    assert ds.language == "fr"
    assert load_dataset(f, "en").language == "en"
    assert audio_path(tmp_path, ds, 0) == tmp_path / "demo_fr" / "001.wav"


def test_bundled_datasets() -> None:
    sizes = {p.stem: len(load_dataset(p)) for p in DATASETS.glob("*.txt")}
    assert sizes == {"commands_en": 50, "story_long_en": 20, "story_short_en": 37, "story_fr": 19}
    assert "Il était une fois" in load_dataset(DATASETS / "story_fr.txt").sentences[0]
