"""Import results files written by the original ``Testeur.py`` script.

The original tool ran three recognisers live from the microphone and stored, for every
sentence, the expected text and one transcript per recogniser. Its error rates were based
on a position-by-position word comparison, so this module re-scores the transcripts with
proper Levenshtein-based WER/CER. No latency was recorded.
"""

from __future__ import annotations

import json
from pathlib import Path

from asr_comparator.results import Report, UtteranceResult

#: Function names used by Testeur.py -> descriptive engine names.
LEGACY_ENGINES = {
    "run_grammar": "julius-grammar",
    "run_lee": "lee-ueno",
    "run_whisper": "openai-whisper-api",
}

#: Sentence files used by Testeur.py -> dataset names in ``datasets/``.
LEGACY_DATASETS = {
    "Phrases Grammaire.txt": "commands_en",
    "Phrases histoire eng1.txt": "story_long_en",
    "Phrases histoire eng2.txt": "story_short_en",
    "Phrases histoire fr.txt": "story_fr",
}


def load_legacy_results(path: Path) -> Report:
    data = json.loads(path.read_text(encoding="utf-8"))
    report = Report()
    report.metadata["source"] = path.name
    report.metadata["note"] = "Re-scored legacy results; latency was not recorded."
    for file_entry in data:
        dataset = LEGACY_DATASETS.get(file_entry["filename"], Path(file_entry["filename"]).stem)
        engines = (
            [LEGACY_ENGINES.get(name, name) for name in file_entry["results"][0]["error_metrics"]]
            if file_entry["results"]
            else []
        )
        for index, entry in enumerate(file_entry["results"]):
            for engine, hypothesis in zip(engines, entry["obtained"], strict=True):
                report.add(
                    UtteranceResult.score(engine, dataset, index, entry["expected"], hypothesis)
                )
    return report
