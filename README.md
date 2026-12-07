# ASR Systems Comparator

[![CI](https://github.com/gabrielcdb/ASR-Systems-comparator/actions/workflows/ci.yml/badge.svg)](https://github.com/gabrielcdb/ASR-Systems-comparator/actions/workflows/ci.yml)

Benchmark automatic speech recognition (ASR) engines on the same read-aloud sentences and
compare them with proper metrics: **word error rate (WER)**, **character error rate (CER)**,
substitution/deletion/insertion counts, **latency** and **real-time factor**.

The project started as a script used to compare three recognisers for a voice-controlled
game: a grammar-constrained [Julius](https://github.com/julius-speech/julius) model (fleet
commands such as *"group three attack orange mothership"*), a dictation model from Akinobu Lee's
speech-recognition lab (Nagoya Institute of Technology, not publicly available) and the
OpenAI Whisper API. It is now a small, tested package with pluggable engines.

## Features

- **Pluggable engines** behind a tiny `Engine` interface and a registry. Built-in engines:

  | Engine | What it runs | Extra to install |
  |---|---|---|
  | `openai` | OpenAI transcription API (`whisper-1`, `gpt-4o-transcribe`, ...) | `.[openai]` + `OPENAI_API_KEY` |
  | `whisper` | [openai-whisper](https://github.com/openai/whisper) locally | `.[whisper]` |
  | `faster-whisper` | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) locally | `.[faster-whisper]` |
  | `julius` | Julius executable with any grammar / dictation model | Julius on `PATH` or `JULIUS_BIN` |
  | `command` | Any recogniser exposed as a command printing the transcript | - |

  An engine whose dependency, executable or API key is missing is simply reported as
  unavailable; the others still run.
- **Correct metrics**: Levenshtein alignment (implemented in pure Python, no dependency)
  after text normalisation (Unicode NFC, lower-case, punctuation removed, apostrophes inside
  words kept). WER/CER are corpus-level, i.e. total errors / total reference length.
- **Latency**: wall-clock time per utterance (model loading excluded) and real-time factor.
- **Reports**: full `report.json` (every transcript and its error counts), `summary.md` and
  `summary.csv` tables per dataset and overall.
- **Recording helper**: prompts you to read each sentence and saves 16 kHz mono WAV files.
- **No runtime dependency** for the core; engines pull in their own packages.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/gabrielcdb/ASR-Systems-comparator.git
cd ASR-Systems-comparator
pip install -e .                      # core + CLI
pip install -e ".[faster-whisper,openai,record]"   # pick the engines you want
```

## Usage

```bash
asr-compare list-engines              # which engines can run on this machine

# 1. Record yourself reading the sentences (needs the "record" extra and a microphone).
asr-compare record datasets/story_short_en.txt --audio-dir recordings

# 2. Transcribe the recordings with several engines and score them.
asr-compare run datasets/story_short_en.txt --audio-dir recordings \
    -e faster-whisper -o faster-whisper.model=small \
    -e openai -o openai.model=whisper-1 \
    --output results
```

`run` prints the summary table and writes `results/report.json`, `results/summary.md` and
`results/summary.csv`. Every command also works as `python -m asr_comparator ...`.

Recordings are looked up as `<audio-dir>/<dataset name>/<NNN>.wav` (1-based, e.g.
`recordings/story_fr/001.wav`), so you can also produce them with any other tool. Sentences
without a recording are skipped.

### Engine options

Options are passed as `-o ENGINE.KEY=VALUE` (repeatable):

| Engine | Options (default) |
|---|---|
| `openai` | `model` (`whisper-1`) |
| `whisper` | `model` (`base`) |
| `faster-whisper` | `model` (`base`), `device` (`cpu`; `cuda`/`auto` for GPU), `compute_type` (`default`), `beam_size` (`5`) |
| `julius` | `args` (required, e.g. `-C main.jconf` or `-h hmmdefs -hlist tiedlist -gram mygrammar`), `bin`, `timeout` (`120`) |
| `command` | `cmd` (required, with `{audio}` and `{language}` placeholders), `timeout` (`120`) |

Example for a custom recogniser script:

```bash
asr-compare run -e command -o "command.cmd=python my_recogniser.py {audio} --lang {language}"
```

Without `-e`, every available engine whose required options are given is used.

### Datasets

`datasets/` holds the sentence sets used in the original experiment, one sentence per line
(UTF-8). The language passed to the engines comes from the file name suffix (`_en`, `_fr`)
or `--language`.

| File | Content |
|---|---|
| `commands_en.txt` | 50 fleet commands from the game grammar (*"all group apply arrow formation"*) |
| `story_long_en.txt` | A short story in 20 long sentences |
| `story_short_en.txt` | The same story rewritten in 37 short sentences |
| `story_fr.txt` | The story translated into French (19 sentences) |

## Example results

[`examples/legacy_results.json`](examples/legacy_results.json) contains the raw transcripts
recorded with the original script (one speaker, live microphone). Its error rates were
computed by comparing words position by position, which turns one missing word into a cascade
of errors, so the `rescore-legacy` command recomputes them properly:

```bash
asr-compare rescore-legacy examples/legacy_results.json --output examples/legacy_rescored
```

Overall result ([full table](examples/legacy_rescored/summary.md)):

| Engine | Commands (EN) WER | Story (EN, long) WER | Story (EN, short) WER | Story (FR) WER | All WER | All CER |
|---|---:|---:|---:|---:|---:|---:|
| julius-grammar | **16.5 %** | 100.0 % | 103.2 % | 100.0 % | 81.8 % | 67.7 % |
| lee-ueno (Lee lab dictation model) | 45.1 % | 13.6 % | 12.4 % | 97.8 % | 43.9 % | 25.6 % |
| openai-whisper-api | 41.2 % | **10.3 %** | **8.2 %** | **39.0 %** | **24.8 %** | **11.6 %** |

As expected, the grammar-constrained recogniser is by far the best on the in-grammar commands
and useless on free speech, while Whisper is the best general-purpose system. The custom
dictation model is competitive in English but does not handle French. No latency was measured in that run.

## Project structure

```
src/asr_comparator/
  cli.py          argparse CLI (list-engines, record, run, rescore-legacy)
  text.py         text normalisation
  metrics.py      Levenshtein alignment, WER, CER
  datasets.py     sentence files and recording layout
  audio.py        WAV helpers, optional microphone recording
  runner.py       runs engines over datasets, measures latency
  results.py      result model and corpus-level aggregation
  report.py       JSON / Markdown / CSV writers
  legacy.py       importer for results of the original script
  engines/
    base.py       Engine interface + registry
    openai_api.py, whisper_local.py, external.py   built-in engines
datasets/         sentence sets
examples/         legacy results and their re-scored summary
tests/unit/       metrics, normalisation, registry, engines, datasets, aggregation
tests/integration/ full CLI run with a fake engine on generated WAV files
```

### Adding an engine

```python
from pathlib import Path
from asr_comparator.engines import Engine, register_engine


@register_engine
class MyEngine(Engine):
    name = "my-engine"
    description = "My recogniser"
    requires = ("my_asr_package",)  # engine is disabled if not importable

    def load(self) -> None:  # optional, excluded from latency
        import my_asr_package

        self.model = my_asr_package.load(self.option("model", "default"))

    def transcribe(self, audio: Path, language: str | None = None) -> str:
        return self.model.recognize(str(audio), language=language)
```

Import the module before calling the CLI (e.g. from a small wrapper script calling
`asr_comparator.cli.main()`).

## Testing

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The default test suite needs no microphone, network or model: the integration tests generate
WAV files and use a fake engine. Tests that need real hardware or services must be marked
`@pytest.mark.hardware` (deselected by default; run them with `pytest -m hardware`).

## License

[MIT](LICENSE)
