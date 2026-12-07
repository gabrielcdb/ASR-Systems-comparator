"""Command-line interface: ``asr-compare`` / ``python -m asr_comparator``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from asr_comparator import __version__
from asr_comparator.datasets import Dataset, audio_path, load_dataset
from asr_comparator.engines import (
    EngineError,
    create_engine,
    get_engine_class,
    list_engines,
)
from asr_comparator.legacy import load_legacy_results
from asr_comparator.report import to_markdown, write_report
from asr_comparator.runner import run_comparison

log = logging.getLogger("asr_comparator")


def parse_options(pairs: Sequence[str]) -> dict[str, dict[str, str]]:
    """Parse ``ENGINE.KEY=VALUE`` strings into ``{engine: {key: value}}``."""
    options: dict[str, dict[str, str]] = {}
    for pair in pairs:
        target, sep, value = pair.partition("=")
        engine, dot, key = target.partition(".")
        if not sep or not dot or not engine or not key:
            raise argparse.ArgumentTypeError(f"Invalid option {pair!r}, expected ENGINE.KEY=VALUE")
        options.setdefault(engine, {})[key] = value
    return options


def _load_datasets(paths: Sequence[Path], language: str | None) -> list[Dataset]:
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.glob("*.txt")) if path.is_dir() else [path])
    if not files:
        raise SystemExit("No dataset files found.")
    return [load_dataset(f, language) for f in files]


def _default_engines(options: dict[str, dict[str, str]]) -> list[str]:
    names = []
    for info in list_engines():
        cls = get_engine_class(info.name)
        configured = all(options.get(info.name, {}).get(k) for k in cls.required_options)
        if info.available and configured:
            names.append(info.name)
    return names


def cmd_list_engines(_args: argparse.Namespace) -> int:
    for info in list_engines():
        status = "available" if info.available else f"unavailable: {info.reason}"
        print(f"{info.name:16} {info.description}\n{'':16} [{status}]")
    return 0


def cmd_record(args: argparse.Namespace) -> int:  # pragma: no cover - needs a microphone
    from asr_comparator.audio import record_until_enter, write_wav

    for dataset in _load_datasets(args.datasets, args.language):
        print(f"\n=== {dataset.name} ({len(dataset)} sentences) ===")
        for index, sentence in enumerate(dataset.sentences):
            target = audio_path(args.audio_dir, dataset, index)
            if target.exists() and not args.overwrite:
                continue
            print(f"\n[{index + 1}/{len(dataset)}] Read aloud:\n    {sentence}")
            input("  Press Enter to start recording. ")
            write_wav(target, record_until_enter())
            print(f"  Saved {target}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    options = parse_options(args.option)
    names = args.engines or _default_engines(options)
    if not names:
        log.error("No engine available; see `asr-compare list-engines`.")
        return 2
    try:
        engines = [create_engine(name, **options.get(name, {})) for name in names]
    except EngineError as exc:
        log.error("%s", exc)
        return 2
    datasets = _load_datasets(args.datasets, args.language)
    report = run_comparison(engines, datasets, args.audio_dir)
    if not report.results:
        log.error(
            "No recordings found under %s; record them first (asr-compare record).", args.audio_dir
        )
        return 1
    for path in write_report(report, args.output):
        log.info("Wrote %s", path)
    print(to_markdown(report))
    return 0


def cmd_rescore_legacy(args: argparse.Namespace) -> int:
    report = load_legacy_results(args.results)
    title = f"Re-scored legacy results ({args.results.name})"
    if args.output:
        write_report(report, args.output, title)
    print(to_markdown(report, title))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asr-compare",
        description="Compare speech recognition engines on read-aloud sentence datasets.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log every transcript")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list-engines", help="show registered engines and their availability")
    p.set_defaults(func=cmd_list_engines)

    def add_dataset_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "datasets",
            nargs="*",
            type=Path,
            default=[Path("datasets")],
            help="sentence files or folders of *.txt files (default: datasets/)",
        )
        p.add_argument(
            "--audio-dir", type=Path, default=Path("recordings"), help="default: recordings/"
        )
        p.add_argument(
            "--language", help="force a language code (default: from the file name, e.g. _fr)"
        )

    p = sub.add_parser(
        "record", help="read the sentences aloud and record them (needs sounddevice)"
    )
    add_dataset_args(p)
    p.add_argument("--overwrite", action="store_true", help="re-record existing files")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("run", help="transcribe the recordings with each engine and score them")
    add_dataset_args(p)
    p.add_argument(
        "-e",
        "--engine",
        dest="engines",
        action="append",
        help="engine to run (repeatable; default: every available, configured engine)",
    )
    p.add_argument(
        "-o",
        "--option",
        action="append",
        default=[],
        metavar="ENGINE.KEY=VALUE",
        help="engine option, e.g. whisper.model=small (repeatable)",
    )
    p.add_argument("--output", type=Path, default=Path("results"), help="default: results/")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("rescore-legacy", help="re-score a results file from the original script")
    p.add_argument("results", type=Path)
    p.add_argument("--output", type=Path, help="also write report.json / summary.md / summary.csv")
    p.set_defaults(func=cmd_rescore_legacy)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(message)s",
    )
    if args.command == "run":
        try:
            parse_options(args.option)
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
