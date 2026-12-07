"""Engine interface and registry.

An engine turns one audio file into a transcript. Engines declare the optional Python
modules they need; if one is missing (or another prerequisite such as an API key or an
executable is absent) the engine is reported as unavailable instead of crashing the tool.
"""

from __future__ import annotations

import importlib.util
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, TypeVar


class EngineError(RuntimeError):
    """Raised when an engine cannot be created or fails to transcribe."""


class EngineUnavailableError(EngineError):
    """Raised when creating an engine whose prerequisites are missing."""


class Engine(ABC):
    """Base class for speech recognition engines.

    Subclasses set ``name`` (the registry key), ``description``, ``requires`` (module
    names that must be importable) and ``required_options``, and implement
    :meth:`transcribe`. Options given on the
    command line as ``--option <engine>.<key>=<value>`` arrive in ``self.options``.
    """

    name: ClassVar[str]
    description: ClassVar[str] = ""
    requires: ClassVar[tuple[str, ...]] = ()
    required_options: ClassVar[tuple[str, ...]] = ()
    install_hint: ClassVar[str] = ""

    def __init__(self, **options: str) -> None:
        self.options = options

    @classmethod
    def unavailable_reason(cls) -> str | None:
        """Why the engine cannot run here, or ``None`` if it can."""
        missing = [mod for mod in cls.requires if importlib.util.find_spec(mod) is None]
        if missing:
            hint = f" (install with: {cls.install_hint})" if cls.install_hint else ""
            return f"missing Python package(s): {', '.join(missing)}{hint}"
        return None

    def load(self) -> None:  # noqa: B027 - optional hook
        """Load models / start clients. Not included in latency measurements."""

    @abstractmethod
    def transcribe(self, audio: Path, language: str | None = None) -> str:
        """Return the transcript of ``audio`` (a WAV file)."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""

    def option(self, key: str, default: str) -> str:
        return self.options.get(key, default)


@dataclass(frozen=True)
class EngineInfo:
    name: str
    description: str
    available: bool
    reason: str | None


_E = TypeVar("_E", bound=type[Engine])
_REGISTRY: dict[str, type[Engine]] = {}


def register_engine(cls: _E) -> _E:
    """Class decorator adding an engine to the registry (later registrations replace)."""
    if not getattr(cls, "name", None):
        raise ValueError(f"{cls.__qualname__} must define a non-empty 'name'")
    _REGISTRY[cls.name] = cls
    return cls


def unregister_engine(name: str) -> None:
    _REGISTRY.pop(name, None)


def engine_names() -> list[str]:
    return sorted(_REGISTRY)


def get_engine_class(name: str) -> type[Engine]:
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(engine_names()) or "none"
        raise EngineError(f"Unknown engine {name!r} (known engines: {known})") from None


def list_engines() -> list[EngineInfo]:
    infos = []
    for name in engine_names():
        cls = _REGISTRY[name]
        reason = cls.unavailable_reason()
        infos.append(EngineInfo(name, cls.description, reason is None, reason))
    return infos


def available_engines() -> list[str]:
    return [info.name for info in list_engines() if info.available]


def create_engine(name: str, **options: str) -> Engine:
    cls = get_engine_class(name)
    reason = cls.unavailable_reason()
    if reason is not None:
        raise EngineUnavailableError(f"Engine {name!r} is unavailable: {reason}")
    missing = [key for key in cls.required_options if not options.get(key)]
    if missing:
        flags = " ".join(f"--option {name}.{key}=..." for key in missing)
        raise EngineError(f"Engine {name!r} needs option(s) {', '.join(missing)}: {flags}")
    return cls(**options)
