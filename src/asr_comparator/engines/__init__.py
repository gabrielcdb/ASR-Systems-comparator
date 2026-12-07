"""Speech recognition engines. Importing this package registers the built-in engines."""

from asr_comparator.engines import external, openai_api, whisper_local  # noqa: F401
from asr_comparator.engines.base import (
    Engine,
    EngineError,
    EngineInfo,
    EngineUnavailableError,
    available_engines,
    create_engine,
    engine_names,
    get_engine_class,
    list_engines,
    register_engine,
    unregister_engine,
)

__all__ = [
    "Engine",
    "EngineError",
    "EngineInfo",
    "EngineUnavailableError",
    "available_engines",
    "create_engine",
    "engine_names",
    "get_engine_class",
    "list_engines",
    "register_engine",
    "unregister_engine",
]
