from pathlib import Path

import pytest

from asr_comparator.engines import (
    Engine,
    EngineError,
    EngineUnavailableError,
    available_engines,
    create_engine,
    engine_names,
    list_engines,
    register_engine,
    unregister_engine,
)


def test_builtin_engines_registered() -> None:
    assert {"openai", "whisper", "faster-whisper", "julius", "command"} <= set(engine_names())


def test_fake_engine_registration(fake_engine) -> None:
    assert "fake" in available_engines()
    engine = create_engine("fake", fail="x.wav")
    assert isinstance(engine, fake_engine)
    assert engine.options == {"fail": "x.wav"}


def test_unknown_engine() -> None:
    with pytest.raises(EngineError, match="Unknown engine"):
        create_engine("does-not-exist")


def test_missing_dependency_disables_engine() -> None:
    @register_engine
    class Needy(Engine):
        name = "needy"
        requires = ("module_that_does_not_exist_42",)
        install_hint = "pip install nothing"

        def transcribe(self, audio: Path, language: str | None = None) -> str:
            return ""

    try:
        info = {i.name: i for i in list_engines()}["needy"]
        assert not info.available
        assert "module_that_does_not_exist_42" in info.reason
        assert "needy" not in available_engines()
        with pytest.raises(EngineUnavailableError):
            create_engine("needy")
    finally:
        unregister_engine("needy")


def test_required_options() -> None:
    with pytest.raises(EngineError, match="cmd"):
        create_engine("command")
    assert create_engine("command", cmd="echo {audio}").options["cmd"] == "echo {audio}"


def test_openai_needs_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    info = {i.name: i for i in list_engines()}["openai"]
    assert not info.available


def test_register_requires_name() -> None:
    class Nameless(Engine):
        def transcribe(self, audio: Path, language: str | None = None) -> str:
            return ""

    with pytest.raises(ValueError):
        register_engine(Nameless)
