"""Never execute model repository source during unit tests."""
import importlib.util
from pathlib import Path
import sys

import pytest

_NAMES = {"infer.py", "configuration_hayai.py", "modeling_hayai.py", "processing_hayai.py"}
_FAKES = set()
_original_spec = importlib.util.spec_from_file_location


def _check(path):
    path = Path(path).resolve()
    if path.name in _NAMES and path not in _FAKES:
        raise AssertionError("tests must not import real reader model source")


def _guard(name, location, *args, **kwargs):
    _check(location)
    return _original_spec(name, location, *args, **kwargs)


def pytest_sessionstart(session):
    importlib.util.spec_from_file_location = _guard


def pytest_sessionfinish(session, exitstatus):
    try:
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if path:
                _check(path)
    finally:
        importlib.util.spec_from_file_location = _original_spec


@pytest.fixture(autouse=True)
def no_live_llm(monkeypatch):
    for name in ("BENCH_LLM_URL", "BENCH_LLM_KEY", "BENCH_LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_model_source(tmp_path):
    def write(name, content):
        path = tmp_path / "fake-reader-source" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        _FAKES.add(path.resolve())
        return path
    return write


@pytest.fixture
def no_process_starts(monkeypatch):
    """The only allowed launch is an explicit fake injected into HelperClient."""
    import os
    import subprocess
    def forbidden(*args, **kwargs):
        pytest.fail('unexpected process start')
    monkeypatch.setattr(subprocess, 'Popen', forbidden)
    monkeypatch.setattr(subprocess, 'run', forbidden)
    monkeypatch.setattr(os, 'system', forbidden)
    for name in dir(os):
        if name.startswith(('spawn', 'posix_spawn', 'exec')):
            monkeypatch.setattr(os, name, forbidden)
