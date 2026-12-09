import os
from pathlib import Path
import subprocess

import pytest

from vhelper import agents


class FakeRun:
    """Records each launchctl argv; answers with the return code the test gives per subcommand."""

    def __init__(self, codes=None):
        self.calls = []
        self.codes = codes or {}

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        return subprocess.CompletedProcess(argv, self.codes.get(argv[1], 0), stdout="", stderr="")

    @property
    def argvs(self):
        return [call[1:] for call in self.calls]


def domain():
    return f"gui/{os.getuid()}"


def test_start_enables_then_bootstraps():
    run = FakeRun()
    agents.start("test-vision", Path("/agents/test-vision.plist"), run=run)
    assert all(call[0] == agents.LAUNCHCTL for call in run.calls)
    assert run.argvs == [["enable", f"{domain()}/test-vision"],
                         ["bootstrap", domain(), "/agents/test-vision.plist"]]


def test_stop_disables_then_boots_out():
    run = FakeRun()
    agents.stop("test-vision", run=run)
    assert all(call[0] == agents.LAUNCHCTL for call in run.calls)
    assert run.argvs == [["disable", f"{domain()}/test-vision"], ["bootout", f"{domain()}/test-vision"]]


def test_loaded_asks_launchctl_print():
    assert agents.loaded("test-vision", run=FakeRun()) is True
    run = FakeRun({"print": 113})
    assert agents.loaded("test-vision", run=run) is False
    assert run.argvs == [["print", f"{domain()}/test-vision"]]


@pytest.mark.parametrize("label", ["", None, " ", "bad label", "a/b", "-flag"])
def test_never_runs_without_a_label(label):
    run = FakeRun()
    with pytest.raises(ValueError):
        agents.start(label, Path("/agents/x.plist"), run=run)
    with pytest.raises(ValueError):
        agents.stop(label, run=run)
    with pytest.raises(ValueError):
        agents.loaded(label, run=run)
    assert run.calls == []


@pytest.mark.parametrize("plist", ["", None])
def test_start_needs_a_plist(plist):
    run = FakeRun()
    with pytest.raises(ValueError):
        agents.start("test-vision", plist, run=run)
    assert run.calls == []


def test_start_already_loaded_is_not_an_error():
    # bootstrap refuses a loaded agent; if print then finds it, Start has done its job.
    run = FakeRun({"bootstrap": 37})
    agents.start("test-vision", Path("/agents/test-vision.plist"), run=run)
    assert run.argvs[-1] == ["print", f"{domain()}/test-vision"]


def test_start_failure_raises():
    run = FakeRun({"bootstrap": 5, "print": 113})
    with pytest.raises(agents.AgentError):
        agents.start("test-vision", Path("/agents/test-vision.plist"), run=run)


def test_stop_not_loaded_is_not_an_error():
    run = FakeRun({"bootout": 3, "print": 113})
    agents.stop("test-vision", run=run)


def test_stop_failure_raises():
    run = FakeRun({"bootout": 5})  # print still finds it loaded.
    with pytest.raises(agents.AgentError):
        agents.stop("test-vision", run=run)


def test_enable_failure_stops_before_bootstrap():
    run = FakeRun({"enable": 1})
    with pytest.raises(agents.AgentError):
        agents.start("test-vision", Path("/agents/test-vision.plist"), run=run)
    assert [argv[0] for argv in run.argvs] == ["enable"]


def test_plist_path():
    assert agents.plist_path("test-vision", home=Path("/home/someone")) == Path(
        "/home/someone/Library/LaunchAgents/test-vision.plist")
