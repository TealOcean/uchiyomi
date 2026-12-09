import os
from pathlib import Path
import subprocess
import sys

import pytest

from vhelper import menu

STARTED, IDLE, NOT_STARTED = "Started", "Idle", "Not Started"


def test_state_not_loaded():
    assert menu.state(False, None) == NOT_STARTED
    assert menu.state(False, {"state": "started"}) == NOT_STARTED


def test_state_started():
    assert menu.state(True, {"state": "started", "pages_served": 3, "footprint_gb": 4.2}) == STARTED


@pytest.mark.parametrize("status", [{"state": "idle"}, None, {}, {"error": "unknown op"}, {"state": "odd"}])
def test_state_idle(status):
    assert menu.state(True, status) == IDLE


def enabled(state):
    return dict(menu.items(state))


def test_items_titles_in_order():
    assert [title for title, _ in menu.items(IDLE)] == [
        "Status: Idle", "Start", "Stop", "Unload models now", "Quit Uchi-Translate"]
    assert menu.items(NOT_STARTED)[0][0] == "Status: Not Started"


def test_items_not_started():
    items = enabled(NOT_STARTED)
    assert items["Start"] is True
    assert items["Stop"] is False
    assert items["Unload models now"] is False
    assert items["Quit Uchi-Translate"] is True


def test_items_idle():
    items = enabled(IDLE)
    assert items["Start"] is False
    assert items["Stop"] is True
    assert items["Unload models now"] is False


def test_items_started():
    items = enabled(STARTED)
    assert items["Start"] is False
    assert items["Stop"] is True
    assert items["Unload models now"] is True


def test_status_line_is_never_clickable():
    for state in (STARTED, IDLE, NOT_STARTED):
        assert menu.items(state)[0][1] is False


def test_icon_for_each_state():
    assert set(menu.ICONS) == {STARTED, IDLE, NOT_STARTED}
    assert len(set(menu.ICONS.values())) == 3


def test_poll_not_loaded_skips_the_socket():
    calls = []
    result = menu.poll("test-vision", Path("/run/control.sock"), loaded=lambda label: False,
                       call=lambda *args, **kwargs: calls.append(args))
    assert result == NOT_STARTED
    assert calls == []


def test_poll_reads_status():
    seen = []

    def call(path, op, timeout):
        seen.append((path, op))
        assert timeout <= menu.POLL_S
        return {"state": "started"}

    assert menu.poll("test-vision", Path("/run/control.sock"), loaded=lambda label: True, call=call) == STARTED
    assert seen == [(Path("/run/control.sock"), "status")]


@pytest.mark.parametrize("error", [FileNotFoundError(), ConnectionRefusedError(), TimeoutError(),
                                   ConnectionError("closed"), ValueError("bad json")])
def test_poll_no_answer_yet_is_idle(error):
    def call(path, op, timeout):
        raise error

    assert menu.poll("test-vision", Path("/run/control.sock"), loaded=lambda label: True, call=call) == IDLE


def test_unload_sends_unload():
    seen = []
    menu.unload(Path("/run/control.sock"), call=lambda path, op, timeout: seen.append((path, op)) or {"ok": True})
    assert seen == [(Path("/run/control.sock"), "unload")]


def test_poll_interval():
    assert menu.POLL_S == 5


def test_import_loads_no_objc_and_no_torch():
    code = ("import sys, vhelper.menu\n"
            "bad = sorted(n for n in sys.modules if n.split('.')[0] in "
            "{'objc', 'AppKit', 'Foundation', 'PyObjCTools', 'torch'})\n"
            "assert not bad, bad\n")
    package_root = str(Path(__file__).resolve().parents[1])
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, child_env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, "-c", code], check=True, env=child_env)
