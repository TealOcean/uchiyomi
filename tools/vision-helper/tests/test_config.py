import os
from pathlib import Path
import subprocess
import sys

import pytest

from vhelper.config import Config, load_config, run_dir

KEY = "k" * 32


def env(**overrides):
    base = dict(VISION_ROOT="/nonexistent/vision-root", VISION_LISTEN_HOST="127.0.0.1",
                VISION_LISTEN_PORT="18000", VISION_KEY=KEY)
    base.update(overrides)
    return {name: value for name, value in base.items() if value is not None}


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "", "  "])
def test_wildcard_refused(host):
    with pytest.raises(ValueError):
        load_config(env(VISION_LISTEN_HOST=host))


def test_host_missing_refused():
    with pytest.raises(ValueError):
        load_config(env(VISION_LISTEN_HOST=None))


@pytest.mark.parametrize("key", ["", "k" * 31, None])
def test_key_required(key):
    with pytest.raises(ValueError):
        load_config(env(VISION_KEY=key))


def test_defaults():
    cfg = load_config(env())
    assert isinstance(cfg, Config)
    assert cfg.idle_s == 300
    assert cfg.restart_after_pages == 100
    assert cfg.max_gb == 10.0
    assert cfg.label == "uchiyomi-vision"
    assert cfg.menu_label == "uchiyomi-vision-menu"
    assert cfg.listen_host == "127.0.0.1"
    assert cfg.listen_port == 18000
    assert cfg.key == KEY
    assert cfg.root == Path("/nonexistent/vision-root")
    assert run_dir(cfg) == Path("/nonexistent/vision-root/run")


def test_overrides():
    cfg = load_config(env(VISION_IDLE_S="12.5", VISION_RESTART_AFTER_PAGES="7", VISION_MAX_GB="4",
                          VISION_LABEL="test-vision", VISION_MENU_LABEL="test-vision-menu"))
    assert (cfg.idle_s, cfg.restart_after_pages, cfg.max_gb) == (12.5, 7, 4.0)
    assert (cfg.label, cfg.menu_label) == ("test-vision", "test-vision-menu")


def test_config_is_frozen():
    cfg = load_config(env())
    with pytest.raises(AttributeError):
        cfg.key = "x"


@pytest.mark.parametrize("port", ["0", "65536", "-1", "abc", "", None])
def test_port_range(port):
    with pytest.raises(ValueError):
        load_config(env(VISION_LISTEN_PORT=port))


@pytest.mark.parametrize("name,value", [("VISION_IDLE_S", "0"), ("VISION_IDLE_S", "nan"),
                                        ("VISION_RESTART_AFTER_PAGES", "0"), ("VISION_MAX_GB", "-1"),
                                        ("VISION_MAX_GB", "inf"), ("VISION_LABEL", ""),
                                        ("VISION_LABEL", "bad label/")])
def test_bad_values_refused(name, value):
    with pytest.raises(ValueError):
        load_config(env(**{name: value}))


@pytest.mark.parametrize("root", ["", "relative/root", None])
def test_root_must_be_absolute(root):
    with pytest.raises(ValueError):
        load_config(env(VISION_ROOT=root))


# Every module the front end imports.
FRONT_MODULES = ["vhelper.config", "vhelper.frames", "vhelper.front", "vhelper.pages", "vhelper.lifecycle"]


def test_no_torch_import():
    code = ("import importlib, sys\n"
            f"for name in {FRONT_MODULES!r}: importlib.import_module(name)\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n")
    package_root = str(Path(__file__).resolve().parents[1])
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, child_env.get("PYTHONPATH")]))
    subprocess.run([sys.executable, "-c", code], check=True, env=child_env)
