"""Menu bar app: shows the helper's state and offers Start, Stop and Unload models now.

    python -m vhelper.menu [--root ROOT]      # ROOT defaults to $VISION_ROOT; settings from ROOT/helper.env

States: Started (model worker running), Idle (front end up, no worker, or no answer yet), Not Started (the front
end's login agent is not loaded). Start and Stop drive the front end's login agent (`agents.start` / `agents.stop`);
Unload models now sends `unload` on the control socket and the front end stays up.

Everything above `main()` is plain Python and is what the tests cover. PyObjC is imported only inside `main()`, so
importing this module loads neither `objc` nor Torch.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
import os
from pathlib import Path
import threading
from typing import Literal

from . import agents
from .config import run_dir

log = logging.getLogger("vhelper.menu")

State = Literal["Started", "Idle", "Not Started"]
STARTED: State = "Started"
IDLE: State = "Idle"
NOT_STARTED: State = "Not Started"

POLL_S = 5
STATUS_TIMEOUT_S = 2.0  # Under POLL_S, so a slow answer never stacks polls.
UNLOAD_TIMEOUT_S = 120.0  # Unload waits for pages in step 1 or 2; it runs off the main thread.
CONTROL_SOCKET = "control.sock"

# SF Symbols names, one per state; drawn as template images so they follow the menu bar's appearance.
ICONS: dict[str, str] = {
    STARTED: "character.bubble.fill.ja",
    IDLE: "character.bubble.ja",
    NOT_STARTED: "bubble.left",
}

START, STOP, UNLOAD, QUIT = "Start", "Stop", "Unload models now", "Quit Uchi-Translate"


def state(loaded: bool, status: Mapping | None) -> State:
    """Not loaded -> Not Started; loaded and the front end says `started` -> Started; anything else -> Idle."""
    if not loaded:
        return NOT_STARTED
    if isinstance(status, Mapping) and status.get("state") == "started":
        return STARTED
    return IDLE


def items(current: State) -> list[tuple[str, bool]]:
    """The menu's rows as (title, enabled), in order; separators are the app's business."""
    running = current != NOT_STARTED
    return [
        (f"Status: {current}", False),
        (START, not running),
        (STOP, running),
        (UNLOAD, current == STARTED),
        (QUIT, True),
    ]


def _control_call(path, op, timeout):
    from .front import control_call  # Late: the front end pulls in Pillow and the kit's socket guards.

    return control_call(path, op, timeout=timeout)


def poll(label: str, control: Path, *, loaded: Callable[[str], bool] = agents.loaded,
         call: Callable = _control_call) -> State:
    """One status check: launchd first, then the control socket only if the agent is loaded."""
    if not loaded(label):
        return NOT_STARTED
    try:
        status = call(control, "status", timeout=STATUS_TIMEOUT_S)
    except (OSError, ValueError):  # Not listening yet, busy, closed or garbled: the front end is up, so Idle.
        status = None
    return state(True, status)


def unload(control: Path, *, call: Callable = _control_call) -> dict:
    return call(control, "unload", timeout=UNLOAD_TIMEOUT_S)


def main(argv=None):  # pragma: no cover - drives AppKit; the functions above carry the logic.
    import argparse

    parser = argparse.ArgumentParser(description="vision-helper menu bar app")
    parser.add_argument("--root", type=Path, default=os.environ.get("VISION_ROOT"))
    args = parser.parse_args(argv)
    if args.root is None:
        parser.error("--root or VISION_ROOT is required")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from .front import config_from_root

    cfg = config_from_root(args.root, os.environ)
    label = cfg.label
    plist = agents.plist_path(label)
    control = run_dir(cfg) / CONTROL_SOCKET

    from AppKit import (NSApplication, NSApplicationActivationPolicyAccessory, NSImage, NSMenu, NSMenuItem,
                        NSStatusBar, NSVariableStatusItemLength)
    from Foundation import NSObject, NSTimer
    from PyObjCTools import AppHelper

    # One background job at a time: launchctl and the control socket never run on the main thread.
    job = threading.Lock()

    def in_background(controller, work, wait):
        def body():
            if not job.acquire(blocking=wait):
                return
            try:
                try:
                    work()
                except Exception:  # A failed action is logged; the next poll shows the real state.
                    log.exception("menu action failed")
                current = poll(label, control)
            except Exception:
                log.exception("status poll failed")
                return
            finally:
                job.release()
            controller.performSelectorOnMainThread_withObject_waitUntilDone_("apply:", current, False)

        threading.Thread(target=body, daemon=True).start()

    class MenuController(NSObject):
        def tick_(self, timer):
            in_background(self, lambda: None, wait=False)

        def start_(self, sender):
            in_background(self, lambda: agents.start(label, plist), wait=True)

        def stop_(self, sender):
            in_background(self, lambda: agents.stop(label), wait=True)

        def unload_(self, sender):
            in_background(self, lambda: unload(control), wait=True)

        def quit_(self, sender):
            NSApplication.sharedApplication().terminate_(sender)

        def apply_(self, current):
            current = str(current)
            image = NSImage.imageWithSystemSymbolName_accessibilityDescription_(
                ICONS[current], f"Uchi-Translate {current}")
            button = self.status_item.button()
            if image is not None:
                image.setTemplate_(True)
                button.setImage_(image)
                button.setTitle_("")
            else:
                button.setTitle_(current)
            for (title, enabled), row in zip(items(current), self.rows):
                row.setTitle_(title)
                row.setEnabled_(enabled)

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)
    controller = MenuController.alloc().init()
    controller.status_item = NSStatusBar.systemStatusBar().statusItemWithLength_(NSVariableStatusItemLength)
    controller.status_item.button().setTitle_("Vision")

    menu = NSMenu.alloc().init()
    menu.setAutoenablesItems_(False)
    actions = {START: "start:", STOP: "stop:", UNLOAD: "unload:", QUIT: "quit:"}
    controller.rows = []
    for index, (title, _) in enumerate(items(NOT_STARTED)):
        row = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, actions.get(title), "")
        row.setTarget_(controller)
        row.setEnabled_(title == QUIT)  # Nothing to press until the first poll answers.
        if index in (1, 4):  # Separators before Start and before Quit Uchi-Translate, as in the design.
            menu.addItem_(NSMenuItem.separatorItem())
        menu.addItem_(row)
        controller.rows.append(row)
    controller.rows[0].setTitle_("Status: checking")
    controller.status_item.setMenu_(menu)

    NSTimer.scheduledTimerWithTimeInterval_target_selector_userInfo_repeats_(POLL_S, controller, "tick:", None, True)
    controller.tick_(None)
    AppHelper.runEventLoop()


if __name__ == "__main__":
    main()
