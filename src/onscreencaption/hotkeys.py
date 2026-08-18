"""System-wide hotkeys via RegisterHotKey.

The overlay window is deliberately WS_EX_NOACTIVATE, so it can never receive a
key press - the shortcuts have to be registered globally. RegisterHotKey with a
NULL window posts WM_HOTKEY to the *calling thread's* queue, so this runs its
own thread with its own message loop and hands events back through a callback.
"""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from typing import Callable

from .log import get

log = get("hotkeys")

_user32 = ctypes.WinDLL("user32", use_last_error=True)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012

_MODS = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "alt": MOD_ALT, "shift": MOD_SHIFT,
    "win": MOD_WIN, "super": MOD_WIN,
}

# Virtual-key codes for the keys worth binding.
_KEYS: dict[str, int] = {
    "space": 0x20, "enter": 0x0D, "return": 0x0D, "esc": 0x1B, "escape": 0x1B,
    "tab": 0x09, "backspace": 0x08, "up": 0x26, "down": 0x28,
    "left": 0x25, "right": 0x27, "insert": 0x2D, "delete": 0x2E,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    # OEM punctuation, so font-size shortcuts can use the familiar +/- keys.
    "=": 0xBB, "plus": 0xBB, "-": 0xBD, "minus": 0xBD,
    "numplus": 0x6B, "numminus": 0x6D,
    ",": 0xBC, ".": 0xBE, "[": 0xDB, "]": 0xDD,
    **{f"f{i}": 0x6F + i for i in range(1, 25)},
    **{ch: ord(ch.upper()) for ch in "abcdefghijklmnopqrstuvwxyz"},
    **{d: ord(d) for d in "0123456789"},
}


def parse(spec: str) -> tuple[int, int]:
    """'ctrl+alt+c' -> (modifiers, virtual-key code)."""
    parts = [p.strip().lower() for p in spec.split("+") if p.strip()]
    if not parts:
        raise ValueError(f"empty hotkey: {spec!r}")
    mods = MOD_NOREPEAT
    for part in parts[:-1]:
        if part not in _MODS:
            raise ValueError(f"unknown modifier {part!r} in {spec!r}")
        mods |= _MODS[part]
    key = parts[-1]
    if key not in _KEYS:
        raise ValueError(f"unknown key {key!r} in {spec!r}")
    return mods, _KEYS[key]


class HotkeyListener:
    def __init__(self, bindings: dict[str, Callable[[], None]]):
        """`bindings` maps a spec like 'ctrl+alt+c' to a zero-arg callback.

        Callbacks run on the listener thread, so they should only enqueue work.
        """
        self.bindings = bindings
        self._thread: threading.Thread | None = None
        self._tid = 0
        self._ready = threading.Event()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="onscreencaption-hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    def stop(self) -> None:
        if self._tid:
            _user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
        handlers: dict[int, Callable[[], None]] = {}

        for hk_id, (spec, callback) in enumerate(self.bindings.items(), start=1):
            try:
                mods, vk = parse(spec)
            except ValueError as exc:
                log.warning("%s", exc)
                continue
            if _user32.RegisterHotKey(None, hk_id, mods, vk):
                handlers[hk_id] = callback
                log.info("bound %s", spec)
            else:
                log.warning(
                    "could not bind %s (error %d) - another app probably owns it",
                    spec, ctypes.get_last_error(),
                )
        self._ready.set()

        msg = wintypes.MSG()
        while True:
            got = _user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if got in (0, -1):
                break
            if msg.message == WM_HOTKEY:
                handler = handlers.get(int(msg.wParam))
                if handler:
                    try:
                        handler()
                    except Exception:
                        log.exception("hotkey handler raised")

        for hk_id in handlers:
            _user32.UnregisterHotKey(None, hk_id)
