"""The caption window: borderless, always-on-top, click-through.

Tk rather than a GUI toolkit with a dependency, because it ships with CPython
and therefore works on any ARM64 Python without a wheel hunt. The window itself
is made transparent and non-interactive through three Win32 extended styles:

* ``WS_EX_LAYERED``     - required before a colour key or alpha will apply
* ``WS_EX_TRANSPARENT`` - mouse input passes straight through to whatever is
  underneath, so captions never steal a click from the video you are watching
* ``WS_EX_NOACTIVATE`` + ``WS_EX_TOOLWINDOW`` - never takes focus, never shows
  up in Alt-Tab or the taskbar
"""

from __future__ import annotations

import ctypes
import time
import tkinter as tk
import tkinter.font as tkfont
from ctypes import wintypes
from dataclasses import dataclass, field

from .config import OverlayConfig
from .log import get

log = get("overlay")

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOOLWINDOW = 0x00000080
GA_ROOT = 2

#: Colour-keyed away to nothing. Deliberately not pure black so black text and
#: black outlines stay visible.
CHROMA = "#04010A"

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.GetWindowLongPtrW.restype = ctypes.c_longlong
_user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.SetWindowLongPtrW.restype = ctypes.c_longlong
_user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_longlong]
_user32.GetAncestor.restype = wintypes.HWND
_user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
_user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
_user32.SetLayeredWindowAttributes.argtypes = [
    wintypes.HWND, wintypes.COLORREF, ctypes.c_ubyte, wintypes.DWORD
]

LWA_COLORKEY = 0x1
LWA_ALPHA = 0x2


def _colorref(hex_color: str) -> int:
    """'#RRGGBB' -> Win32 COLORREF, which is 0x00BBGGRR (byte order reversed)."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b << 16) | (g << 8) | r


def _screen_dpi(root) -> int:
    """Effective DPI of the display the window is on. 96 == 100% scaling."""
    try:
        dpi = _user32.GetDpiForWindow(root.winfo_id())
        if dpi:
            return int(dpi)
    except (AttributeError, OSError):
        pass
    try:
        gdi32 = ctypes.windll.gdi32
        dc = _user32.GetDC(None)
        try:
            LOGPIXELSX = 88
            return int(gdi32.GetDeviceCaps(dc, LOGPIXELSX)) or 96
        finally:
            _user32.ReleaseDC(None, dc)
    except (AttributeError, OSError):
        return 96


def enable_dpi_awareness() -> None:
    """Opt into real pixel coordinates. Must run before any window exists.

    Without this the process is DPI-virtualised: on a 150%-scaled display Tk
    reports a 2560x1440 screen and happily accepts a window at y=1256, but
    Windows multiplies that by 1.5 on the way to the glass, putting the caption
    band at y~1884 on a screen that is 1440 pixels tall. The captions render
    perfectly and are simply never on screen. Nothing else in the overlay can
    compensate for it, because Tk's own geometry queries are virtualised too.
    """
    user32 = ctypes.windll.user32
    # PER_MONITOR_AWARE_V2 - correct behaviour when dragged between monitors of
    # different scaling, which a caption bar absolutely will be.
    try:
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:  # Windows 8.1+
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass
    try:  # Vista+, system-DPI only
        user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        log.warning("could not enable DPI awareness; captions may be mispositioned")


@dataclass
class Caption:
    seg_id: int
    text: str
    final: bool = False
    refined: bool = False
    #: Rendered on its own line under `text`; empty until (or unless) a
    #: translation arrives for this segment.
    translation: str = ""
    updated: float = field(default_factory=time.monotonic)


class CaptionOverlay:
    """Owns the Tk main loop. Every public method is safe to call from it only;
    the pipeline talks to this class through `apply()` on the Tk thread."""

    def __init__(self, cfg: OverlayConfig, on_close=None):
        self.cfg = cfg
        self.on_close = on_close
        self.visible = True
        self._captions: list[Caption] = []
        self._status = ""
        self._status_until = 0.0

        enable_dpi_awareness()
        self.root = tk.Tk()
        self.root.withdraw()
        self.root.title("onscreencaption")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", max(0.05, min(1.0, cfg.opacity)))
        self.root.configure(bg=CHROMA)
        try:
            self.root.attributes("-transparentcolor", CHROMA)
        except tk.TclError:  # pragma: no cover - non-Windows Tk
            log.warning("transparent overlay unsupported on this Tk build")

        self.screen_w = self.root.winfo_screenwidth()
        self.screen_h = self.root.winfo_screenheight()
        self.width = int(self.screen_w * cfg.width_frac)

        # Now that coordinates are real pixels, tell Tk how big a point is on
        # this display, so font_size stays physically consistent across monitors.
        self.dpi = _screen_dpi(self.root)
        self.root.tk.call("tk", "scaling", self.dpi / 72.0)

        self.font = tkfont.Font(family=cfg.font_family, size=cfg.font_size)
        self.trans_font = tkfont.Font(
            family=cfg.font_family,
            size=max(8, int(round(cfg.font_size * cfg.translation_scale))),
        )
        self.status_font = tkfont.Font(family="Consolas", size=max(8, cfg.font_size // 3))
        self.line_h = self.font.metrics("linespace") + 8
        self.trans_line_h = self.trans_font.metrics("linespace") + 6

        self.canvas = tk.Canvas(
            self.root, bg=CHROMA, highlightthickness=0, bd=0, width=self.width, height=self.line_h
        )
        self.canvas.pack(fill="both", expand=True)

        self.root.deiconify()
        self.root.update_idletasks()
        self._apply_win32_styles()
        self._layout()
        self._redraw()

    # -- Win32 plumbing ----------------------------------------------------- #

    def _apply_win32_styles(self) -> None:
        # winfo_id() is Tk's client window; the ex-styles live on the frame that
        # owns it, so walk up to the root window before touching them.
        try:
            hwnd = int(self.root.frame(), 16)
        except (tk.TclError, ValueError, TypeError):
            hwnd = self.root.winfo_id()
        hwnd = _user32.GetAncestor(hwnd, GA_ROOT) or hwnd

        style = _user32.GetWindowLongPtrW(hwnd, GWL_EXSTYLE)
        style |= WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        ctypes.set_last_error(0)
        if not _user32.SetWindowLongPtrW(hwnd, GWL_EXSTYLE, style) and ctypes.get_last_error():
            log.warning(
                "could not set click-through styles (%d); the overlay may swallow clicks",
                ctypes.get_last_error(),
            )

        # Changing the extended style of a layered window discards the layer
        # attributes Tk installed for -transparentcolor, which leaves the whole
        # window keyed out and nothing visible on screen. Re-apply them.
        alpha = int(max(0.05, min(1.0, self.cfg.opacity)) * 255)
        if not _user32.SetLayeredWindowAttributes(
            hwnd, _colorref(CHROMA), alpha, LWA_COLORKEY | LWA_ALPHA
        ):
            log.warning("SetLayeredWindowAttributes failed; captions may be invisible")
        self._hwnd = hwnd

    # -- layout / drawing --------------------------------------------------- #

    def _region_height(self) -> int:
        """Height of the caption band: always max_lines rows, occupied or not.

        Deliberately independent of how much text is on screen. If the window
        grew and shrank with its contents it would also move - the band is
        pinned to one edge - so every caption would shift the older ones
        vertically and reading would mean chasing the text up and down the
        screen. A fixed region means rows only ever move when the text
        genuinely scrolls.
        """
        status = self.status_font.metrics("linespace") + 6
        return 16 + self.cfg.max_lines * self.line_h + status

    def _layout(self) -> None:
        height = self._region_height()
        x = (self.screen_w - self.width) // 2
        if self.cfg.anchor == "top":
            y = self.cfg.bottom_margin
        else:
            y = self.screen_h - self.cfg.bottom_margin - height
        self.canvas.configure(width=self.width, height=height)
        self.root.geometry(f"{self.width}x{height}+{x}+{max(0, y)}")

    def _wrap(self, text: str, max_px: int, font: tkfont.Font) -> list[str]:
        words, lines, current = text.split(), [], ""
        for word in words:
            probe = f"{current} {word}".strip()
            if current and font.measure(probe) > max_px:
                lines.append(current)
                current = word
            else:
                current = probe
        if current:
            lines.append(current)
        return [ln for ln in lines if ln.strip()]

    def _rows_for(self, cap: Caption, max_px: int) -> list[tuple[str, tkfont.Font, str, int]]:
        """One caption -> its drawable rows: transcript, then any translation."""
        fill = self.cfg.text_color if cap.final else self.cfg.partial_color
        rows = [
            (line, self.font, fill, self.line_h)
            for line in self._wrap(cap.text, max_px, self.font)
        ]
        if cap.translation:
            rows += [
                (line, self.trans_font, self.cfg.translation_color, self.trans_line_h)
                for line in self._wrap(cap.translation, max_px, self.trans_font)
            ]
        return rows

    def _redraw(self) -> None:
        self.canvas.delete("all")
        if not self.visible:
            self._layout()
            return

        now = time.monotonic()
        self._captions = [c for c in self._captions if now - c.updated < self.cfg.linger_s]

        pad_x = 24
        max_px = self.width - 2 * pad_x

        # Scroll a whole caption at a time, not a line at a time. Walking
        # newest-first and stopping when the next one will not fit means a
        # caption is either fully on screen or fully gone - a transcript is
        # never shown with its translation cut off, and the pair moves up
        # together. With max_lines=4 and two-row captions that gives the
        # paging you would expect: rows 3-4 become rows 1-2 and the bottom
        # half is left clear for what comes next.
        rendered: list[tuple[str, tkfont.Font, str, int]] = []
        for cap in reversed(self._captions):
            rows = self._rows_for(cap, max_px)
            if not rows:
                continue
            if rendered and len(rendered) + len(rows) > self.cfg.max_lines:
                break
            rendered = rows + rendered
            if len(rendered) >= self.cfg.max_lines:
                break
        # A single caption longer than the whole band: keep its tail.
        rendered = rendered[-self.cfg.max_lines :]

        status = self._status if now < self._status_until else ""
        text_h = sum(h for _, _, _, h in rendered)
        self._layout()

        if self.cfg.background_band and rendered:
            # Tk cannot alpha-blend a canvas shape, so this band is a flat fill.
            # It is off by default; the outline below is what keeps the text
            # readable over arbitrary video with nothing behind it.
            self.canvas.create_rectangle(
                pad_x - 14, 4, self.width - pad_x + 14, text_h + 12,
                fill=self.cfg.band_color, outline="",
            )

        w = self.cfg.outline_width
        offsets = [(dx, dy) for dx in (-w, 0, w) for dy in (-w, 0, w) if (dx, dy) != (0, 0)]
        cx = self.width // 2
        y = 10
        for line, font, fill, row_h in rendered:
            cy = y + row_h // 2
            for dx, dy in offsets:
                self.canvas.create_text(
                    cx + dx, cy + dy, text=line, font=font,
                    fill=self.cfg.outline_color, anchor="center",
                )
            self.canvas.create_text(cx, cy, text=line, font=font, fill=fill, anchor="center")
            y += row_h

        if status:
            foot = self._region_height() - (self.status_font.metrics("linespace") + 6) // 2 - 8
            self.canvas.create_text(
                self.width - pad_x, foot, text=status,
                font=self.status_font, fill="#7FD1A0", anchor="e",
            )

    # -- API used by the pipeline (call on the Tk thread) -------------------- #

    def apply(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "caption":
            self._upsert(
                event["seg_id"], event["text"], event.get("final", False), event.get("refined", False)
            )
        elif kind == "translation":
            self._set_translation(event["seg_id"], event.get("text", ""))
        elif kind == "status":
            self._status = event.get("text", "")
            self._status_until = time.monotonic() + float(event.get("ttl", 4.0))
        elif kind == "clear":
            self._captions.clear()
        elif kind == "visible":
            self.visible = bool(event.get("value", True))
        self._redraw()

    def _upsert(self, seg_id: int, text: str, final: bool, refined: bool) -> None:
        text = text.strip()
        for cap in self._captions:
            if cap.seg_id == seg_id:
                # A partial must never overwrite a settled or refined line.
                if cap.refined and not refined:
                    return
                if cap.final and not (final or refined):
                    return
                if not text and (cap.final or cap.refined):
                    return
                cap.text, cap.final, cap.refined, cap.updated = text, final or refined, refined, time.monotonic()
                return
        if text:
            self._captions.append(Caption(seg_id, text, final or refined, refined))

    def _set_translation(self, seg_id: int, text: str) -> None:
        text = text.strip()
        if not text:
            return
        for cap in self._captions:
            if cap.seg_id == seg_id:
                cap.translation = text
                # Refresh the timer: the pair should linger from when the
                # translation landed, not from when the transcript did.
                cap.updated = time.monotonic()
                return

    def adjust_font(self, delta: int) -> None:
        """Resize captions live. Every derived metric has to move with it."""
        size = max(10, min(96, self.cfg.font_size + delta))
        if size == self.cfg.font_size:
            return
        self.cfg.font_size = size
        self.font.configure(size=size)
        self.trans_font.configure(
            size=max(8, int(round(size * self.cfg.translation_scale)))
        )
        self.status_font.configure(size=max(8, size // 3))
        self.line_h = self.font.metrics("linespace") + 8
        self.trans_line_h = self.trans_font.metrics("linespace") + 6
        self._status = f"font {size}pt"
        self._status_until = time.monotonic() + 2.0
        self._redraw()

    def tick(self) -> None:
        """Called on a timer so captions expire even when nothing new arrives."""
        if self._captions or self._status:
            self._redraw()

    def destroy(self) -> None:
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass
