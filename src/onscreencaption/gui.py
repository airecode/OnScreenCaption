"""Control panel: edit config.toml, fetch models, run setup, start captions.

    python -m onscreencaption.gui        (or gui.ps1)

Deliberately a thin shell over the things that already exist. It writes to
config.toml through `configio`, which edits values in place and leaves every
comment in that file intact, and it shells out to setup.ps1 / run.ps1 /
fetch_models.py rather than reimplementing them, so the GUI and the command
line can never disagree about what happens.
"""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, messagebox, ttk
from typing import Any

from .config import ROOT, Config
from .configio import update as write_config
from .models import MODELS, from_dir, get as get_model
from .overlay import enable_dpi_awareness

#: Whisper's language codes, with names, for the spoken-language picker.
LANGUAGES = [
    ("", "auto-detect"), ("en", "English"), ("zh", "Chinese / Mandarin"),
    ("ja", "Japanese"), ("ko", "Korean"), ("es", "Spanish"), ("fr", "French"),
    ("de", "German"), ("it", "Italian"), ("pt", "Portuguese"), ("ru", "Russian"),
    ("ar", "Arabic"), ("hi", "Hindi"), ("id", "Indonesian"), ("ms", "Malay"),
    ("th", "Thai"), ("vi", "Vietnamese"), ("nl", "Dutch"), ("pl", "Polish"),
    ("tr", "Turkish"), ("uk", "Ukrainian"),
]


def _lang_label(code: str) -> str:
    for c, name in LANGUAGES:
        if c == code:
            return f"{name}" if not c else f"{name}  ({c})"
    return code


def _lang_code(label: str) -> str:
    for c, name in LANGUAGES:
        if label == (f"{name}" if not c else f"{name}  ({c})"):
            return c
    return ""


class ControlPanel:
    def __init__(self) -> None:
        enable_dpi_awareness()
        self.cfg = Config.load()
        self.config_path = ROOT / "config.toml"
        self.py = sys.executable
        self.proc: subprocess.Popen | None = None
        self.log_queue: queue.Queue[str] = queue.Queue()
        self.vars: dict[str, tk.Variable] = {}

        self.root = tk.Tk()
        self.root.title("On Screen Caption - control panel")
        self.root.minsize(760, 640)
        try:
            from .overlay import _screen_dpi

            self.root.tk.call("tk", "scaling", _screen_dpi(self.root) / 72.0)
        except Exception:
            pass

        self._build()
        self._poll_log()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # -- construction ------------------------------------------------------- #

    def _build(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill="both", expand=True)

        nb = ttk.Notebook(outer)
        nb.pack(fill="both", expand=False)
        self._tab_model(nb)
        self._tab_overlay(nb)
        self._tab_audio(nb)
        self._tab_hotkeys(nb)

        self._build_actions(outer)
        self._build_log(outer)

    def _grid(self, parent, row: int, label: str, widget, hint: str = "") -> int:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=4)
        widget.grid(row=row, column=1, sticky="w", pady=4)
        if hint:
            ttk.Label(parent, text=hint, foreground="#666").grid(
                row=row, column=2, sticky="w", padx=(10, 0)
            )
        return row + 1

    def _num(self, parent, dotted: str, value, width: int = 8, integer: bool = True):
        var = tk.StringVar(value=str(value))
        self.vars[dotted] = var
        self.vars[dotted + "#int"] = tk.BooleanVar(value=integer)
        return ttk.Entry(parent, textvariable=var, width=width)

    def _check(self, parent, dotted: str, value: bool, text: str):
        var = tk.BooleanVar(value=value)
        self.vars[dotted] = var
        return ttk.Checkbutton(parent, variable=var, text=text)

    def _combo(self, parent, dotted: str, value, values, width: int = 28):
        var = tk.StringVar(value=str(value))
        self.vars[dotted] = var
        return ttk.Combobox(parent, textvariable=var, values=values,
                            state="readonly", width=width)

    def _entry(self, parent, dotted: str, value, width: int = 24):
        var = tk.StringVar(value=str(value))
        self.vars[dotted] = var
        return ttk.Entry(parent, textvariable=var, width=width)

    # -- tabs --------------------------------------------------------------- #

    def _tab_model(self, nb) -> None:
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Model & language")
        r = 0

        # The combobox holds the model NAME, never a description. Names are
        # stable; a description is not - it carries "(installed)" vs
        # "(~930 MB download)", so it changes the moment a download finishes.
        # Selecting by description meant the box no longer matched any model
        # after a download and quietly fell back to the first one, leaving a
        # stale "not downloaded" warning on screen.
        active = from_dir(self.cfg.whisper.model_dir)
        self.model_var = tk.StringVar(value=(active or MODELS[0]).name)
        combo = ttk.Combobox(f, textvariable=self.model_var,
                             values=[m.name for m in MODELS], state="readonly", width=22)
        combo.bind("<<ComboboxSelected>>", lambda e: self._on_model_change())
        r = self._grid(f, r, "Model", combo)

        self.model_detail = ttk.Label(f, text="", foreground="#444", wraplength=620)
        self.model_detail.grid(row=r, column=1, columnspan=2, sticky="w")
        r += 1
        self.model_note = ttk.Label(f, text="", foreground="#a05000", wraplength=620)
        self.model_note.grid(row=r, column=1, columnspan=2, sticky="w")
        r += 1

        self.dl_btn = ttk.Button(f, text="Download this model",
                                 command=self._download_model)
        self.dl_btn.grid(row=r, column=1, sticky="w", pady=(6, 12))
        r += 1

        lang = self._combo(f, "whisper.language", _lang_label(self.cfg.whisper.language),
                           [_lang_label(c) for c, _ in LANGUAGES], width=28)
        r = self._grid(f, r, "Spoken language", lang,
                       "what is being heard; pin it if detection drifts")

        task = self._combo(f, "whisper.task", self.cfg.whisper.task,
                           ["transcribe", "translate", "both"], width=14)
        r = self._grid(f, r, "Task", task,
                       "both = transcript, with an English line under it")

        # There is deliberately no target-language picker here. Whisper has
        # exactly two task tokens and its translate task was trained X->English,
        # so a target dropdown would be a control that does nothing.
        ttk.Label(
            f,
            text=("Translation output is always English - Whisper has no other "
                  "target language." + chr(10) + "The language above sets what is "
                  "being spoken, not what is produced."),
            foreground="#666", justify="left",
        ).grid(row=r, column=1, columnspan=2, sticky="w", pady=(0, 8))
        r += 1

        r = self._grid(f, r, "",
                       self._check(f, "whisper.translate_partials",
                                   self.cfg.whisper.translate_partials,
                                   "translate the line still being spoken, not just finished ones"))

        r = self._grid(f, r, "Max tokens",
                       self._num(f, "whisper.max_new_tokens", self.cfg.whisper.max_new_tokens),
                       "per caption; lower trims runaway output")

        ttk.Separator(f, orient="horizontal").grid(
            row=r, column=0, columnspan=3, sticky="ew", pady=12)
        r += 1

        dev = self._combo(f, "npu.device", self.cfg.npu.device,
                          ["auto", "npu", "cpu"], width=14)
        r = self._grid(f, r, "Compute", dev, "auto = NPU when available, else CPU")
        r = self._grid(f, r, "",
                       self._check(f, "npu.decoder_on_npu", self.cfg.npu.decoder_on_npu,
                                   "also run the decoder on the NPU (usually slower)"))
        self._on_model_change()

    def _tab_overlay(self, nb) -> None:
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Captions")
        o = self.cfg.overlay
        r = 0
        r = self._grid(f, r, "Font", self._entry(f, "overlay.font_family", o.font_family, 28))
        r = self._grid(f, r, "Font size", self._num(f, "overlay.font_size", o.font_size),
                       "points; Ctrl+Alt+= / - adjusts live")
        r = self._grid(f, r, "Rows on screen", self._num(f, "overlay.max_lines", o.max_lines),
                       "fixed band; scrolls a whole caption at a time (2 rows with 'both')")
        r = self._grid(f, r, "Position", self._combo(f, "overlay.anchor", o.anchor,
                                                     ["bottom", "top"], width=12))
        r = self._grid(f, r, "Margin", self._num(f, "overlay.bottom_margin", o.bottom_margin),
                       "pixels from that edge")
        r = self._grid(f, r, "Width fraction",
                       self._num(f, "overlay.width_frac", o.width_frac, integer=False),
                       "0.0 - 1.0 of screen width")
        r = self._grid(f, r, "Opacity",
                       self._num(f, "overlay.opacity", o.opacity, integer=False), "0.0 - 1.0")
        r = self._grid(f, r, "Linger",
                       self._num(f, "overlay.linger_s", o.linger_s, integer=False),
                       "seconds a caption stays after its last update")

        ttk.Separator(f, orient="horizontal").grid(
            row=r, column=0, columnspan=3, sticky="ew", pady=10)
        r += 1

        r = self._grid(f, r, "Text colour", self._colour(f, "overlay.text_color", o.text_color))
        r = self._grid(f, r, "In-progress colour",
                       self._colour(f, "overlay.partial_color", o.partial_color))
        r = self._grid(f, r, "Outline colour",
                       self._colour(f, "overlay.outline_color", o.outline_color))
        r = self._grid(f, r, "Outline width",
                       self._num(f, "overlay.outline_width", o.outline_width),
                       "the background is transparent; this is what keeps text readable")
        r = self._grid(f, r, "", self._check(f, "overlay.background_band", o.background_band,
                                             "draw a solid band behind the text"))
        r = self._grid(f, r, "Band colour", self._colour(f, "overlay.band_color", o.band_color))

    def _colour(self, parent, dotted: str, value: str):
        frame = ttk.Frame(parent)
        var = tk.StringVar(value=value)
        self.vars[dotted] = var
        entry = ttk.Entry(frame, textvariable=var, width=10)
        entry.pack(side="left")
        swatch = tk.Label(frame, width=3, relief="sunken", bg=_safe_colour(value))
        swatch.pack(side="left", padx=6)

        def pick() -> None:
            chosen = colorchooser.askcolor(color=_safe_colour(var.get()), parent=self.root)
            if chosen and chosen[1]:
                var.set(chosen[1].upper())

        def sync(*_a) -> None:
            swatch.configure(bg=_safe_colour(var.get()))

        var.trace_add("write", sync)
        ttk.Button(frame, text="Pick", width=6, command=pick).pack(side="left")
        return frame

    def _tab_audio(self, nb) -> None:
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Audio & detection")
        r = 0
        self.device_var = tk.StringVar(value=self.cfg.audio.device or "(default output)")
        self.device_combo = ttk.Combobox(f, textvariable=self.device_var,
                                         values=["(default output)"], state="readonly", width=58)
        r = self._grid(f, r, "Capture from", self.device_combo)
        ttk.Button(f, text="Refresh device list", command=self._refresh_devices).grid(
            row=r, column=1, sticky="w", pady=(0, 10))
        r += 1
        self._refresh_devices()

        v = self.cfg.vad
        r = self._grid(f, r, "Open ratio", self._num(f, "vad.open_ratio", v.open_ratio, integer=False),
                       "raise if music keeps triggering captions")
        r = self._grid(f, r, "Close ratio",
                       self._num(f, "vad.close_ratio", v.close_ratio, integer=False))
        r = self._grid(f, r, "Silence (ms)", self._num(f, "vad.silence_ms", v.silence_ms),
                       "trailing quiet that ends a caption")
        r = self._grid(f, r, "Pre-roll (ms)", self._num(f, "vad.preroll_ms", v.preroll_ms),
                       "audio kept from before speech starts")
        r = self._grid(f, r, "Max segment (s)",
                       self._num(f, "vad.max_segment_s", v.max_segment_s, integer=False))
        r = self._grid(f, r, "Refresh every (s)",
                       self._num(f, "vad.partial_interval_s", v.partial_interval_s, integer=False),
                       "how often the in-progress line updates")

    def _tab_hotkeys(self, nb) -> None:
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Hotkeys")
        h = self.cfg.hotkeys
        r = 0
        for label, key, value in (
            ("Pause / resume", "hotkeys.toggle_listen", h.toggle_listen),
            ("Hide / show", "hotkeys.toggle_visible", h.toggle_visible),
            ("Bigger font", "hotkeys.font_bigger", h.font_bigger),
            ("Smaller font", "hotkeys.font_smaller", h.font_smaller),
            ("Quit captions", "hotkeys.quit", h.quit),
        ):
            r = self._grid(f, r, label, self._entry(f, key, value, 20))
        ttk.Label(
            f,
            text="Format: ctrl / alt / shift / win joined with +, then a key.\n"
                 "Examples: ctrl+alt+c, ctrl+shift+f9, alt+=   Empty unbinds.",
            foreground="#666", justify="left",
        ).grid(row=r, column=0, columnspan=3, sticky="w", pady=(12, 0))

    # -- actions ------------------------------------------------------------ #

    def _build_actions(self, parent) -> None:
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(12, 6))

        ttk.Button(bar, text="Save to config.toml", command=self.save).pack(side="left")
        ttk.Button(bar, text="Reload", command=self.reload).pack(side="left", padx=6)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Button(bar, text="Run setup.ps1", command=self._run_setup).pack(side="left")
        ttk.Button(bar, text="Check install", command=self._run_check).pack(side="left", padx=6)

        self.start_btn = ttk.Button(bar, text="Start captions", command=self._start)
        self.start_btn.pack(side="right")
        self.stop_btn = ttk.Button(bar, text="Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(side="right", padx=6)

        self.status = ttk.Label(parent, text="idle", foreground="#444")
        self.status.pack(fill="x")

    def _build_log(self, parent) -> None:
        box = ttk.Frame(parent)
        box.pack(fill="both", expand=True, pady=(6, 0))
        self.log = tk.Text(box, height=12, wrap="none", background="#101216",
                           foreground="#d8dee9", insertbackground="#d8dee9")
        bar = ttk.Scrollbar(box, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=bar.set, state="disabled")
        self.log.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")

    # -- model tab helpers -------------------------------------------------- #

    def _selected_model(self):
        try:
            return get_model(self.model_var.get())
        except KeyError:
            return MODELS[0]

    def _on_model_change(self) -> None:
        m = self._selected_model()
        kind = "multilingual" if m.multilingual else "English only"
        # Recomputed from the filesystem every time, so a finished download is
        # reflected as soon as this runs.
        state = "installed" if m.installed() else f"not downloaded, ~{m.approx_mb} MB"
        self.model_detail.configure(text=f"{kind}, {m.note}  -  {state}")

        if not m.installed():
            self.model_note.configure(
                text=f"Not downloaded yet (~{m.approx_mb} MB). "
                     "Captions will not start until you download it.")
            self.dl_btn.state(["!disabled"])
        elif not m.multilingual:
            self.model_note.configure(
                text="English-only build: the spoken-language setting is ignored.")
            self.dl_btn.state(["disabled"])
        else:
            self.model_note.configure(text="")
            self.dl_btn.state(["disabled"])

    def _refresh_devices(self) -> None:
        names = ["(default output)"]
        try:
            from .capture import list_devices

            names += [d["name"] for d in list_devices()]
        except Exception as exc:
            self._append(f"could not list audio devices: {exc}\n")
        self.device_combo.configure(values=names)
        if self.device_var.get() not in names:
            self.device_var.set(names[0])

    # -- config read/write -------------------------------------------------- #

    def collect(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for dotted, var in self.vars.items():
            if dotted.endswith("#int"):
                continue
            if isinstance(var, tk.BooleanVar):
                out[dotted] = bool(var.get())
                continue
            raw = str(var.get()).strip()
            if dotted == "whisper.language":
                out[dotted] = _lang_code(raw)
                continue
            flag = self.vars.get(dotted + "#int")
            if flag is not None:
                try:
                    out[dotted] = int(raw) if flag.get() else float(raw)
                except ValueError:
                    raise ValueError(f"{dotted}: {raw!r} is not a number")
            else:
                out[dotted] = raw

        out["whisper.model_dir"] = self._selected_model().config_dir
        dev = self.device_var.get()
        out["audio.device"] = "" if dev.startswith("(default") else dev
        return out

    def save(self) -> bool:
        try:
            changes = self.collect()
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc), parent=self.root)
            return False
        try:
            write_config(self.config_path, changes)
        except OSError as exc:
            messagebox.showerror("Could not save", str(exc), parent=self.root)
            return False
        self._set_status(f"saved {len(changes)} settings to config.toml")
        self._append(f"--- saved config.toml ({len(changes)} settings) ---\n")
        return True

    def reload(self) -> None:
        self.cfg = Config.load()
        for widget in self.root.winfo_children():
            widget.destroy()
        self.vars.clear()
        self._build()
        self._set_status("reloaded from config.toml")

    # -- subprocesses ------------------------------------------------------- #

    def _busy(self) -> bool:
        if self.proc and self.proc.poll() is None:
            messagebox.showinfo("Busy", "Something is still running. Stop it first.",
                                parent=self.root)
            return True
        return False

    def _spawn(self, args: list[str], label: str, on_done=None) -> None:
        if self._busy():
            return
        self._append(f"\n$ {' '.join(args)}\n")
        self._set_status(f"{label}...")
        try:
            self.proc = subprocess.Popen(
                args, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self._append(f"failed to start: {exc}\n")
            self._set_status("failed")
            return
        self.stop_btn.state(["!disabled"])
        threading.Thread(target=self._pump, args=(self.proc, label, on_done),
                         daemon=True).start()

    def _pump(self, proc, label: str, on_done) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            self.log_queue.put(line)
        code = proc.wait()
        self.log_queue.put(f"--- {label} finished (exit {code}) ---\n")
        self.log_queue.put("\x00done")
        if on_done is not None:
            self.root.after(0, lambda: on_done(code))

    def _poll_log(self) -> None:
        try:
            while True:
                line = self.log_queue.get_nowait()
                if line == "\x00done":
                    self.stop_btn.state(["disabled"])
                    self.start_btn.state(["!disabled"])
                    self._set_status("idle")
                else:
                    self._append(line)
        except queue.Empty:
            pass
        self.root.after(80, self._poll_log)

    def _append(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_status(self, text: str) -> None:
        self.status.configure(text=text)

    def _powershell(self, script: str, extra: list[str] | None = None) -> list[str]:
        return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", str(ROOT / script)] + (extra or [])

    def _run_setup(self) -> None:
        self._spawn(self._powershell("setup.ps1"), "setup.ps1")

    def _run_check(self) -> None:
        self._spawn([self.py, "-m", "onscreencaption", "--check"], "check")

    def _download_model(self) -> None:
        m = self._selected_model()
        if not messagebox.askokcancel(
            "Download model",
            f"Download Whisper {m.name}?\n\nAbout {m.approx_mb} MB from Hugging Face.",
            parent=self.root,
        ):
            return

        def done(code: int) -> None:
            self._on_model_change()
            if code == 0:
                self._set_status(f"{m.name} downloaded")
            else:
                self._set_status(f"{m.name} download failed (exit {code})")

        self._spawn([self.py, str(ROOT / "tools" / "fetch_models.py"),
                     "whisper", "--model", m.name], f"download {m.name}", done)

    def _start(self) -> None:
        m = self._selected_model()
        if not m.installed():
            messagebox.showwarning(
                "Model missing",
                f"Whisper {m.name} is not downloaded yet.\nUse 'Download this model' first.",
                parent=self.root)
            return
        if not self.save():
            return
        self.start_btn.state(["disabled"])
        self._spawn(self._powershell("run.ps1"), "captions")

    def _stop(self) -> None:
        if not self.proc or self.proc.poll() is not None:
            return
        # run.ps1 spawns python underneath powershell, so killing only the
        # direct child would leave the captions running with no way back.
        subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                       capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._set_status("stopped")

    def _on_close(self) -> None:
        if self.proc and self.proc.poll() is None:
            if not messagebox.askokcancel(
                "Quit", "Something is still running. Stop it and quit?", parent=self.root):
                return
            self._stop()
        self.root.destroy()

    def run(self) -> int:
        self.root.mainloop()
        return 0


def _safe_colour(value: str) -> str:
    value = (value or "").strip()
    if len(value) == 7 and value.startswith("#"):
        try:
            int(value[1:], 16)
            return value
        except ValueError:
            pass
    return "#000000"


def main() -> int:
    if not (ROOT / "config.toml").is_file():
        print(f"no config.toml at {ROOT}", file=sys.stderr)
    return ControlPanel().run()


if __name__ == "__main__":
    sys.exit(main())
