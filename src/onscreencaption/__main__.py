"""Entry point: `python -m onscreencaption`."""

from __future__ import annotations

import argparse
import platform
import sys
import time

from . import __version__
from .config import Config
from .log import get, setup

log = get("main")

UI_POLL_MS = 60


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="onscreencaption",
        description="On-screen captions for Windows 11 system audio, accelerated by the Snapdragon NPU.",
    )
    p.add_argument("--config", help="path to config.toml (default: <repo>/config.toml)")
    p.add_argument(
        "--backend", choices=("npu", "gemma4", "hybrid"),
        help="npu: Whisper on Hexagon. gemma4: Gemma 4 E4B. hybrid: NPU draft, Gemma 4 correction.",
    )
    p.add_argument("--device", help="substring of the output device to capture")
    p.add_argument(
        "--model", help="switch checkpoint for this run, e.g. small, large-v3-turbo "
                        "(see --list-models)",
    )
    p.add_argument("--language", help="spoken language hint, e.g. en, ja, zh")
    p.add_argument(
        "--task", choices=("transcribe", "translate", "both"),
        help="transcribe in the spoken language, translate it into English, "
             "or both on two lines",
    )
    p.add_argument(
        "--translate-to", metavar="LANG",
        help='show a Gemma 4 translation under each caption, e.g. "English", "Japanese"',
    )
    p.add_argument("--band", action="store_true", help="draw a solid band behind the captions")
    p.add_argument("--font-size", type=int, help="caption font size in points")
    p.add_argument("--lines", type=int, help="how many caption lines to keep on screen")
    p.add_argument("--top", action="store_true", help="put captions at the top of the screen")
    p.add_argument("--cpu", action="store_true", help="force the CPU execution provider")
    p.add_argument("--log", default=None, help="DEBUG | INFO | WARNING | ERROR")

    p.add_argument("--list-models", action="store_true", help="list Whisper checkpoints and exit")
    p.add_argument("--list-devices", action="store_true", help="list capture/loopback endpoints and exit")
    p.add_argument("--check", action="store_true", help="report NPU / provider status and exit")
    p.add_argument("--selftest", action="store_true", help="capture 6s of audio, transcribe, print, exit")
    p.add_argument("--version", action="version", version=f"On Screen Caption {__version__}")
    return p


def overrides_from(args: argparse.Namespace) -> dict:
    ov: dict = {
        "backend": args.backend,
        "audio.device": args.device,
        "whisper.language": args.language,
        "whisper.task": args.task,
        "gemma4.target_language": args.translate_to,
        "overlay.font_size": args.font_size,
        "overlay.max_lines": args.lines,
    }
    if args.top:
        ov["overlay.anchor"] = "top"
    if args.band:
        ov["overlay.background_band"] = True
    if args.cpu:
        ov["npu.device"] = "cpu"
    return {k: v for k, v in ov.items() if v is not None}


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #

def cmd_list_devices() -> int:
    from .capture import list_devices

    rows = list_devices()
    if not rows:
        print("No active output devices found.")
        return 1
    print(f"{'default':>7}  name")
    print("-" * 78)
    for d in rows:
        print(f"{'yes' if d['is_default'] else '':>7}  {d['name']}")
    print(
        "\nAll of these can be captured in loopback."
        "\nPass a distinctive substring of one to --device; the default is used otherwise."
    )
    return 0


def cmd_list_models(cfg: Config) -> int:
    from .models import MODELS, from_dir

    active = from_dir(cfg.whisper.model_dir)
    print(f"{'':2} {'name':<16} {'languages':<13} {'size':>8}  state")
    print("-" * 78)
    for m in MODELS:
        mark = "*" if active and m.name == active.name else " "
        state = "installed" if m.installed() else "not downloaded"
        langs = "multilingual" if m.multilingual else "English only"
        print(f"{mark:2} {m.name:<16} {langs:<13} {m.approx_mb:>6} MB  {state} - {m.note}")
    print()
    print("* = currently selected")
    print("Download:  python tools/fetch_models.py whisper --model <name>")
    print("Use once:  run.ps1 --model <name>")
    return 0


def cmd_check(cfg: Config) -> int:
    import sysconfig

    # sysconfig.get_platform() is the interpreter's *build* target and the only
    # value that matters here. platform.machine() reports the OS architecture,
    # so it says ARM64 even for an x64 interpreter running under emulation --
    # which is precisely the install that can never load QNN.
    build = sysconfig.get_platform()
    py_is_arm = build == "win-arm64"

    print(f"On Screen Caption {__version__}")
    print(f"python     : {sys.version.split()[0]}  build={build}  os={platform.machine()}")
    if not py_is_arm:
        print("             ^ x64 build under emulation - no NPU possible in this interpreter")

    try:
        import onnxruntime as ort

        from .asr.whisper_npu import npu_available, npu_devices

        print(f"onnxruntime: {ort.__version__}")
        try:
            import onnxruntime_qnn as oq

            print(f"qnn plugin : onnxruntime-qnn {oq.__version__}")
        except ImportError:
            print("qnn plugin : not installed  (pip install onnxruntime-qnn)")

        # Registers the plugin as a side effect; without it QNN never shows up.
        ok = npu_available()
        providers = ort.get_available_providers()
        print(f"providers  : {', '.join(providers)}")
        if ok:
            devices = npu_devices()
            print("NPU        : QNNExecutionProvider registered - Hexagon acceleration available")
            for d in devices:
                print(f"             device: {d}")
        else:
            print("NPU        : QNNExecutionProvider MISSING")
            if py_is_arm:
                print("             This is an ARM64 interpreter, so it only needs the package:")
                print("               pip uninstall -y onnxruntime")
                print("               pip install onnxruntime-qnn")
            else:
                print("             QNN needs a native ARM64 interpreter, which this is not.")
                print("               .\\setup.ps1 -InstallPython")
    except ImportError:
        print("onnxruntime: NOT INSTALLED  (pip install onnxruntime-qnn)")

    from pathlib import Path

    from .models import from_dir

    wdir = Path(cfg.whisper.model_dir)
    known = from_dir(wdir)
    ok_w = (wdir / "onnx" / cfg.whisper.encoder_file).is_file()
    print(f"whisper    : {'ok' if ok_w else 'MISSING'}  {known.name if known else wdir.name}"
          f"  ({'multilingual' if known and known.multilingual else 'English only'})")
    print(f"             lang={cfg.whisper.language or 'auto'}  task={cfg.whisper.task}")

    try:
        from .capture import list_devices

        rows = list_devices()
        default = next((d["name"] for d in rows if d["is_default"]), "")
        if rows:
            print(f"loopback   : {len(rows)} output endpoint(s); default = {default or 'unknown'}")
        else:
            print("loopback   : NO ACTIVE OUTPUT DEVICES")
    except Exception as exc:
        print(f"loopback   : error - {exc}")
    return 0


def cmd_selftest(cfg: Config, seconds: float = 6.0) -> int:
    import numpy as np

    from .asr import build
    from .capture import LoopbackCapture

    print(f"Play some speech now - capturing {seconds:.0f}s ...")
    frames: list[np.ndarray] = []
    cap = LoopbackCapture(cfg.audio, frames.append)
    cap.start()
    time.sleep(seconds)
    cap.stop()
    if cap.error:
        print(f"capture failed: {cap.error}")
        return 1

    audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
    rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
    print(f"captured {audio.size / 16000:.1f}s @ 16 kHz, rms={rms:.5f}")
    if rms < 1e-4:
        print("WARNING: that is essentially silence. Is anything actually playing?")

    backend = build(cfg)
    backend.warmup()
    t0 = time.perf_counter()
    result = backend.transcribe(audio)
    print(f"\n[{backend.describe()}] {time.perf_counter() - t0:.2f}s")
    print(f"  {result.text or '(nothing recognised)'}")
    backend.close()
    return 0


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #

def run_app(cfg: Config) -> int:
    import queue as _queue

    from .hotkeys import HotkeyListener
    from .overlay import CaptionOverlay
    from .pipeline import Pipeline

    pipeline = Pipeline(cfg)
    overlay = CaptionOverlay(cfg.overlay)
    pipeline.overlay = overlay
    root = overlay.root

    stopping = False

    def shutdown() -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        log.info("shutting down")
        pipeline.stop()
        overlay.destroy()

    def toggle_visible() -> None:
        overlay.visible = not overlay.visible
        pipeline.ui_queue.put({"type": "visible", "value": overlay.visible})

    bindings = {
        cfg.hotkeys.toggle_listen: lambda: root.after(0, pipeline.toggle_listen),
        cfg.hotkeys.toggle_visible: lambda: root.after(0, toggle_visible),
        cfg.hotkeys.quit: lambda: root.after(0, shutdown),
        cfg.hotkeys.font_bigger: lambda: root.after(0, lambda: overlay.adjust_font(+2)),
        cfg.hotkeys.font_smaller: lambda: root.after(0, lambda: overlay.adjust_font(-2)),
    }
    hotkeys = HotkeyListener({spec: fn for spec, fn in bindings.items() if spec})

    def pump() -> None:
        if stopping:
            return
        drained = 0
        try:
            while drained < 32:
                overlay.apply(pipeline.ui_queue.get_nowait())
                drained += 1
        except _queue.Empty:
            pass
        if not drained:
            overlay.tick()
        pipeline.check_capture()
        root.after(UI_POLL_MS, pump)

    try:
        pipeline.start()
    except Exception as exc:
        overlay.destroy()
        log.error("startup failed: %s", exc)
        print(f"\nstartup failed: {exc}\n", file=sys.stderr)
        print("Run `python -m onscreencaption --check` to see what is missing.", file=sys.stderr)
        return 1

    hotkeys.start()
    print(
        f"On Screen Caption running - {cfg.hotkeys.toggle_listen} pause | "
        f"{cfg.hotkeys.toggle_visible} hide | "
        f"{cfg.hotkeys.font_bigger} / {cfg.hotkeys.font_smaller} font size | "
        f"{cfg.hotkeys.quit} quit"
    )
    root.after(UI_POLL_MS, pump)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        hotkeys.stop()
        shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup(args.log)

    if args.list_devices:
        return cmd_list_devices()

    cfg = Config.load(args.config)
    cfg.apply_overrides(overrides_from(args))

    if args.model:
        from .models import get

        try:
            cfg.apply_overrides({"whisper.model_dir": get(args.model).config_dir})
        except KeyError as exc:
            print(exc.args[0], file=sys.stderr)
            return 2

    if args.list_models:
        return cmd_list_models(cfg)
    if args.check:
        return cmd_check(cfg)
    if args.selftest:
        return cmd_selftest(cfg)
    return run_app(cfg)


if __name__ == "__main__":
    sys.exit(main())
