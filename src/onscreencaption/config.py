"""Configuration: dataclasses loaded from config.toml, overridable from the CLI."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

# Repo root = .../onscreencaption  (this file lives at <root>/src/onscreencaption/config.py)
ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / ".cache"


@dataclass
class AudioConfig:
    #: Substring of the render device (speaker) name to loop back from.
    #: Empty means "whatever Windows currently calls the default output".
    device: str = ""
    #: Hint only. WASAPI shared mode dictates the rate, so the real endpoint
    #: rate wins (this laptop's runs at 192 kHz); this just sizes the poll
    #: interval until the true rate is known.
    capture_rate: int = 48000
    #: Frames per poll, used with the endpoint rate to pick a sleep interval.
    block_frames: int = 4800


@dataclass
class VadConfig:
    #: Analysis frame for the energy detector.
    frame_ms: int = 20
    #: Speech must exceed noise_floor * this to open a segment.
    open_ratio: float = 3.5
    #: ...and drop below noise_floor * this to start closing it.
    close_ratio: float = 1.8
    #: Absolute floor so pure digital silence never trips the detector.
    min_rms: float = 2.5e-3
    #: Consecutive speech frames needed to open.
    open_frames: int = 3
    #: Trailing silence that ends a segment.
    silence_ms: int = 420
    #: Audio kept from before the trigger so word onsets are not clipped.
    preroll_ms: int = 320
    #: Hard cap; longer speech is force-flushed and continues in a new segment.
    max_segment_s: float = 18.0
    #: Minimum length worth sending to ASR.
    min_segment_s: float = 0.35
    #: How often to re-transcribe the in-progress segment for live captions.
    partial_interval_s: float = 0.9


@dataclass
class NpuConfig:
    #: "npu" -> QNN/Hexagon, "cpu" -> ORT CPU EP, "auto" -> NPU with CPU fallback.
    device: str = "auto"
    #: QNN backend library. QnnHtp.dll is the Hexagon tensor accelerator.
    backend: str = "QnnHtp.dll"
    #: burst | sustained_high_performance | high_performance | balanced | power_saver
    performance_mode: str = "burst"
    #: HTP graph optimisation level 1-3; 3 compiles slowest but runs fastest.
    graph_opt: str = "3"
    #: Run fp32 graphs in fp16 on HTP. Required for un-quantised Whisper exports.
    fp16: bool = True
    #: Cache the compiled QNN context binary so later starts skip recompilation.
    context_cache: bool = True
    #: The decoder has a dynamic sequence length, which HTP handles poorly.
    #: Keeping it on CPU is measurably faster end-to-end. Set true to experiment.
    decoder_on_npu: bool = False


@dataclass
class WhisperConfig:
    #: Local directory holding encoder_model.onnx / decoder_model_merged.onnx.
    model_dir: str = str(MODELS_DIR / "whisper-small-ONNX")
    #: File names inside model_dir/onnx.
    encoder_file: str = "encoder_model.onnx"
    decoder_file: str = "decoder_model_merged.onnx"
    #: ISO 639-1 code of the spoken language; "" auto-detects per utterance.
    language: str = ""
    task: str = "transcribe"
    #: With task="both", also translate the in-progress line, not just finished
    #: utterances. Costs one extra decode over an encoder pass that is already
    #: done (~0.1-0.2s), and is what keeps the translation row populated while
    #: someone is still speaking instead of only at the end.
    translate_partials: bool = True
    max_new_tokens: int = 180


@dataclass
class Gemma4Config:
    #: llama.cpp server exposing the OpenAI-compatible API.
    server_url: str = "http://127.0.0.1:8080"
    #: Optional: path to llama-server.exe. If set, On Screen Caption starts it for you.
    server_bin: str = ""
    model_path: str = str(MODELS_DIR / "gemma-4-E4B-it-Q4_0.gguf")
    #: Audio/vision projector. Without it the model cannot hear.
    mmproj_path: str = str(MODELS_DIR / "mmproj-gemma-4-E4B-it-Q8_0.gguf")
    n_ctx: int = 4096
    n_threads: int = 0  # 0 -> llama.cpp picks
    #: Extra llama-server flags, e.g. ["--device", "GPUOpenCL0"] for Adreno.
    extra_args: list[str] = field(default_factory=list)
    startup_timeout_s: float = 180.0
    request_timeout_s: float = 120.0
    temperature: float = 0.0
    max_tokens: int = 256
    #: Empty = transcript only. Set to a language name ("English", "Japanese",
    #: "Traditional Chinese") and Gemma 4 adds a translation line underneath the
    #: transcript. The transcript itself is always kept verbatim.
    target_language: str = ""


@dataclass
class OverlayConfig:
    font_family: str = "Segoe UI Semibold"
    font_size: int = 28
    #: Lines of history kept on screen.
    max_lines: int = 3
    #: Fraction of screen width the caption band occupies.
    width_frac: float = 0.8
    #: Pixels between the caption band and the bottom of the screen.
    bottom_margin: int = 110
    #: "bottom" | "top"
    anchor: str = "bottom"
    text_color: str = "#FFFFFF"
    partial_color: str = "#B9C0C8"
    #: Translation line, drawn under its transcript. Tinted so the two are
    #: distinguishable at a glance.
    translation_color: str = "#8FD0FF"
    #: Translations render slightly smaller than the transcript above them.
    translation_scale: float = 0.85
    outline_color: str = "#000000"
    #: The text is legible over arbitrary video because of this outline, which
    #: is what lets the background stay transparent. Raise it on busy content.
    outline_width: int = 3
    #: Window opacity, 0.0-1.0.
    opacity: float = 1.0
    #: Drop a caption from the screen this long after its last update.
    linger_s: float = 8.0
    #: Off by default: the overlay background is fully transparent and only the
    #: glyphs and their outline are drawn. Turn on for a solid band behind the
    #: text. Tk cannot alpha-blend a canvas shape, so the band is opaque.
    background_band: bool = False
    band_color: str = "#000000"


@dataclass
class HotkeyConfig:
    toggle_listen: str = "ctrl+alt+c"
    toggle_visible: str = "ctrl+alt+h"
    quit: str = "ctrl+alt+q"
    #: Resize captions while they are on screen, so you can tune the size
    #: against the content you are actually watching. Set to "" to unbind.
    font_bigger: str = "ctrl+alt+="
    font_smaller: str = "ctrl+alt+-"


@dataclass
class Config:
    #: "npu" is the only backend config.toml ships. "gemma4"/"hybrid" still
    #: exist in asr/ but are not wired up; see README.
    backend: str = "npu"
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    npu: NpuConfig = field(default_factory=NpuConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    gemma4: Gemma4Config = field(default_factory=Gemma4Config)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)

    @staticmethod
    def load(path: str | Path | None = None) -> "Config":
        cfg = Config()
        p = Path(path) if path else ROOT / "config.toml"
        if p.is_file():
            with open(p, "rb") as fh:
                _merge(cfg, tomllib.load(fh))
        cfg._resolve_paths()
        return cfg

    def _resolve_paths(self) -> None:
        """Make relative paths in config.toml mean 'relative to the repo',
        not 'relative to wherever you happened to run onscreencaption from'."""
        for obj, attr in (
            (self.whisper, "model_dir"),
            (self.gemma4, "model_path"),
            (self.gemma4, "mmproj_path"),
            (self.gemma4, "server_bin"),
        ):
            value = getattr(obj, attr)
            if value and not Path(value).is_absolute():
                setattr(obj, attr, str((ROOT / value).resolve()))

    def apply_overrides(self, overrides: dict[str, Any]) -> None:
        """Apply dotted-path overrides, e.g. {"overlay.font_size": 34}."""
        for dotted, value in overrides.items():
            if value is None:
                continue
            target: Any = self
            parts = dotted.split(".")
            for part in parts[:-1]:
                target = getattr(target, part)
            leaf = parts[-1]
            if not hasattr(target, leaf):
                raise KeyError(f"unknown config key: {dotted}")
            setattr(target, leaf, _coerce(getattr(target, leaf), value))
        self._resolve_paths()


def _merge(obj: Any, data: dict[str, Any]) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(f"unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, _coerce(current, value))


def _coerce(current: Any, value: Any) -> Any:
    """Keep TOML/CLI values in the type the dataclass default advertises."""
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, list):
        return list(value)
    if isinstance(current, str):
        return str(value)
    return value
