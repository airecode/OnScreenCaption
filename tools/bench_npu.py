"""Measure what the NPU is actually buying you.

Runs the same Whisper encoder+decoder over the same audio on the Hexagon NPU and
on the CPU, and prints the two wall-clock numbers side by side.

    python tools/bench_npu.py                 # 10s of synthetic speech-ish audio
    python tools/bench_npu.py --wav clip.wav  # your own 16 kHz mono clip
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onscreencaption.config import Config  # noqa: E402
from onscreencaption.log import setup  # noqa: E402


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1:
            raise SystemExit(f"{path} must be 16 kHz mono; got "
                             f"{wf.getframerate()} Hz / {wf.getnchannels()} ch")
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def synthetic(seconds: float = 10.0) -> np.ndarray:
    """Formant-ish noise. Meaningless as speech, representative as workload."""
    rng = np.random.default_rng(0)
    t = np.arange(int(16000 * seconds)) / 16000.0
    sig = sum(np.sin(2 * np.pi * f * t) * a for f, a in ((120, 0.4), (440, 0.25), (1800, 0.12)))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2.5 * t)
    return ((sig * envelope) + 0.02 * rng.standard_normal(t.size)).astype(np.float32) * 0.3


def bench(label: str, cfg: Config, audio: np.ndarray, runs: int) -> tuple[float, str] | None:
    from onscreencaption.asr.whisper_npu import WhisperNpu

    try:
        t0 = time.perf_counter()
        backend = WhisperNpu(cfg.whisper, cfg.npu)
        load_s = time.perf_counter() - t0
    except Exception as exc:
        print(f"{label:<10} unavailable: {exc}")
        return None

    backend.transcribe(audio[:16000])  # warm the graph
    times = []
    text = ""
    for _ in range(runs):
        t0 = time.perf_counter()
        result = backend.transcribe(audio)
        times.append(time.perf_counter() - t0)
        text = result.text
    median = statistics.median(times)
    rtf = median / (audio.size / 16000)
    print(
        f"{label:<10} load {load_s:5.1f}s | median {median:6.3f}s "
        f"| RTF {rtf:5.3f} | best {min(times):.3f}s"
    )
    backend.close()
    return median, text


def main() -> int:
    setup("WARNING")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav", type=Path, help="16 kHz mono wav to transcribe")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--seconds", type=float, default=10.0)
    args = p.parse_args()

    audio = load_wav(args.wav) if args.wav else synthetic(args.seconds)
    print(f"audio: {audio.size / 16000:.1f}s, {args.runs} runs\n")
    print(f"{'target':<10} {'timings'}")
    print("-" * 72)

    cfg = Config.load()
    cfg.npu.device = "npu"
    npu = bench("NPU", cfg, audio, args.runs)

    cfg_cpu = Config.load()
    cfg_cpu.npu.device = "cpu"
    cpu = bench("CPU", cfg_cpu, audio, args.runs)

    if npu and cpu:
        print(f"\nspeedup: {cpu[0] / npu[0]:.2f}x")
        if npu[1].strip() != cpu[1].strip():
            print("\nNOTE: NPU and CPU produced different text (fp16 vs fp32 rounding):")
            print(f"  NPU: {npu[1]}")
            print(f"  CPU: {cpu[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
