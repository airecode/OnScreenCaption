"""Capture stage: whatever your speakers are playing, as 16 kHz mono float32.

The WASAPI side lives in `wasapi.py` (see its module docstring for why it is
hand-written rather than a library). This module owns the parts above it:
picking a device, downmixing to mono, and rate-converting to the 16 kHz every
speech model expects.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from .config import AudioConfig
from .log import get

log = get("capture")

TARGET_RATE = 16000


# --------------------------------------------------------------------------- #
# Resampling
# --------------------------------------------------------------------------- #

def _design_lowpass(num_taps: int, cutoff_norm: float) -> np.ndarray:
    """Windowed-sinc FIR. `cutoff_norm` is cycles/sample (0.5 == Nyquist)."""
    n = np.arange(num_taps) - (num_taps - 1) / 2.0
    h = 2 * cutoff_norm * np.sinc(2 * cutoff_norm * n)
    h *= np.blackman(num_taps)
    return (h / h.sum()).astype(np.float32)


class Resampler:
    """Streaming rate conversion to 16 kHz, stateful across blocks.

    Integer decimation (48k, 32k) goes through an anti-alias FIR. Anything else
    (44.1k and friends) is band-limited then linearly interpolated, which is
    plenty for speech features.
    """

    def __init__(self, src_rate: int, dst_rate: int = TARGET_RATE):
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._tail = np.zeros(0, dtype=np.float32)
        # Absolute index (in filtered-stream coordinates) of the next filtered
        # sample this object has not yet emitted. Keeping it absolute is what
        # makes the phase survive block boundaries.
        self._n_filtered = 0
        self._prev = np.zeros(0, dtype=np.float32)
        self._pos = 0.0  # next output position, fractional path only

        if src_rate == dst_rate:
            self.factor = 1
            self._fir = None
        elif src_rate % dst_rate == 0:
            self.factor = src_rate // dst_rate
            # Cut at 0.9 * (Nyquist / factor) to leave a small transition band.
            self._fir = _design_lowpass(64 * self.factor + 1, 0.45 / self.factor)
        else:
            self.factor = 0  # signals the fractional path
            self._fir = _design_lowpass(129, 0.45 * dst_rate / src_rate)

    def reset(self) -> None:
        self._tail = np.zeros(0, dtype=np.float32)
        self._prev = np.zeros(0, dtype=np.float32)
        self._n_filtered = 0
        self._pos = 0.0

    def __call__(self, mono: np.ndarray) -> np.ndarray:
        mono = np.asarray(mono, dtype=np.float32).ravel()
        if self._fir is None:
            return mono
        if mono.size == 0:
            return mono

        # Overlap-save: keep the filter's tail so block edges do not click.
        buf = np.concatenate([self._tail, mono])
        ntaps = self._fir.size
        if buf.size < ntaps:
            self._tail = buf
            return np.zeros(0, dtype=np.float32)

        filtered = np.convolve(buf, self._fir, mode="valid").astype(np.float32)
        # 'valid' consumed one input sample per output sample; retain the rest
        # so the next block continues the same infinite convolution.
        self._tail = buf[filtered.size :]
        first = self._n_filtered  # absolute index of filtered[0]
        self._n_filtered += filtered.size

        if self.factor:
            # Emit every Nth sample of the *absolute* filtered stream.
            start = (-first) % self.factor
            return filtered[start :: self.factor]

        # Fractional rates: interpolate at absolute positions. One sample of
        # history is carried so an output landing between blocks still has a
        # left neighbour to interpolate from.
        stream = np.concatenate([self._prev, filtered])
        base = first - self._prev.size  # absolute index of stream[0]
        self._prev = stream[-1:].copy()
        step = self.src_rate / self.dst_rate
        last_pos = base + stream.size - 1
        n_out = int(np.floor((last_pos - self._pos) / step)) + 1 if last_pos >= self._pos else 0
        if n_out <= 0:
            return np.zeros(0, dtype=np.float32)
        idx = self._pos + step * np.arange(n_out)
        out = np.interp(idx - base, np.arange(stream.size), stream).astype(np.float32)
        self._pos += step * n_out
        return out


# --------------------------------------------------------------------------- #
# Device discovery
# --------------------------------------------------------------------------- #

def list_devices() -> list[dict]:
    """Active render endpoints. Every one of these can be captured in loopback."""
    from .wasapi import list_render_devices

    return list_render_devices()


# --------------------------------------------------------------------------- #
# Capture thread
# --------------------------------------------------------------------------- #

class LoopbackCapture:
    """Pumps system audio into `on_audio(np.float32 mono @ 16 kHz)`."""

    def __init__(self, cfg: AudioConfig, on_audio: Callable[[np.ndarray], None]):
        self.cfg = cfg
        self.on_audio = on_audio
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self.device_name = ""

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="onscreencaption-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    @property
    def error(self) -> BaseException | None:
        return self._error

    def _run(self) -> None:
        try:
            self._capture_loop()
        except BaseException as exc:  # surfaced by the pipeline
            self._error = exc
            log.error("capture stopped: %s", exc)

    def _capture_loop(self) -> None:
        from .wasapi import LoopbackStream

        # The stream must be opened on this thread: COM apartments and the
        # IAudioClient are both thread-affine.
        with LoopbackStream(self.cfg.device) as stream:
            self.device_name = stream.device_name
            # The audio engine dictates the rate in shared mode; cfg.capture_rate
            # is only a hint, so trust what the endpoint actually reports.
            resampler = Resampler(stream.sample_rate, TARGET_RATE)
            if stream.sample_rate != self.cfg.capture_rate:
                log.info(
                    "endpoint runs at %d Hz (config said %d); resampling from the real rate",
                    stream.sample_rate, self.cfg.capture_rate,
                )
            poll = max(0.005, self.cfg.block_frames / max(stream.sample_rate, 1) / 2)

            last_emit = time.monotonic()
            while not self._stop.is_set():
                block = stream.read()
                now = time.monotonic()

                if block.shape[0] == 0:
                    # An idle endpoint produces no packets at all - not even
                    # silent ones. Left alone that stalls the timeline: the VAD
                    # counts trailing silence in frames it is given, so an
                    # utterance that ends when playback stops would never be
                    # closed and the last caption would never settle. Feed the
                    # gap in as real silence.
                    gap = now - last_emit
                    if gap >= 0.1:
                        self.on_audio(np.zeros(int(gap * TARGET_RATE), dtype=np.float32))
                        last_emit = now
                    time.sleep(poll)
                    continue

                mono = block.mean(axis=1) if block.ndim == 2 else block
                chunk = resampler(mono.astype(np.float32, copy=False))
                if chunk.size:
                    self.on_audio(chunk)
                last_emit = now
                time.sleep(poll)
