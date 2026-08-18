"""Turns a continuous 16 kHz stream into utterance-sized segments.

An adaptive-threshold energy gate. It runs on 20 ms frames and tracks the
background level with a slow one-sided average, so it settles on whatever the
machine is currently playing rather than a fixed dB threshold.

Two kinds of events come out:

* ``partial`` - the segment so far, emitted every ~1 s while someone is still
  talking. Drives the live caption.
* ``final``   - the completed segment once speech stops (or the length cap
  trips). Drives the settled caption and any refinement pass.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from .config import VadConfig
from .log import get

log = get("segmenter")

SAMPLE_RATE = 16000


@dataclass
class Segment:
    #: Stable id shared by every partial and the final of one utterance.
    seg_id: int
    kind: Literal["partial", "final"]
    audio: np.ndarray  # float32 mono @ 16 kHz
    #: Seconds of audio seen since capture began, at the segment's start.
    start_s: float

    @property
    def duration_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE


class Segmenter:
    def __init__(self, cfg: VadConfig, on_segment: Callable[[Segment], None]):
        self.cfg = cfg
        self.on_segment = on_segment

        self.frame_len = int(SAMPLE_RATE * cfg.frame_ms / 1000)
        self._preroll_frames = max(1, int(cfg.preroll_ms / cfg.frame_ms))
        self._silence_frames = max(1, int(cfg.silence_ms / cfg.frame_ms))
        self._max_samples = int(cfg.max_segment_s * SAMPLE_RATE)
        self._min_samples = int(cfg.min_segment_s * SAMPLE_RATE)
        self._partial_samples = int(cfg.partial_interval_s * SAMPLE_RATE)

        self._pending = np.zeros(0, dtype=np.float32)   # not yet framed
        self._preroll: list[np.ndarray] = []            # ring of pre-trigger frames
        self._voiced: list[np.ndarray] = []             # frames in the open segment
        self._noise = cfg.min_rms                       # running background level
        self._speech_run = 0
        self._silence_run = 0
        self._active = False
        self._ids = itertools.count(1)
        self._seg_id = 0
        self._samples_seen = 0
        self._seg_start_s = 0.0
        self._last_partial_len = 0

    # -- public ------------------------------------------------------------ #

    def feed(self, audio: np.ndarray) -> None:
        self._pending = (
            audio.astype(np.float32, copy=False)
            if self._pending.size == 0
            else np.concatenate([self._pending, audio])
        )
        n = self._pending.size // self.frame_len
        if n == 0:
            return
        usable = n * self.frame_len
        frames = self._pending[:usable].reshape(n, self.frame_len)
        self._pending = self._pending[usable:]
        for frame in frames:
            self._process(frame)

    def flush(self) -> None:
        """Close any open segment, e.g. when the user stops listening."""
        if self._active:
            self._close()

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._preroll.clear()
        self._voiced.clear()
        self._active = False
        self._speech_run = self._silence_run = 0
        self._last_partial_len = 0

    @property
    def noise_floor(self) -> float:
        return self._noise

    # -- internals --------------------------------------------------------- #

    def _process(self, frame: np.ndarray) -> None:
        self._samples_seen += frame.size
        rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)) + 1e-12)

        is_speech = rms > max(self.cfg.min_rms, self._noise * self.cfg.open_ratio)
        still_speech = rms > max(self.cfg.min_rms * 0.6, self._noise * self.cfg.close_ratio)

        # Track the background only while the gate is shut, and let it rise
        # slowly / fall quickly so a burst of music does not deafen the detector.
        if not self._active and not is_speech:
            alpha = 0.06 if rms > self._noise else 0.35
            self._noise = (1 - alpha) * self._noise + alpha * rms
            self._noise = max(self._noise, 1e-5)

        if not self._active:
            self._preroll.append(frame)
            if len(self._preroll) > self._preroll_frames:
                self._preroll.pop(0)
            self._speech_run = self._speech_run + 1 if is_speech else 0
            if self._speech_run >= self.cfg.open_frames:
                self._open()
            return

        self._voiced.append(frame)
        self._silence_run = 0 if still_speech else self._silence_run + 1

        if self._silence_run >= self._silence_frames:
            self._close()
            return

        voiced_samples = len(self._voiced) * self.frame_len
        if voiced_samples >= self._max_samples:
            log.debug("segment %d hit the length cap, forcing a flush", self._seg_id)
            self._close(force=True)
            return

        if voiced_samples - self._last_partial_len >= self._partial_samples:
            self._last_partial_len = voiced_samples
            self._emit("partial")

    def _open(self) -> None:
        self._active = True
        self._seg_id = next(self._ids)
        self._voiced = list(self._preroll)
        self._preroll = []
        self._silence_run = 0
        self._speech_run = 0
        self._last_partial_len = 0
        consumed = len(self._voiced) * self.frame_len
        self._seg_start_s = (self._samples_seen - consumed) / SAMPLE_RATE

    def _close(self, force: bool = False) -> None:
        # Trailing silence carries no information and only slows ASR down.
        keep = self._voiced
        if not force and self._silence_run > 1:
            keep = self._voiced[: -(self._silence_run - 1)]
        audio = np.concatenate(keep) if keep else np.zeros(0, dtype=np.float32)

        if audio.size >= self._min_samples:
            self.on_segment(
                Segment(self._seg_id, "final", audio, self._seg_start_s)
            )
        self._active = False
        self._voiced = []
        self._preroll = []
        self._silence_run = 0
        self._speech_run = 0
        self._last_partial_len = 0

        if force:
            # Reopen immediately so a long monologue keeps captioning without a gap.
            self._open()

    def _emit(self, kind: Literal["partial", "final"]) -> None:
        if not self._voiced:
            return
        audio = np.concatenate(self._voiced)
        if audio.size < self._min_samples:
            return
        self.on_segment(Segment(self._seg_id, kind, audio, self._seg_start_s))
