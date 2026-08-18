"""Thread wiring.

    capture thread  -> segmenter -> work queue
    asr thread      -> fast transcribe                  -> ui queue
    polish thread   -> slow correction, then translation -> ui queue
    Tk main thread  -> drains ui queue, draws

The work queue is not a plain Queue: partials are *replaceable*. If the ASR is
still busy when a newer partial for the same utterance arrives, the older one is
dropped rather than queued, because showing it would be showing the past. Finals
are never dropped.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque

import numpy as np

from .asr import AsrBackend, build
from .capture import LoopbackCapture
from .config import Config
from .log import get
from .overlay import CaptionOverlay
from .segmenter import Segment, Segmenter

log = get("pipeline")


class WorkQueue:
    """Finals queue up; partials collapse to the newest one per segment."""

    def __init__(self, max_finals: int = 8):
        self._finals: deque[Segment] = deque(maxlen=max_finals)
        self._partial: Segment | None = None
        self._cv = threading.Condition()
        self._closed = False
        self.dropped_partials = 0

    def put(self, seg: Segment) -> None:
        with self._cv:
            if seg.kind == "final":
                if len(self._finals) == self._finals.maxlen:
                    log.warning("ASR cannot keep up; dropping the oldest pending segment")
                self._finals.append(seg)
            else:
                if self._partial is not None:
                    self.dropped_partials += 1
                self._partial = seg
            self._cv.notify()

    def get(self, timeout: float = 0.25) -> Segment | None:
        with self._cv:
            if not self._finals and self._partial is None and not self._closed:
                self._cv.wait(timeout)
            if self._finals:
                return self._finals.popleft()   # finals win: they are the record
            seg, self._partial = self._partial, None
            return seg

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ui_queue: queue.Queue[dict] = queue.Queue()
        self.work = WorkQueue()
        self.refine_queue: queue.Queue[tuple[int, np.ndarray, str] | None] = queue.Queue(maxsize=4)

        self.listening = True
        self._stop = threading.Event()
        self.backend: AsrBackend | None = None
        self.overlay: CaptionOverlay | None = None
        self._translating = False
        self._needs_polish = False

        self.segmenter = Segmenter(cfg.vad, self._on_segment)
        self.capture = LoopbackCapture(cfg.audio, self._on_audio)
        self._threads: list[threading.Thread] = []

    # -- callbacks from the capture thread ---------------------------------- #

    def _on_audio(self, chunk: np.ndarray) -> None:
        if self.listening:
            self.segmenter.feed(chunk)

    def _on_segment(self, seg: Segment) -> None:
        self.work.put(seg)

    # -- worker threads ------------------------------------------------------ #

    def _asr_worker(self) -> None:
        assert self.backend is not None
        while not self._stop.is_set():
            seg = self.work.get()
            if seg is None:
                continue
            try:
                result = self.backend.transcribe(seg.audio, partial=(seg.kind == "partial"))
            except Exception:
                log.exception("transcription failed")
                continue

            if result.text:
                self.ui_queue.put(
                    {
                        "type": "caption",
                        "seg_id": seg.seg_id,
                        "text": result.text,
                        "final": seg.kind == "final",
                    }
                )
                if result.translation:
                    self.ui_queue.put(
                        {
                            "type": "translation",
                            "seg_id": seg.seg_id,
                            "text": result.translation,
                        }
                    )
                log.debug(
                    "%s seg=%d %.2fs audio -> %.2fs compute | %s",
                    seg.kind, seg.seg_id, seg.duration_s, result.latency_s, result.text,
                )

            if seg.kind == "final" and result.text and self._needs_polish:
                try:
                    self.refine_queue.put_nowait((seg.seg_id, seg.audio, result.text))
                except queue.Full:
                    log.debug("polish queue full; keeping the fast transcript for seg %d", seg.seg_id)

    def _polish_worker(self) -> None:
        """The slow second pass: correct the transcript, then translate it.

        Both steps publish as soon as they finish, so a correction is not held
        hostage to a translation that takes another few seconds.
        """
        assert self.backend is not None
        while not self._stop.is_set():
            try:
                item = self.refine_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            seg_id, audio, draft = item
            text = draft

            if self.backend.supports_refine:
                try:
                    result = self.backend.refine(audio, draft)
                except Exception:
                    log.exception("refinement failed")
                else:
                    if result.text and result.text.strip() != draft.strip():
                        text = result.text
                        self.ui_queue.put(
                            {
                                "type": "caption",
                                "seg_id": seg_id,
                                "text": text,
                                "final": True,
                                "refined": True,
                            }
                        )

            if self._translating:
                lang = self.cfg.gemma4.target_language
                try:
                    result = self.backend.translate(audio, text, lang)
                except Exception:
                    log.exception("translation failed")
                    continue
                if result.text:
                    log.debug("translated seg=%d (%.2fs) -> %s", seg_id, result.latency_s, result.text)
                    self.ui_queue.put(
                        {"type": "translation", "seg_id": seg_id, "text": result.text}
                    )

    # -- lifecycle ----------------------------------------------------------- #

    def start(self) -> None:
        log.info("loading backend %r ...", self.cfg.backend)
        t0 = time.perf_counter()
        self.backend = build(self.cfg)
        self.backend.warmup()
        log.info("%s ready in %.1fs", self.backend.describe(), time.perf_counter() - t0)

        wanted_language = self.cfg.gemma4.target_language.strip()
        self._translating = bool(wanted_language) and self.backend.supports_translation
        if wanted_language and not self._translating:
            # Say what is actually active, not what was configured: with
            # backend="hybrid" and Gemma 4 unreachable, "the hybrid backend
            # cannot translate" reads as nonsense when hybrid is exactly what
            # was asked for. The real cause is the engine that fell back.
            log.warning(
                "translation into %r requested, but the active backend (%s) cannot "
                "translate - transcripts only. Translation needs Gemma 4: fetch it with "
                "`python tools/fetch_models.py gemma4`, then run llama-server (or set "
                "gemma4.server_bin in config.toml so On Screen Caption starts it).",
                wanted_language, self.backend.describe(),
            )
        self._needs_polish = self.backend.supports_refine or self._translating

        self.capture.start()
        self._spawn(self._asr_worker, "onscreencaption-asr")
        if self._needs_polish:
            self._spawn(self._polish_worker, "onscreencaption-polish")

        label = self.backend.describe()
        if self._translating:
            label += f" -> {wanted_language}"
        self.ui_queue.put({"type": "status", "text": f"onscreencaption - {label}", "ttl": 6.0})

    def _spawn(self, target, name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def toggle_listen(self) -> None:
        self.listening = not self.listening
        if not self.listening:
            self.segmenter.flush()
            self.segmenter.reset()
        self.ui_queue.put(
            {"type": "status", "text": "listening" if self.listening else "paused", "ttl": 2.5}
        )
        log.info("listening=%s", self.listening)

    def stop(self) -> None:
        self._stop.set()
        self.work.close()
        try:
            self.refine_queue.put_nowait(None)
        except queue.Full:
            pass
        self.capture.stop()
        for t in self._threads:
            t.join(timeout=2.0)
        if self.backend is not None:
            self.backend.close()

    def check_capture(self) -> None:
        """Surface a dead capture thread instead of showing a frozen caption."""
        err = self.capture.error
        if err is not None:
            self.ui_queue.put({"type": "status", "text": f"audio error: {err}", "ttl": 30.0})
            self.capture._error = None
