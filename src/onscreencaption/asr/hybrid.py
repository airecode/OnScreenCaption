"""Hybrid: NPU Whisper draws the caption, Gemma 4 E4B corrects it.

The two engines have complementary failure modes. Whisper-on-Hexagon answers in
well under a second but mangles proper nouns and technical vocabulary and
punctuates poorly. Gemma 4 E4B hears the same audio with a language model
behind it and fixes exactly those things - but takes seconds, which is far too
slow to lead with.

So Whisper's text goes on screen the moment it exists, and Gemma 4's correction
replaces it in place a beat later. The caption is never blocked on the slow
engine, and the version you end up reading is the better one.
"""

from __future__ import annotations

import numpy as np

from ..log import get
from .base import AsrBackend, Transcript

log = get("hybrid")


class HybridBackend(AsrBackend):
    name = "hybrid"
    supports_refine = True

    def __init__(self, fast: AsrBackend, slow: AsrBackend):
        self.fast = fast
        self.slow = slow
        self.supports_translation = slow.supports_translation

    def warmup(self) -> None:
        self.fast.warmup()
        self.slow.warmup()

    def transcribe(self, audio: np.ndarray, *, partial: bool = False) -> Transcript:
        return self.fast.transcribe(audio, partial=partial)

    def refine(self, audio: np.ndarray, draft: str) -> Transcript:
        result = self.slow.refine(audio, draft)
        if result and _diverged(draft, result.text):
            log.debug("refined %r -> %r", draft, result.text)
        return result

    def translate(self, audio: np.ndarray, text: str, language: str) -> Transcript:
        return self.slow.translate(audio, text, language)

    def close(self) -> None:
        self.fast.close()
        self.slow.close()

    def describe(self) -> str:
        return f"{self.fast.describe()} + {self.slow.describe()}"


def _diverged(a: str, b: str) -> bool:
    return a.strip().casefold() != b.strip().casefold()
