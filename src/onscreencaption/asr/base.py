"""Backend contract shared by every ASR implementation."""

from __future__ import annotations

import abc
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Transcript:
    text: str
    #: Which engine produced it - shown in the status line, and used by the
    #: overlay to decide whether a later result may overwrite an earlier one.
    source: str = ""
    #: Wall-clock seconds spent inside the model.
    latency_s: float = 0.0
    #: Set when a slower engine has replaced a faster engine's draft.
    refined: bool = False
    #: English rendering of `text`, shown on its own line beneath it. Only
    #: filled when the backend was asked for both at once.
    translation: str = ""
    meta: dict = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.text.strip())


class AsrBackend(abc.ABC):
    """Stateless transcriber over a chunk of 16 kHz mono float32 audio."""

    name: str = "asr"
    #: When true the pipeline runs a second, slower pass over finished segments
    #: and replaces the caption in place with the result.
    supports_refine: bool = False
    #: When true the backend can produce a translation line for a finished
    #: segment, shown underneath its transcript.
    supports_translation: bool = False

    @abc.abstractmethod
    def transcribe(self, audio: np.ndarray, *, partial: bool = False) -> Transcript:
        """Return the text for `audio`.

        `partial` marks a mid-utterance call: backends may trade accuracy for
        latency, or decline the work entirely by returning an empty Transcript.
        """

    def refine(self, audio: np.ndarray, draft: str) -> Transcript:
        """Optionally improve another backend's `draft`. Default: no-op."""
        return Transcript(draft, source=self.name)

    def translate(self, audio: np.ndarray, text: str, language: str) -> Transcript:
        """Translate a finished segment into `language`.

        Gets the audio as well as the transcript: hearing the speech resolves
        ambiguities that the text alone loses, such as tone and homophones.
        Default: not supported.
        """
        return Transcript("", source=self.name)

    def warmup(self) -> None:
        """Pay one-off compilation / allocation costs before the first caption."""

    def close(self) -> None:
        pass

    def describe(self) -> str:
        return self.name
