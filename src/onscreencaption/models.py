"""The Whisper checkpoints On Screen Caption knows how to fetch and switch between.

One registry, imported by the downloader, the CLI and the GUI, so a model name
means the same thing everywhere and adding one is a single-line change.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import MODELS_DIR

#: Files that must be present for a checkpoint to be usable.
REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "onnx/encoder_model.onnx",
    "onnx/decoder_model_merged.onnx",
)


@dataclass(frozen=True)
class WhisperModel:
    name: str
    repo: str
    multilingual: bool
    approx_mb: int
    note: str

    @property
    def dir_name(self) -> str:
        return self.repo.split("/")[-1]

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.dir_name

    #: What to write into config.toml's whisper.model_dir.
    @property
    def config_dir(self) -> str:
        return f"models/{self.dir_name}"

    def installed(self) -> bool:
        if not all((self.path / f).is_file() for f in REQUIRED_FILES):
            return False
        return all(self._weights_present(f) for f in REQUIRED_FILES
                   if f.endswith(".onnx"))

    def _weights_present(self, rel: str) -> bool:
        """Guard against a graph whose external weights never arrived.

        ONNX splits models over the 2 GB protobuf limit into a small graph file
        plus a <name>.onnx_data blob. Downloading only the graph leaves a few
        hundred KB that passes an is_file() check and then fails at inference,
        so treat a suspiciously small .onnx with no companion as not installed.
        """
        onnx = self.path / rel
        if (self.path / (rel + "_data")).is_file():
            return True
        return onnx.stat().st_size > 10 * 1024 * 1024

    def label(self) -> str:
        kind = "multilingual" if self.multilingual else "English only"
        state = "installed" if self.installed() else f"~{self.approx_mb} MB download"
        return f"{self.name}  -  {kind}, {self.note}  ({state})"


MODELS: tuple[WhisperModel, ...] = (
    WhisperModel("base", "onnx-community/whisper-base-ONNX", True, 290,
                 "fast, weak on Chinese"),
    WhisperModel("small", "onnx-community/whisper-small-ONNX", True, 930,
                 "good accuracy, ~0.14x real time"),
    WhisperModel("large-v3-turbo", "onnx-community/whisper-large-v3-turbo-ONNX", True, 3200,
                 "most accurate, ~0.55x real time"),
)

BY_NAME = {m.name: m for m in MODELS}
DEFAULT = "small"


def get(name: str) -> WhisperModel:
    try:
        return BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown model {name!r}; choose from {', '.join(BY_NAME)}"
        ) from None


def from_dir(model_dir: str | Path) -> WhisperModel | None:
    """Reverse-lookup: which registry entry does this model_dir point at?"""
    want = Path(model_dir).name.lower()
    for m in MODELS:
        if m.dir_name.lower() == want:
            return m
    return None


def installed() -> list[WhisperModel]:
    return [m for m in MODELS if m.installed()]
