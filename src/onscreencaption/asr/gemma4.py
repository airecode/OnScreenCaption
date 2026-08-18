"""Gemma 4 E4B as the transcriber, through llama.cpp's OpenAI-compatible server.

google/gemma-4-E4B-it is natively any-to-any: its ~300M-parameter audio encoder
takes speech directly, so there is no separate ASR stage. It is reached over
HTTP rather than loaded in-process because llama.cpp is what actually runs the
`mmproj` audio projector well on Windows-on-ARM, and keeping it in its own
process means a slow generation can never stall audio capture.

Being an LLM rather than a dedicated ASR model, it is slower than the NPU path
but understands context - it punctuates properly, gets proper nouns and jargon
right, and can translate in the same pass. `hybrid` mode exploits exactly that.
"""

from __future__ import annotations

import base64
import io
import json
import subprocess
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

from ..config import Gemma4Config
from ..log import get
from .base import AsrBackend, Transcript

log = get("gemma4")

TRANSCRIBE_PROMPT = (
    "Transcribe the speech in this audio verbatim. "
    "Output only the transcript, with normal punctuation and capitalisation. "
    "Do not add commentary, speaker labels, timestamps, or quotation marks. "
    "If the audio contains no intelligible speech, output nothing at all."
)

TRANSLATE_PROMPT = (
    "This is the transcript of the attached audio:\n"
    "---\n{text}\n---\n"
    "Listen to the audio and translate what is said into {language}. "
    "Translate the meaning naturally rather than word by word. "
    "Output only the translation, with no commentary, no romanisation, no "
    "notes, and no quotation marks. "
    "If the audio contains no intelligible speech, output nothing at all."
)

REFINE_PROMPT = (
    "A fast speech recogniser produced this draft transcript of the audio:\n"
    "---\n{draft}\n---\n"
    "Listen to the audio and output the corrected transcript. Fix misheard "
    "words, proper nouns, technical terms, punctuation and capitalisation. "
    "Keep it verbatim - do not summarise, translate, or add anything. "
    "Output only the corrected transcript."
)


def encode_wav(audio: np.ndarray, rate: int = 16000) -> bytes:
    """float32 mono in [-1, 1] -> 16-bit PCM WAV bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class Gemma4Backend(AsrBackend):
    name = "gemma4"
    supports_refine = True
    supports_translation = True

    def __init__(self, cfg: Gemma4Config):
        self.cfg = cfg
        self.base_url = cfg.server_url.rstrip("/")
        self._proc: subprocess.Popen | None = None
        self._model_id = "gemma-4-e4b"
        self._ensure_server()

    # -- server lifecycle --------------------------------------------------- #

    def _ensure_server(self) -> None:
        if self._health():
            log.info("using llama-server already running at %s", self.base_url)
            self._model_id = self._discover_model() or self._model_id
            return
        if not self.cfg.server_bin:
            raise RuntimeError(
                f"no llama-server at {self.base_url} and gemma4.server_bin is unset.\n"
                "Either start it yourself:\n"
                f"  llama-server -m {self.cfg.model_path} --mmproj {self.cfg.mmproj_path} "
                "--host 127.0.0.1 --port 8080\n"
                "or set gemma4.server_bin in config.toml so On Screen Caption starts it."
            )
        self._spawn_server()
        self._model_id = self._discover_model() or self._model_id

    def _spawn_server(self) -> None:
        binary = Path(self.cfg.server_bin)
        model = Path(self.cfg.model_path)
        mmproj = Path(self.cfg.mmproj_path)
        for label, p in (("server_bin", binary), ("model_path", model), ("mmproj_path", mmproj)):
            if not p.is_file():
                raise FileNotFoundError(f"gemma4.{label} does not exist: {p}")

        port = self.base_url.rsplit(":", 1)[-1]
        cmd = [
            str(binary),
            "-m", str(model),
            "--mmproj", str(mmproj),
            "-c", str(self.cfg.n_ctx),
            "--host", "127.0.0.1",
            "--port", port,
        ]
        if self.cfg.n_threads:
            cmd += ["-t", str(self.cfg.n_threads)]
        cmd += list(self.cfg.extra_args)

        log.info("starting llama-server: %s", " ".join(cmd))
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

        deadline = time.time() + self.cfg.startup_timeout_s
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self._proc.returncode} during startup"
                )
            if self._health():
                log.info("llama-server ready")
                return
            time.sleep(1.0)
        self.close()
        raise TimeoutError(
            f"llama-server did not become ready within {self.cfg.startup_timeout_s:.0f}s"
        )

    def _health(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _discover_model(self) -> str | None:
        try:
            with urllib.request.urlopen(f"{self.base_url}/v1/models", timeout=5.0) as resp:
                data = json.loads(resp.read())
            return data["data"][0]["id"]
        except Exception:
            return None

    # -- inference ---------------------------------------------------------- #

    def warmup(self) -> None:
        # 0.5 s of silence: loads the projector and fills the KV cache warm path.
        self._complete(TRANSCRIBE_PROMPT, np.zeros(8000, dtype=np.float32), max_tokens=8)
        log.info("warmup complete")

    def transcribe(self, audio: np.ndarray, *, partial: bool = False) -> Transcript:
        if partial:
            # Generation is far slower than the partial cadence; running it here
            # would only queue up results that are stale before they arrive.
            return Transcript("", source=self.name)
        t0 = time.perf_counter()
        text = self._complete(TRANSCRIBE_PROMPT, audio)
        return Transcript(_clean(text), source=self.name, latency_s=time.perf_counter() - t0)

    def refine(self, audio: np.ndarray, draft: str) -> Transcript:
        if not draft.strip():
            return self.transcribe(audio)
        t0 = time.perf_counter()
        prompt = REFINE_PROMPT.format(draft=draft.strip())
        text = self._complete(prompt, audio)
        return Transcript(
            _clean(text) or draft,
            source=self.name,
            latency_s=time.perf_counter() - t0,
            refined=True,
        )

    def translate(self, audio: np.ndarray, text: str, language: str) -> Transcript:
        if not language or not text.strip():
            return Transcript("", source=self.name)
        t0 = time.perf_counter()
        prompt = TRANSLATE_PROMPT.format(text=text.strip(), language=language)
        out = _clean(self._complete(prompt, audio))
        # A "translation" identical to the source means the speech was already
        # in the target language; showing the same line twice is just noise.
        if out.strip().casefold() == text.strip().casefold():
            out = ""
        return Transcript(out, source=self.name, latency_s=time.perf_counter() - t0)

    def _complete(self, prompt: str, audio: np.ndarray, max_tokens: int | None = None) -> str:
        payload = {
            "model": self._model_id,
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(encode_wav(audio)).decode("ascii"),
                                "format": "wav",
                            },
                        },
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout_s) as resp:
                body = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:400]
            log.error("llama-server HTTP %s: %s", exc.code, detail)
            return ""
        except Exception as exc:
            log.error("llama-server request failed: %s", exc)
            return ""
        try:
            return body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            log.error("unexpected response shape: %s", str(body)[:300])
            return ""

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def describe(self) -> str:
        extra = f" +{self.cfg.target_language}" if self.cfg.target_language else ""
        return f"Gemma 4 E4B{extra}"


def _clean(text: str) -> str:
    """LLMs like to wrap answers in quotes or refuse politely. Strip both."""
    out = (text or "").strip()
    for fence in ("```", '"""'):
        if out.startswith(fence) and out.endswith(fence) and len(out) > 2 * len(fence):
            out = out[len(fence) : -len(fence)].strip()
    if len(out) >= 2 and out[0] in "\"'" and out[-1] == out[0]:
        out = out[1:-1].strip()
    low = out.lower()
    if not out or low.startswith(("i'm sorry", "i am sorry", "i cannot", "there is no speech")):
        return ""
    return out
