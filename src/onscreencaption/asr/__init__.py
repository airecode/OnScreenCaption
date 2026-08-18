"""ASR backend registry."""

from __future__ import annotations

from ..config import Config
from ..log import get
from .base import AsrBackend, Transcript

log = get("asr")

BACKENDS = ("npu", "gemma4", "hybrid")


def build(cfg: Config) -> AsrBackend:
    kind = cfg.backend.lower()
    if kind not in BACKENDS:
        raise ValueError(f"unknown backend {cfg.backend!r}; choose from {', '.join(BACKENDS)}")

    if kind == "npu":
        from .whisper_npu import WhisperNpu

        return WhisperNpu(cfg.whisper, cfg.npu, cache_dir=None)

    if kind == "gemma4":
        from .gemma4 import Gemma4Backend

        backend = Gemma4Backend(cfg.gemma4)
        backend.supports_refine = False
        return backend

    from .gemma4 import Gemma4Backend
    from .hybrid import HybridBackend
    from .whisper_npu import WhisperNpu

    fast = WhisperNpu(cfg.whisper, cfg.npu, cache_dir=None)

    # "hybrid" is the default backend, so most people meet it without having
    # set Gemma 4 up at all. That is an expected state, not a fault: say so once,
    # quietly, and carry on. A warning is reserved for Gemma 4 being configured
    # and still not working, which is the case actually worth investigating.
    if not _gemma_configured(cfg):
        log.info(
            "Gemma 4 not set up - transcripts only, no correction or translation "
            "(see [gemma4] in config.toml to enable)"
        )
        fast.supports_refine = False
        return fast

    try:
        slow = Gemma4Backend(cfg.gemma4)
    except Exception as exc:
        log.warning("Gemma 4 is configured but unavailable (%s); running NPU-only", exc)
        fast.supports_refine = False
        return fast
    return HybridBackend(fast, slow)


def _gemma_configured(cfg: Config) -> bool:
    """Has the user actually provisioned Gemma 4, in any of the valid ways?"""
    from pathlib import Path

    gcfg = cfg.gemma4
    if gcfg.server_bin and Path(gcfg.server_bin).is_file():
        return True
    if Path(gcfg.model_path).is_file():
        return True
    # Someone may be running llama-server themselves with a different model.
    import urllib.request

    try:
        with urllib.request.urlopen(f"{gcfg.server_url.rstrip('/')}/health", timeout=1.0) as r:
            return r.status == 200
    except Exception:
        return False


__all__ = ["AsrBackend", "Transcript", "build", "BACKENDS"]
