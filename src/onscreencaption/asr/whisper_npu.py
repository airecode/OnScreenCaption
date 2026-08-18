"""Whisper on the Snapdragon Hexagon NPU via ONNX Runtime's QNN execution provider.

Why Whisper here and not Gemma 4: QNN's HTP backend compiles a static graph
ahead of time. Whisper's encoder is a perfect fit - fixed [1, 80, 3000] input,
no KV cache, ~80% of the compute - so it offloads cleanly and runs at a small
fraction of the CPU's power draw. The autoregressive decoder has a sequence
length that grows every token, which HTP handles badly, so by default it stays
on the CPU (`npu.decoder_on_npu` flips that if you want to measure it).

That split is what makes the caption latency sit well under real time and
leaves the CPU free for the Gemma 4 pass in hybrid mode.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ..config import NpuConfig, WhisperConfig
from ..features import N_FRAMES, log_mel_spectrogram
from ..log import get
from .base import AsrBackend, Transcript
from .whisper_tokenizer import WhisperTokenizer

log = get("whisper-npu")

QNN_EP = "QNNExecutionProvider"


_qnn_registered: bool | None = None


def ensure_qnn_registered() -> bool:
    """Make the QNN execution provider visible to ONNX Runtime.

    `onnxruntime-qnn` 2.x is a *plugin* package, not a replacement for
    `onnxruntime`: it depends on it, installs its DLLs into a separate
    `onnxruntime_qnn/` directory, and registers nothing on import. Until
    `register_execution_provider_library` is called, `get_available_providers()`
    lists only CPU and asking for QNN just warns and silently falls back - which
    looks exactly like "the NPU isn't supported".
    """
    global _qnn_registered
    if _qnn_registered is not None:
        return _qnn_registered

    try:
        import onnxruntime as ort
    except ImportError:
        _qnn_registered = False
        return False

    if QNN_EP in ort.get_available_providers():
        _qnn_registered = True
        return True

    try:
        import onnxruntime_qnn as oq
    except ImportError:
        log.debug("onnxruntime-qnn is not installed; NPU unavailable")
        _qnn_registered = False
        return False

    try:
        ort.register_execution_provider_library(oq.get_ep_name(), oq.get_library_path())
    except Exception as exc:
        log.warning("could not register the QNN provider (%s); staying on CPU", exc)
        _qnn_registered = False
        return False

    _qnn_registered = QNN_EP in ort.get_available_providers()
    if _qnn_registered:
        log.info("registered %s from %s", oq.get_ep_name(), oq.__version__)
    return _qnn_registered


def qnn_backend_path(name: str) -> str:
    """Resolve a bare backend name like 'QnnHtp.dll' to the plugin's copy."""
    if os.path.isabs(name):
        return name
    try:
        import onnxruntime_qnn as oq
    except ImportError:
        return name
    candidate = os.path.join(oq.LIB_DIR_FULL_PATH, name)
    return candidate if os.path.isfile(candidate) else name


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort
    except ImportError:
        return []
    ensure_qnn_registered()
    return list(ort.get_available_providers())


def npu_available() -> bool:
    return ensure_qnn_registered()


def _qnn_hardware(kind: str = "NPU") -> list:
    """OrtEpDevice objects that QNN exposes for the given hardware type."""
    if not ensure_qnn_registered():
        return []
    import onnxruntime as ort

    try:
        want = getattr(ort.OrtHardwareDeviceType, kind)
        return [
            d for d in ort.get_ep_devices()
            if d.ep_name == QNN_EP and d.device.type == want
        ]
    except Exception:
        return []


def npu_devices() -> list[str]:
    """Human-readable list of QNN-backed hardware ORT can see."""
    if not ensure_qnn_registered():
        return []
    import onnxruntime as ort

    try:
        return [
            f"{d.ep_vendor} {str(d.device.type).rsplit('.', 1)[-1]}"
            for d in ort.get_ep_devices()
            if d.ep_name == QNN_EP
        ]
    except Exception:
        return []


class WhisperNpu(AsrBackend):
    name = "npu"

    def __init__(self, wcfg: WhisperConfig, ncfg: NpuConfig, cache_dir: Path | None = None):
        import onnxruntime as ort

        self.ort = ort
        self.wcfg = wcfg
        self.ncfg = ncfg
        self.model_dir = Path(wcfg.model_dir)
        self.cache_dir = Path(cache_dir) if cache_dir else self.model_dir / ".qnn-cache"

        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"{self.model_dir} not found - run `python tools/fetch_models.py whisper`"
            )

        self.tokenizer = WhisperTokenizer(self.model_dir)
        self.config = _read_json(self.model_dir / "config.json")
        self.gen_config = _read_json(self.model_dir / "generation_config.json")

        self.n_layers = int(self.config.get("decoder_layers", 6))
        self.n_heads = int(self.config.get("decoder_attention_heads", 8))
        d_model = int(self.config.get("d_model", 512))
        self.head_dim = d_model // self.n_heads
        self.n_mels = int(self.config.get("num_mel_bins", 80))

        want_npu = ncfg.device in ("npu", "auto") and npu_available()
        if ncfg.device == "npu" and not want_npu:
            raise RuntimeError(
                "npu.device is 'npu' but QNNExecutionProvider is not available. "
                "Install onnxruntime-qnn into an ARM64 Python (see setup.ps1)."
            )
        if ncfg.device == "auto" and not want_npu:
            log.warning(
                "no QNN provider available - running on CPU. "
                "Run `python -m onscreencaption --check` to see why."
            )

        onnx_dir = self.model_dir / "onnx"
        enc_path = onnx_dir / wcfg.encoder_file
        dec_path = onnx_dir / wcfg.decoder_file
        for p in (enc_path, dec_path):
            if not p.is_file():
                raise FileNotFoundError(f"missing {p}")

        # QNN can only take the graph if every dimension is known, so hand it a
        # shape-frozen copy. Without this the NPU sits idle no matter what the
        # provider list says.
        self.static_encoder = None
        if want_npu:
            self.static_encoder = make_static_encoder(
                enc_path, self.cache_dir / "encoder_model_static.onnx"
            )
            if self.static_encoder is None:
                want_npu = False

        self.encoder, self.encoder_ep = self._make_session(
            self.static_encoder or enc_path, use_npu=want_npu
        )
        self.decoder, self.decoder_ep = self._make_session(
            dec_path, use_npu=want_npu and ncfg.decoder_on_npu
        )

        self.enc_input = self.encoder.get_inputs()[0].name
        self.enc_output = self.encoder.get_outputs()[0].name
        self._dec_inputs = {i.name: i for i in self.decoder.get_inputs()}
        self._dec_outputs = [o.name for o in self.decoder.get_outputs()]
        self._has_cache_branch = "use_cache_branch" in self._dec_inputs
        self._has_cache_position = "cache_position" in self._dec_inputs
        self._suppress = self._build_suppress_mask()

        log.info(
            "whisper %s | encoder=%s decoder=%s | %d layers, %d mels",
            self.model_dir.name, self.encoder_ep, self.decoder_ep, self.n_layers, self.n_mels,
        )

    # -- session construction --------------------------------------------- #

    def _make_session(self, path: Path, use_npu: bool, session_options=None):
        ort = self.ort
        so = session_options
        if so is None:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3

        if not use_npu:
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            return sess, "CPU"

        qnn_opts = {
            # The plugin's DLL directory is not on the search path, so a bare
            # "QnnHtp.dll" would not resolve; hand QNN an absolute path.
            "backend_path": qnn_backend_path(self.ncfg.backend),
            "htp_performance_mode": self.ncfg.performance_mode,
            "htp_graph_finalization_optimization_mode": self.ncfg.graph_opt,
        }
        if self.ncfg.fp16:
            # Un-quantised exports are fp32; HTP runs them natively in fp16.
            qnn_opts["enable_htp_fp16_precision"] = "1"

        # How QNN gets attached matters. onnxruntime-qnn 2.x is a plugin EP, and
        # the legacy `providers=[("QNNExecutionProvider", opts), ...]` list does
        # NOT work for plugin EPs: ORT accepts it, warns that the provider is
        # "not in available provider names", and silently builds a CPU-only
        # session. Measured on this machine, that path yields
        # get_providers() == ['CPUExecutionProvider']. Selecting the hardware
        # explicitly through add_provider_for_devices is what actually engages
        # the Hexagon NPU.
        devices = _qnn_hardware("NPU")
        use_device_api = bool(devices) and hasattr(so, "add_provider_for_devices")
        if use_device_api:
            so.add_provider_for_devices(devices, qnn_opts)
            providers = None
        else:
            providers = [(QNN_EP, qnn_opts), "CPUExecutionProvider"]

        def _make(model_path: str):
            if providers is None:
                return ort.InferenceSession(model_path, so)
            return ort.InferenceSession(model_path, so, providers=providers)

        # Compiling a QNN context takes seconds. Cache the compiled binary next
        # to the model so only the first ever run pays for it.
        ctx_path = self.cache_dir / f"{path.stem}_ctx.onnx"
        if self.ncfg.context_cache and ctx_path.is_file():
            try:
                sess = _make(str(ctx_path))
                return sess, self._resolve_ep(sess)
            except Exception as exc:
                log.warning("cached QNN context %s unusable (%s); recompiling", ctx_path.name, exc)

        if self.ncfg.context_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            so.add_session_config_entry("ep.context_enable", "1")
            so.add_session_config_entry("ep.context_file_path", str(ctx_path))
            so.add_session_config_entry("ep.context_embed_mode", "0")

        t0 = time.perf_counter()
        try:
            sess = _make(str(path))
        except Exception as exc:
            log.warning("QNN session for %s failed (%s); falling back to CPU", path.name, exc)
            so_cpu = ort.SessionOptions()
            so_cpu.log_severity_level = 3
            sess = ort.InferenceSession(str(path), so_cpu, providers=["CPUExecutionProvider"])
            return sess, "CPU (QNN unavailable)"
        ep = self._resolve_ep(sess)
        log.info("%s -> %s in %.1fs", path.name, ep, time.perf_counter() - t0)
        return sess, ep

    def _resolve_ep(self, sess) -> str:
        # get_providers() only says which providers were *registered*. QNN can
        # be registered and still execute nothing, so this name is a claim, not
        # a measurement - verify_placement() below is the measurement.
        eps = sess.get_providers()
        return "NPU (QNN/HTP)" if QNN_EP in eps else "CPU"

    def verify_placement(self) -> dict[str, int]:
        """Count encoder nodes per execution provider, by profiling one run.

        The only way ORT will tell you where nodes actually ran. Used by
        --check and the benchmark; too costly to do on every start.
        """
        import json
        import os
        import tempfile

        so = self.ort.SessionOptions()
        so.graph_optimization_level = self.ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        so.enable_profiling = True
        so.profile_file_prefix = os.path.join(tempfile.gettempdir(), "oncap_prof")

        path = str(self.static_encoder or (self.model_dir / "onnx" / self.wcfg.encoder_file))
        sess, _ = self._make_session(Path(path), use_npu=self.encoder_ep.startswith("NPU"),
                                     session_options=so)
        feats = np.zeros((1, self.n_mels, N_FRAMES), dtype=np.float32)
        sess.run([sess.get_outputs()[0].name], {sess.get_inputs()[0].name: feats})
        prof = sess.end_profiling()

        counts: dict[str, int] = {}
        try:
            with open(prof, encoding="utf-8") as fh:
                for event in json.load(fh):
                    if event.get("cat") != "Node":
                        continue
                    ep = (event.get("args") or {}).get("provider")
                    if ep:
                        counts[ep] = counts.get(ep, 0) + 1
        finally:
            try:
                os.remove(prof)
            except OSError:
                pass
        return counts

    def _build_suppress_mask(self) -> np.ndarray | None:
        """Logit mask that kills special tokens, timestamps and known junk."""
        vocab = int(self.config.get("vocab_size", 51865))
        mask = np.zeros(vocab, dtype=bool)
        for tid in self.gen_config.get("suppress_tokens", []) or []:
            if 0 <= int(tid) < vocab:
                mask[int(tid)] = True
        ts = self.tokenizer.timestamp_begin
        if ts is not None and ts < vocab:
            mask[ts:] = True  # we always decode with <|notimestamps|>
        mask[self.tokenizer.sot] = True
        return mask if mask.any() else None

    # -- inference ---------------------------------------------------------- #

    def warmup(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))
        log.info("warmup complete")

    def transcribe(self, audio: np.ndarray, *, partial: bool = False) -> Transcript:
        t0 = time.perf_counter()
        mel = log_mel_spectrogram(audio, n_mels=self.n_mels, pad_to=N_FRAMES)
        feats = mel[None, :, :].astype(np.float32)

        enc_out = self.encoder.run([self.enc_output], {self.enc_input: feats})[0]
        # Partial captions are re-transcribed within a second, so cap their
        # decode length; a truncated live line is better than a late one.
        limit = 64 if partial else self.wcfg.max_new_tokens

        task = (self.wcfg.task or "transcribe").lower()
        both = task == "both"
        primary = "transcribe" if both else task

        ids = self._greedy_decode(enc_out, limit, task=primary)
        text = _clean(self.tokenizer.decode(ids).strip())

        translation = ""
        want_translation = both and text and (
            not partial or getattr(self.wcfg, "translate_partials", True)
        )
        if want_translation:
            # The encoder output is the expensive part and it is already in
            # hand, so the English pass is just a second decode over the same
            # tensor - measured at 0.09-0.21s for partial-length audio, well
            # inside the ~0.9s between partials. Doing it for partials too is
            # what keeps the translation row filled while someone is still
            # talking; without it that row is only occupied about a fifth of
            # the time, because translations would land only at end of speech.
            t_ids = self._greedy_decode(enc_out, limit, task="translate")
            translation = _clean(self.tokenizer.decode(t_ids).strip())
            # English audio translates to itself; one line is enough.
            if translation.casefold() == text.casefold():
                translation = ""

        return Transcript(
            text=text,
            translation=translation,
            source=self.name,
            latency_s=time.perf_counter() - t0,
            meta={"ep": self.encoder_ep, "tokens": len(ids)},
        )

    def _greedy_decode(
        self, enc_out: np.ndarray, max_new: int, task: str | None = None
    ) -> list[int]:
        prompt = self.tokenizer.sot_sequence(
            self.wcfg.language, task or self.wcfg.task, self.gen_config
        )
        eot = self.tokenizer.eot

        empty_dec = np.zeros((1, self.n_heads, 0, self.head_dim), dtype=np.float32)
        feeds: dict[str, np.ndarray] = {
            "input_ids": np.array([prompt], dtype=np.int64),
            "encoder_hidden_states": enc_out.astype(np.float32),
        }
        for layer in range(self.n_layers):
            for side in ("decoder", "encoder"):
                for kind in ("key", "value"):
                    feeds[f"past_key_values.{layer}.{side}.{kind}"] = empty_dec
        if self._has_cache_branch:
            feeds["use_cache_branch"] = np.array([False], dtype=bool)
        # Newer optimum exports (whisper-small and friends) also want the
        # absolute position of each token in the KV cache. The first call
        # consumes the whole prompt, so positions 0..len(prompt)-1.
        prompt_len = len(prompt)
        if self._has_cache_position:
            feeds["cache_position"] = np.arange(prompt_len, dtype=np.int64)
        feeds = {k: v for k, v in feeds.items() if k in self._dec_inputs}

        generated: list[int] = []
        cross_kv: dict[str, np.ndarray] = {}

        for step in range(max_new):
            outputs = self.decoder.run(self._dec_outputs, feeds)
            named = dict(zip(self._dec_outputs, outputs))

            logits = named["logits"][0, -1, :].astype(np.float32)
            if self._suppress is not None:
                n = min(self._suppress.size, logits.size)
                logits[:n][self._suppress[:n]] = -np.inf
            token = int(np.argmax(logits))
            if token == eot:
                break
            generated.append(token)

            # Greedy decoding on Whisper degenerates into a loop surprisingly
            # often - a few seconds of unclear audio and it will emit
            # "の子供の子供の子供..." until it hits the token cap. Watch for the
            # tail becoming periodic and cut it there; one cycle is kept so a
            # genuine repeat ("very, very") survives.
            period = _loop_period(generated)
            if period:
                del generated[-period * (_LOOP_REPEATS - 1):]
                log.debug("stopped a %d-token repetition loop", period)
                break

            if step == 0:
                # Cross-attention KV depends only on the encoder output, so it
                # is computed once and then reused verbatim.
                cross_kv = {
                    k.replace("present", "past_key_values"): v
                    for k, v in named.items()
                    if ".encoder." in k
                }

            feeds = {
                "input_ids": np.array([[token]], dtype=np.int64),
                "encoder_hidden_states": enc_out.astype(np.float32),
            }
            for k, v in named.items():
                if k.startswith("present") and ".decoder." in k:
                    feeds[k.replace("present", "past_key_values")] = v
            feeds.update(cross_kv)
            if self._has_cache_branch:
                feeds["use_cache_branch"] = np.array([True], dtype=bool)
            if self._has_cache_position:
                # The token just generated lands immediately after the prompt
                # and everything decoded since.
                feeds["cache_position"] = np.array([prompt_len + step], dtype=np.int64)
            feeds = {k: v for k, v in feeds.items() if k in self._dec_inputs}

        return generated

    def describe(self) -> str:
        task = (self.wcfg.task or "transcribe").lower()
        extra = {"translate": " ->EN", "both": " +EN"}.get(task, "")
        return f"Whisper {self.model_dir.name}{extra} [{self.encoder_ep}]"


#: How many identical cycles must appear before we call it a loop.
_LOOP_REPEATS = 3
#: Longest cycle we look for. Loops in practice are 1-6 tokens.
_LOOP_MAX_PERIOD = 8


def _loop_period(ids: list[int]) -> int:
    """Return the cycle length if `ids` ends in a repeating run, else 0.

    Checks short periods first so "AAAA" reports 1 rather than 2, which keeps
    the trim minimal.
    """
    n = len(ids)
    for period in range(1, _LOOP_MAX_PERIOD + 1):
        span = period * _LOOP_REPEATS
        if n < span:
            break
        tail = ids[-span:]
        if all(tail[i] == tail[i % period] for i in range(span)):
            return period
    return 0


def make_static_encoder(src: Path, dst: Path, batch: int = 1) -> Path | None:
    """Freeze the encoder's dynamic batch dimension, writing `dst`.

    This is the difference between the NPU running the model and not running it
    at all. QNN's HTP backend compiles a fixed-size graph ahead of time, so a
    single dynamic dimension makes its partitioner refuse the *entire* graph -
    ORT then silently assigns every node to CPU while still listing
    QNNExecutionProvider among the session's providers. Measured on
    whisper-small: dynamic batch => 0 of 1316 nodes on QNN and 0.92 s per run;
    frozen to batch=1 => the whole graph fuses into 4 QNN nodes and 0.147 s.
    """
    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    try:
        import onnx
        from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_dim_param_fixed
    except ImportError:
        log.warning(
            "the NPU needs static input shapes and the 'onnx' package is not "
            "installed, so the encoder would fall back to CPU. Fix with: "
            "pip install onnx"
        )
        return None

    try:
        model = onnx.load(str(src))
        make_dim_param_fixed(model.graph, "batch_size", batch)
        fix_output_shapes(model)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            onnx.save(model, str(dst))
        except ValueError:
            # Over the 2 GB protobuf limit: weights have to live beside it.
            onnx.save_model(
                model, str(dst), save_as_external_data=True,
                all_tensors_to_one_file=True, location=dst.name + "_data",
            )
        log.info("wrote a static-shape encoder for the NPU: %s", dst.name)
        return dst
    except Exception as exc:
        log.warning("could not fix the encoder's shapes (%s); staying on CPU", exc)
        return None


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


_JUNK = {
    "you", "thank you.", "thanks for watching!", "thank you for watching!",
    "bye.", ".", "...", "-", "[music]", "(music)",
}


def _clean(text: str) -> str:
    """Whisper hallucinates stock phrases over silence and music beds."""
    stripped = text.strip()
    if stripped.lower() in _JUNK:
        return ""
    return stripped
