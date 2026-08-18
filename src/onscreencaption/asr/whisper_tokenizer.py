"""Minimal Whisper tokenizer: decode only.

Whisper decoding never needs the encoder side of the BPE - generation starts
from special tokens and only ever maps ids back to text. That lets us read
`tokenizer.json` directly and skip the `tokenizers` native dependency, which
has no Windows-ARM64 wheel.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes-to-unicode map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class WhisperTokenizer:
    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(
                f"{tok_path} not found - run `python tools/fetch_models.py whisper`"
            )
        data = json.loads(tok_path.read_text(encoding="utf-8"))

        vocab: dict[str, int] = data["model"]["vocab"]
        self.id_to_token: dict[int, str] = {v: k for k, v in vocab.items()}

        #: Specials such as <|startoftranscript|>, <|en|>, <|0.00|> ...
        self.special: dict[str, int] = {}
        for entry in data.get("added_tokens", []):
            self.id_to_token[entry["id"]] = entry["content"]
            self.special[entry["content"]] = entry["id"]

        self.eot = self.special.get("<|endoftext|>", 50257)
        self.sot = self.special.get("<|startoftranscript|>", 50258)
        self.no_timestamps = self.special.get("<|notimestamps|>", self.eot)
        self.transcribe = self.special.get("<|transcribe|>")
        self.translate = self.special.get("<|translate|>")
        self.timestamp_begin = self.special.get("<|0.00|>")
        #: Multilingual checkpoints carry per-language tokens; .en ones do not.
        self.is_multilingual = "<|en|>" in self.special

    def language_token(self, code: str) -> int | None:
        return self.special.get(f"<|{code}|>")

    def sot_sequence(
        self,
        language: str = "",
        task: str = "transcribe",
        gen_config: dict | None = None,
    ) -> list[int]:
        """The decoder prompt.

        `generation_config.json` is the authority when present: English-only
        checkpoints want just [sot, notimestamps], and feeding them the
        language/task tokens a multilingual model expects pushes ids that
        appear in their own `suppress_tokens` list into the prompt.
        """
        gen_config = gen_config or {}
        start = int(gen_config.get("decoder_start_token_id", self.sot))
        multilingual = bool(gen_config.get("is_multilingual", self.is_multilingual))
        seq = [start]

        if multilingual:
            lang = self.language_token(language or "en")
            if lang is not None:
                seq.append(lang)
            task_tok = self.translate if task == "translate" else self.transcribe
            if task_tok is not None:
                seq.append(task_tok)
            seq.append(self.no_timestamps)
            return seq

        forced = gen_config.get("forced_decoder_ids")
        if forced:
            # [[position, token_id], ...] with 1-based positions in the prompt.
            for _, tid in sorted(forced, key=lambda pair: pair[0]):
                seq.append(int(tid))
        else:
            seq.append(self.no_timestamps)
        return seq

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        dec = _byte_decoder()
        chunks: list[str] = []
        for tid in ids:
            token = self.id_to_token.get(tid)
            if token is None:
                continue
            if token.startswith("<|") and token.endswith("|>"):
                if skip_special:
                    continue
                chunks.append(token)
                continue
            chunks.append(token)
        raw = "".join(chunks)
        try:
            return bytes(dec[ch] for ch in raw).decode("utf-8", errors="replace")
        except KeyError:
            # A token outside the byte-level alphabet: fall back to the literal.
            return raw
