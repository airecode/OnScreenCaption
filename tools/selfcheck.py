"""Offline unit checks for the parts that have no external dependency.

These are the pieces most likely to be quietly wrong - resampling phase, the
Mel filterbank, VAD segmentation, BPE decoding - and the ones hardest to notice
by looking at a caption. Run after any change to capture/features/segmenter.

    python tools/selfcheck.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from onscreencaption.capture import Resampler  # noqa: E402
from onscreencaption.configio import set_value  # noqa: E402
from onscreencaption.config import VadConfig  # noqa: E402
from onscreencaption.features import N_FRAMES, log_mel_spectrogram, mel_filters  # noqa: E402
from onscreencaption.segmenter import SAMPLE_RATE, Segment, Segmenter  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{f'  {detail}' if detail else ''}")
    if not ok:
        FAILS.append(name)


# --------------------------------------------------------------------------- #

def test_resampler() -> None:
    print("resampler")
    # A 1 kHz tone at 48 k must survive decimation to 16 k with its frequency
    # intact; a phase slip between blocks shows up as spectral smearing.
    sr, f0 = 48000, 1000.0
    t = np.arange(sr * 2) / sr
    tone = np.sin(2 * np.pi * f0 * t).astype(np.float32)

    rs = Resampler(sr, 16000)
    out = np.concatenate([rs(tone[i : i + 4800]) for i in range(0, tone.size, 4800)])

    expected = tone.size // 3
    check("48k->16k length", abs(out.size - expected) <= 64, f"{out.size} vs ~{expected}")

    # Dominant bin of the tail (past filter warm-up) should be 1 kHz.
    tail = out[4000:]
    spec = np.abs(np.fft.rfft(tail * np.hanning(tail.size)))
    peak_hz = np.fft.rfftfreq(tail.size, 1 / 16000)[int(np.argmax(spec))]
    check("48k->16k tone preserved", abs(peak_hz - f0) < 15.0, f"peak {peak_hz:.1f} Hz")

    # Blocking must not change the result: one big call == many small calls.
    a = Resampler(sr, 16000)(tone)
    b_rs = Resampler(sr, 16000)
    b = np.concatenate([b_rs(tone[i : i + 1000]) for i in range(0, tone.size, 1000)])
    n = min(a.size, b.size)
    check("block-size invariance", np.allclose(a[:n], b[:n], atol=1e-5),
          f"max delta {np.abs(a[:n] - b[:n]).max():.2e}" if n else "")

    # Fractional path: 44.1 k is what a lot of media actually plays at.
    t2 = np.arange(44100 * 2) / 44100
    tone2 = np.sin(2 * np.pi * f0 * t2).astype(np.float32)
    rs2 = Resampler(44100, 16000)
    out2 = np.concatenate([rs2(tone2[i : i + 4410]) for i in range(0, tone2.size, 4410)])
    check("44.1k->16k length", abs(out2.size - 32000) <= 200, f"{out2.size} vs ~32000")
    tail2 = out2[4000:]
    spec2 = np.abs(np.fft.rfft(tail2 * np.hanning(tail2.size)))
    peak2 = np.fft.rfftfreq(tail2.size, 1 / 16000)[int(np.argmax(spec2))]
    check("44.1k->16k tone preserved", abs(peak2 - f0) < 20.0, f"peak {peak2:.1f} Hz")

    check("passthrough at 16k", np.array_equal(Resampler(16000, 16000)(tone[:1000]), tone[:1000]))


def test_features() -> None:
    print("features")
    fb = mel_filters(80)
    check("filterbank shape", fb.shape == (80, 201), str(fb.shape))
    check("filterbank non-negative", bool((fb >= 0).all()))
    check("every filter has energy", bool((fb.sum(axis=1) > 0).all()))
    # Triangles must climb in frequency, i.e. each filter's centroid > the last.
    centres = (fb * np.arange(fb.shape[1])).sum(1) / np.maximum(fb.sum(1), 1e-9)
    check("filters ordered by frequency", bool((np.diff(centres) > 0).all()))

    audio = np.sin(2 * np.pi * 440 * np.arange(16000) / 16000).astype(np.float32)
    mel = log_mel_spectrogram(audio)
    check("mel shape padded to 30s", mel.shape == (80, N_FRAMES), str(mel.shape))
    # Whisper clamps to (max - 8) then scales by 1/4, so the span is exactly 2
    # regardless of input level. That, not a fixed [-1, 1] window, is the
    # invariant worth asserting.
    check("mel dynamic range clamped to 2.0", abs((mel.max() - mel.min()) - 2.0) < 1e-4,
          f"[{mel.min():.2f}, {mel.max():.2f}] span={mel.max() - mel.min():.4f}")
    check("mel finite", bool(np.isfinite(mel).all()))

    long_mel = log_mel_spectrogram(np.zeros(16000 * 40, dtype=np.float32))
    check("over-long audio truncated", long_mel.shape == (80, N_FRAMES), str(long_mel.shape))


def test_segmenter() -> None:
    print("segmenter")
    cfg = VadConfig()
    got: list[Segment] = []
    seg = Segmenter(cfg, got.append)

    quiet = (np.random.default_rng(1).standard_normal(SAMPLE_RATE) * 1e-4).astype(np.float32)
    loud = (np.random.default_rng(2).standard_normal(SAMPLE_RATE * 2) * 0.2).astype(np.float32)

    for block in (quiet, loud, quiet):
        for i in range(0, block.size, 1600):
            seg.feed(block[i : i + 1600])

    finals = [s for s in got if s.kind == "final"]
    partials = [s for s in got if s.kind == "partial"]
    check("one utterance detected", len(finals) == 1, f"{len(finals)} finals")
    check("partials emitted while speaking", len(partials) >= 1, f"{len(partials)} partials")
    if finals:
        d = finals[0].duration_s
        check("segment length plausible", 1.5 < d < 3.2, f"{d:.2f}s")
        check("preroll included", finals[0].audio.size > SAMPLE_RATE * 2 * 0.9)
    if partials and finals:
        check("partials share the final's id", all(p.seg_id == finals[0].seg_id for p in partials))

    # Silence alone must produce nothing at all.
    got.clear()
    seg2 = Segmenter(cfg, got.append)
    for i in range(0, quiet.size, 1600):
        seg2.feed(quiet[i : i + 1600])
    check("silence yields no segments", not got, f"{len(got)} events")


def test_tokenizer() -> None:
    print("tokenizer")
    from onscreencaption.config import Config

    model_dir = Path(Config.load().whisper.model_dir)
    if not (model_dir / "tokenizer.json").is_file():
        print("  [SKIP] tokenizer.json not downloaded yet")
        return
    from onscreencaption.asr.whisper_tokenizer import WhisperTokenizer

    tok = WhisperTokenizer(model_dir)
    check("sot token found", tok.sot > 0, f"id={tok.sot}")
    check("eot token found", tok.eot > 0, f"id={tok.eot}")
    check("specials skipped when decoding", tok.decode([tok.sot, tok.eot]) == "")

    # The prompt must come from generation_config, not guesswork: an English-only
    # checkpoint wants [sot, notimestamps] and nothing else. The heuristic would
    # add language/task tokens that appear in this model's own suppress list.
    import json

    gen_path = model_dir / "generation_config.json"
    gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
    prompt = tok.sot_sequence("", "transcribe", gen)
    if gen and not gen.get("is_multilingual", True):
        expected = [gen["decoder_start_token_id"]] + [t for _, t in sorted(gen["forced_decoder_ids"])]
        check("english-only prompt matches generation_config", prompt == expected,
              f"{prompt} vs {expected}")
        suppress = set(gen.get("suppress_tokens", []))
        check("no prompt token is suppressed by the model",
              not (set(prompt[1:]) & suppress),
              f"overlap={sorted(set(prompt[1:]) & suppress)}")
    else:
        check("sot sequence built", len(prompt) >= 2, str(prompt))
    # Round-trip a known ASCII string through the byte-level vocab.
    ids = [i for i in range(300, 340)]
    text = tok.decode(ids)
    check("decode produces text", isinstance(text, str) and len(text) > 0, repr(text[:40]))


def test_configio() -> None:
    print("config writer")
    src = "\n".join([
        'backend = "npu"',
        "",
        "[overlay]",
        'text_color = "#FFFFFF"',
        "font_size = 28  # trailing comment",
        "band = false",
        "",
    ])
    # A colour is the case that broke: '#' inside a quoted value is NOT the
    # start of a comment. Getting that wrong made every save re-append the
    # value until the file stopped parsing.
    once = set_value(src, "overlay", "text_color", "#FFEE00")
    twice = set_value(once, "overlay", "text_color", "#FFEE00")
    check("colour written correctly", 'text_color = "#FFEE00"' in once,
          [ln for ln in once.splitlines() if "text_color" in ln][0])
    check("repeated saves are stable", once == twice)
    check("no value duplication", once.count("#FFEE00") == 1)

    kept = set_value(src, "overlay", "font_size", 34)
    line = [ln for ln in kept.splitlines() if "font_size" in ln][0]
    check("trailing comment preserved", line.strip() == "font_size = 34  # trailing comment", line)

    b = set_value(src, "overlay", "band", True)
    check("bool written unquoted", "band = true" in b)
    top = set_value(src, "", "backend", "cpu")
    check("top-level key set", 'backend = "cpu"' in top)
    check("other sections untouched", 'text_color = "#FFFFFF"' in top)


def main() -> int:
    for fn in (test_resampler, test_features, test_segmenter, test_tokenizer, test_configio):
        fn()
        print()
    if FAILS:
        print(f"{len(FAILS)} check(s) failed: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
