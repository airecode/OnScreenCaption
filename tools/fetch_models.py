"""Download the models On Screen Caption needs, straight from the Hugging Face CDN.

Plain urllib on purpose: no huggingface_hub, no requests, nothing that needs a
wheel to exist for Windows-on-ARM.

    python tools/fetch_models.py whisper                        # the default model
    python tools/fetch_models.py whisper --model large-v3-turbo
    python tools/fetch_models.py gemma4                    # ~4.9 GB, for Gemma 4
    python tools/fetch_models.py whisper gemma4
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# The registry lives in src/onscreencaption/models.py so the downloader, the CLI and the
# GUI cannot drift apart about what a model name means.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from onscreencaption.models import DEFAULT as DEFAULT_WHISPER  # noqa: E402
from onscreencaption.models import BY_NAME as WHISPER_MODELS  # noqa: E402
from onscreencaption.models import get as get_model  # noqa: E402

WHISPER_FILES = [
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "onnx/encoder_model.onnx",
    "onnx/decoder_model_merged.onnx",
]

GEMMA_REPO = "ggml-org/gemma-4-E4B-it-GGUF"
GEMMA_FILES = [
    "gemma-4-E4B-it-Q4_0.gguf",
    "mmproj-gemma-4-E4B-it-Q8_0.gguf",
]


def hf_url(repo: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def download(repo: str, filename: str, dest_dir: Path, optional: bool = False) -> Path | None:
    dest = dest_dir / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    url = hf_url(repo, filename)
    req = urllib.request.Request(url, headers={"User-Agent": "onscreencaption/0.1"})

    # Resume a half-finished download rather than starting the GGUF over.
    have = tmp.stat().st_size if tmp.exists() else 0
    if have:
        req.add_header("Range", f"bytes={have}-")

    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as exc:
        # Models under ~2 GB keep their weights inside the .onnx file, so the
        # companion .onnx_data simply does not exist for them. A 404 here is
        # the normal answer, not a failure.
        if optional and exc.code == 404:
            return None
        raise
    with resp:
        total = int(resp.headers.get("Content-Length", 0)) + have
        if dest.exists() and total and dest.stat().st_size == total:
            print(f"  {filename}: already present")
            return dest
        mode = "ab" if have and resp.status == 206 else "wb"
        if mode == "wb":
            have = 0
        done, t0, last = have, time.time(), 0.0
        with open(tmp, mode) as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                now = time.time()
                if now - last > 0.3:
                    last = now
                    rate = (done - have) / max(now - t0, 1e-6)
                    pct = f"{100 * done / total:5.1f}%" if total else "     "
                    sys.stdout.write(
                        f"\r  {filename[:44]:<44} {pct} {human(done):>9} @ {human(rate)}/s   "
                    )
                    sys.stdout.flush()
    sys.stdout.write("\r" + " " * 100 + "\r")
    tmp.replace(dest)
    print(f"  {filename}: {human(dest.stat().st_size)}")
    return dest


def fetch_whisper(model: str = DEFAULT_WHISPER) -> None:
    spec = get_model(model)
    out = spec.path
    kind = "multilingual" if spec.multilingual else "English only"
    print(f"Whisper {spec.name} ({kind}, {spec.note}, ~{spec.approx_mb} MB) -> {out}")
    for name in WHISPER_FILES:
        download(spec.repo, name, out)
        # Anything over the 2 GB protobuf limit stores its weights beside the
        # graph in <name>.onnx_data. Missing it leaves a 400 KB .onnx stub that
        # loads, looks installed, and then fails at inference.
        if name.endswith(".onnx"):
            download(spec.repo, name + "_data", out, optional=True)
    print("Whisper ready.")

    if model != DEFAULT_WHISPER:
        rel = spec.config_dir
        print(
            "\nPoint On Screen Caption at it by editing config.toml:\n"
            "\n  [whisper]\n"
            f'  model_dir = "{rel}"\n'
            '  language  = ""        # "" auto-detects; or force one, e.g. "ja", "zh", "es"\n'
        )
    print()


def fetch_gemma4() -> None:
    print(f"Gemma 4 E4B GGUF -> {MODELS}  (~4.9 GB, this takes a while)")
    for name in GEMMA_FILES:
        download(GEMMA_REPO, name, MODELS)
    print("Gemma 4 ready.\n")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", nargs="+", choices=("whisper", "gemma4", "all"))
    p.add_argument(
        "--model", default=DEFAULT_WHISPER, choices=sorted(WHISPER_MODELS),
        help="which Whisper checkpoint to fetch; the '.en' one cannot do other languages",
    )
    args = p.parse_args()

    targets = set(args.what)
    if "all" in targets:
        targets = {"whisper", "gemma4"}
    try:
        if "whisper" in targets:
            fetch_whisper(args.model)
        if "gemma4" in targets:
            fetch_gemma4()
    except KeyboardInterrupt:
        print("\ninterrupted - rerun to resume")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
