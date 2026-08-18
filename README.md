# On Screen Caption — live captions for Windows 11

Captions whatever your PC is playing — video calls, YouTube, games, anything —
as a borderless, click-through overlay along the bottom of the screen. The
background is fully transparent: only the glyphs and their outline are drawn.
Everything runs locally; no audio leaves the machine.

Built for a Snapdragon X Plus (X1P64100) laptop: the Whisper encoder offloads
to the Hexagon NPU.

![Japanese video captioned live, with an English translation on the line below](docs/screenshots/sample.png)

*Japanese audio captioned as it plays, with the English translation on the line
beneath it (`task = "both"`). The overlay has no background of its own — only
the glyphs and their outline are drawn, so the video shows through.*

```
system audio ──▶ WASAPI loopback ──▶ VAD ──▶ Whisper on Hexagon NPU ──▶ overlay
```

---

## Quick start

```powershell
.\setup.ps1
```

Then either drive it from the control panel:

```powershell
.\gui.ps1
```

or straight from the command line:

```powershell
.\run.ps1
```

`setup.ps1` finds a native ARM64 Python, builds a venv, installs the right
ONNX Runtime, and downloads a Whisper model. If you have no ARM64 Python it will
tell you — see [Getting the NPU working](#getting-the-npu-working).

Hotkeys: **Ctrl+Alt+C** pause · **Ctrl+Alt+H** hide · **Ctrl+Alt+= / −** font size ·
**Ctrl+Alt+Q** quit. All rebindable under `[hotkeys]` in `config.toml`.

## The control panel

`gui.ps1` opens a window over everything below: pick and download a model, set
the spoken language, restyle the captions, rebind hotkeys, run `setup.ps1`,
check the install, and start or stop captions — with the output of whatever is
running shown in a log pane at the bottom.

![The control panel, with captions running and the log pane showing NPU startup](docs/screenshots/config.png)

It is a thin shell, not a second implementation. Saving edits `config.toml`
**in place**, so every comment in that file survives, and the buttons shell out
to the same `setup.ps1` / `run.ps1` / `fetch_models.py` you would run by hand.
Anything set in the GUI is exactly what you would have typed.

The log pane at the bottom is the app's own output, so you can see the NPU being
picked up (`encoder=NPU (QNN/HTP)`), the hotkeys binding, and which audio
endpoint was opened — without leaving the window.

## Models

| name | languages | size | notes |
|---|---|---|---|
| `base` | multilingual | ~290 MB | fast, weak on Chinese |
| `small` | multilingual | ~930 MB | good accuracy, ~0.14x real time |
| `large-v3-turbo` | multilingual | ~3.2 GB | most accurate, 128 mel bins, ~0.55x real time |

```powershell
.\run.ps1 --list-models                                   # what is installed
python tools\fetch_models.py whisper --model large-v3-turbo
.\run.ps1 --model large-v3-turbo                          # switch for one run
```

To make a switch permanent, set `whisper.model_dir` in `config.toml` (or pick it
in the GUI, which downloads it for you if it is missing).

Measured on a Snapdragon X Plus, `small` transcribes 7.9 s of audio in about
1.1 s of compute with the encoder on the NPU — roughly 0.14× real time, so
accuracy costs nothing in practice at that size.

## Languages

Set **`whisper.language`** to the language being *spoken*, as an ISO 639-1 code
(`en`, `zh`, `ja`, `ko`, `es`, …). `""` auto-detects per utterance; pinning it is
usually better once you know what you are watching, because detection can flip
mid-stream on short utterances.

```powershell
.\run.ps1 --language zh
```

### Transcript and translation together

```powershell
run.ps1 --task both --lines 4
```

Two lines per caption: the transcript in the spoken language, and an English
translation directly beneath it, tinted and slightly smaller.

```
   こんにちは。これは画面字幕のテストです。      <- transcript, white
   Hello. This is a test of on-screen captions.  <- translation, tinted
```

`task` takes three values, in `config.toml` or on the command line, and is the
first thing in the GUI:

| `task` | on screen |
|---|---|
| `transcribe` | one line, in the spoken language |
| `translate` | one line, in English |
| `both` | two lines: transcript, then English |

The second line is nearly free. Whisper decodes twice over a *single* encoder
pass — the encoder is the expensive part and it is already in hand — so `both`
costs about half a second more than `transcribe` alone, not double:

```
audio 7.89s -> 1.09s  transcribe
audio 7.89s -> 1.60s  both        (RTF 0.20)
```

English is the only translation target Whisper supports, and the extra decode is
skipped on in-progress lines: they are replaced within a second anyway, so
paying for them twice would show up directly as caption lag. Raise
`overlay.max_lines` to 4 so both rows fit.


## Getting the NPU working

The Hexagon NPU is reached through ONNX Runtime's QNN execution provider, which
ships **`win_arm64` wheels only**. A lot of Windows-on-ARM machines have an x64
Python on `PATH` running under emulation; that interpreter can never load QNN,
no matter what you install into it.

Check what you have:

```powershell
.\run.ps1 --check
```

Read the **`build=`** field, not `os=`:

```
python  : 3.12.3  build=win-amd64  os=ARM64      ← emulated, NPU impossible
python  : 3.12.10 build=win-arm64  os=ARM64      ← native, NPU available
```

`os=ARM64` says only that Windows is running on ARM; it reads the same under
emulation. `build=win-arm64` is the one that decides whether
`QNNExecutionProvider` can ever appear in `providers`.

If it does not, install a native ARM64 Python and re-run setup:

```powershell
.\setup.ps1 -InstallPython
```

Then reopen the terminal and run `.\setup.ps1` again. It notices a venv built
from the wrong architecture and rebuilds it.

To measure what the NPU is actually buying you:

```powershell
.\.venv\Scripts\python.exe tools\bench_npu.py
```

### How the model is split, and the shape trap

The Whisper **encoder** runs on the NPU: fixed input, no KV cache, most of the
compute. The **decoder** stays on the CPU, because its sequence length grows by
one every token and HTP compiles that badly. `npu.decoder_on_npu` flips it if
you want to measure for yourself.

**The encoder only reaches the NPU if its shapes are static.** Whisper is
exported with a dynamic `batch_size`, and QNN's HTP backend compiles a
fixed-size graph ahead of time, so a single dynamic dimension makes it refuse
the *entire* graph. ORT then assigns every node to the CPU while still listing
`QNNExecutionProvider` among the session's providers - so the app reports "NPU"
and the NPU sits idle. Measured on `whisper-small`:

| encoder | nodes on QNN | median run |
|---|---|---|
| as exported (dynamic batch) | 0 of 1316 | 0.920 s |
| batch frozen to 1 | whole graph, 1 fused node | **0.147 s** |

So On Screen Caption rewrites the encoder once, on first NPU use, freezing
`batch_size` to 1 into `models/*/.qnn-cache/encoder_model_static.onnx`. That
needs the `onnx` package, which `setup.ps1` installs alongside
`onnxruntime-qnn`; without it the app says so and stays on the CPU rather than
pretending.

`get_providers()` reports what was *registered*, never what ran. To see actual
placement:

```powershell
.\.venv\Scripts\python.exe -c "from onscreencaption.config import Config; from onscreencaption.asr.whisper_npu import WhisperNpu; c=Config.load(); c.npu.device='npu'; print(WhisperNpu(c.whisper,c.npu).verify_placement())"
```

Compiling the QNN context takes ~30 s the first time. It is cached as a
`*_ctx.onnx` + `.bin` pair beside the model, so later starts take about 2.5 s.

---

## Configuration

Everything lives in [`config.toml`](config.toml), and every value there matches
the built-in default, so delete anything you are not changing. CLI flags win.

The knobs most worth touching:

- **`vad.open_ratio`** — raise it if music or game audio keeps triggering
  captions, lower it if quiet dialogue gets missed. The detector is relative to
  a running noise floor, so it adapts to loudness on its own.
- **`vad.partial_interval_s`** — how often the in-progress line refreshes.
- **`overlay.font_size`** — points. Also `--font-size N` per run, or resize live
  with **Ctrl+Alt+=** / **Ctrl+Alt+−** while the captions are on screen.
- **`overlay.max_lines`** — height of the caption band in rows. The band is a
  fixed size and never moves: text fills from the top, and when the next
  caption will not fit, the oldest whole caption is dropped and the rest move
  up, leaving the bottom rows clear. A transcript and its translation always
  scroll together, so with `task = "both"` each caption takes 2 rows and
  `max_lines = 4` shows two captions at once.
- **`overlay.bottom_margin`**.
- **`overlay.anchor = "top"`** if the bottom of your screen is busy.
- **`overlay.outline_width`** — the background is transparent, so this outline
  is what keeps text readable. Raise it over especially busy video.
- **`overlay.background_band = true`** (or `--band`) if you would rather have a
  solid bar behind the text than rely on the outline.

```powershell
.\run.ps1 --list-models           # installed and available checkpoints
.\run.ps1 --list-devices          # capture something other than the default output
.\run.ps1 --device "Speakers"
.\run.ps1 --selftest              # capture 6 s, transcribe once, print, exit
.\run.ps1 --log DEBUG             # per-segment timings
```

---

## Layout

```
src/onscreencaption/
  wasapi.py        WASAPI loopback capture, ctypes against COM
  capture.py       device selection, downmix, resample to 16 kHz
  segmenter.py     adaptive-threshold VAD; emits partials and finals
  features.py      Whisper log-Mel front end in plain numpy
  models.py        the checkpoint registry the CLI, GUI and downloader share
  configio.py      writes config.toml in place, keeping its comments
  gui.py           the control panel
  asr/
    whisper_npu.py ONNX Runtime + QNN; encoder on NPU, decoder on CPU
    gemma4.py      unused: Gemma 4 over llama.cpp, kept but not wired up
    hybrid.py      unused: fast draft + slow correction
  overlay.py       the caption window
  pipeline.py      thread wiring
tools/
  fetch_models.py  model downloader (resumable)
  selfcheck.py     offline unit checks for the signal-processing parts
  bench_npu.py     NPU vs CPU timings
```

```powershell
.\.venv\Scripts\python.exe tools\selfcheck.py
```

Run that after touching `capture.py`, `features.py`, or `segmenter.py` — those
are the pieces most likely to be quietly wrong in a way no caption would reveal.

---

## Notes from building this

**There is no audio library here.** The obvious choice, `soundcard`, is not
memory-safe on this hardware: its device wrapper re-enumerates the endpoint on
every property access and calls methods through a device pointer whose owning
enumerator has already been released. Measured on the target machine, roughly
**one run in four** died with an access violation or heap corruption — including
runs that only opened a recorder and never touched a property. `wasapi.py` talks
to WASAPI directly instead: 0 failures in 12 runs, and one less wheel to find
for Windows-on-ARM. The whole runtime dependency list is `numpy` plus ONNX
Runtime.

**The overlay is DPI-aware, and has to be.** Without
`SetProcessDpiAwarenessContext`, a process on a 150 %-scaled display is
coordinate-virtualised: Tk reports a 2560×1440 screen and accepts a window at
y=1256, and Windows multiplies that by 1.5 on the way to the glass, putting the
caption band at y≈1884 on a screen 1440 pixels tall. The captions render
perfectly and are simply never on screen.

**Changing a layered window's extended styles discards its layer attributes.**
Adding `WS_EX_TRANSPARENT` for click-through silently throws away the colour key
Tk installed for `-transparentcolor`, leaving the entire window keyed out. The
colour key has to be re-applied afterwards.

**An idle WASAPI endpoint emits no packets at all** — not even silent ones. The
VAD counts trailing silence in frames it is given, so an utterance that ends when
playback stops would never close and the last caption would never settle.
`capture.py` measures the gap and feeds it in as real silence.

**`onnxruntime-qnn` 2.x is a plugin, and it fails silently in two places.**
It is not a drop-in replacement for `onnxruntime` — it *depends* on it, ships
its provider in a separate `onnxruntime_qnn/` directory, and registers nothing
on import, so `get_available_providers()` shows only CPU until
`register_execution_provider_library()` is called. Worse, once registered, the
familiar `providers=[("QNNExecutionProvider", opts), ...]` argument **does not
work for plugin EPs**: ORT emits a "not in available provider names" warning and
quietly builds a CPU-only session. Selecting the hardware explicitly via
`SessionOptions.add_provider_for_devices()` is what actually engages the NPU.
Both mistakes look identical from the outside — captions work, just on the CPU.

**The NPU is not automatically faster here.** Measured on the fp32 Whisper
encoder, QNN/HTP is roughly on par with the ARM64 CPU, and the *quantized*
export is worse: QNN splits it into 26 subgraphs and the CPU↔NPU round trips
cost more than they save. The win from this hardware is power draw and leaving
CPU headroom for everything else, not raw latency. Getting a large speedup would mean
using Qualcomm AI Hub's precompiled context binaries (`qualcomm/Whisper-Base-En`)
rather than a generic ONNX export — worth doing, not done here.

---

## What happened to Gemma 4

Earlier versions used Gemma 4 E4B for a second pass that corrected the NPU's
transcript and could translate it into any language. That is no longer
configured: `[gemma4]` is gone from `config.toml`, so nothing tries to reach it
and startup no longer warns about it.

`asr/gemma4.py` and `asr/hybrid.py` are still in the tree and still work. To
bring it back, add a `[gemma4]` section and set `backend = "hybrid"`. For the
common case — captioning foreign-language audio in English — `--task translate`
now does it with no second model at all.

## Requirements

- Windows 11 on ARM64 (built and tested on a Snapdragon X Plus X1P64100)
- Python 3.11+; **ARM64** build required for NPU acceleration
- 290 MB to 3.2 GB for the Whisper checkpoint you pick

Works on x64 Windows too — everything runs, just on the CPU.
