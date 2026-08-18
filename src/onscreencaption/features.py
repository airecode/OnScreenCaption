"""Whisper's log-Mel front end, in plain numpy.

Reimplemented rather than pulled from openai-whisper/librosa so the runtime
stays at numpy + onnxruntime, which matters on Windows-on-ARM where large
scientific stacks are the thing most likely to lack a wheel. The constants and
the ordering of operations match `whisper.audio.log_mel_spectrogram`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 400
HOP_LENGTH = 160
CHUNK_SECONDS = 30
N_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS      # 480_000
N_FRAMES = N_SAMPLES // HOP_LENGTH           # 3_000


def _hz_to_mel(freq: np.ndarray) -> np.ndarray:
    """Slaney mel scale (librosa's ``htk=False``)."""
    f_sp = 200.0 / 3
    mel = freq / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    hi = freq >= min_log_hz
    mel[hi] = min_log_mel + np.log(freq[hi] / min_log_hz) / logstep
    return mel


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3
    freq = f_sp * mel
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    hi = mel >= min_log_mel
    freq[hi] = min_log_hz * np.exp(logstep * (mel[hi] - min_log_mel))
    return freq


@lru_cache(maxsize=4)
def mel_filters(n_mels: int = 80, sr: int = SAMPLE_RATE, n_fft: int = N_FFT) -> np.ndarray:
    """(n_mels, n_fft//2 + 1) Slaney-normalised triangular filterbank."""
    fft_freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_pts = np.linspace(
        _hz_to_mel(np.array([0.0]))[0],
        _hz_to_mel(np.array([sr / 2.0]))[0],
        n_mels + 2,
    )
    hz_pts = _mel_to_hz(mel_pts)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, fft_freqs.size), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney normalisation: constant energy per filter.
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


@lru_cache(maxsize=2)
def _hann(n: int) -> np.ndarray:
    # Periodic Hann, matching torch.hann_window's default.
    return np.hanning(n + 1)[:-1].astype(np.float32)


def _stft_power(audio: np.ndarray) -> np.ndarray:
    """|STFT|^2 with centred reflect padding, last frame dropped (as Whisper does)."""
    pad = N_FFT // 2
    padded = np.pad(audio, (pad, pad), mode="reflect")
    n_frames = 1 + (padded.size - N_FFT) // HOP_LENGTH
    if n_frames <= 1:
        return np.zeros((N_FFT // 2 + 1, 0), dtype=np.float32)

    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, N_FFT),
        strides=(padded.strides[0] * HOP_LENGTH, padded.strides[0]),
        writeable=False,
    )
    spec = np.fft.rfft(frames * _hann(N_FFT), axis=-1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    return power[:-1].T  # -> (freq, frames)


def log_mel_spectrogram(
    audio: np.ndarray, n_mels: int = 80, pad_to: int | None = N_FRAMES
) -> np.ndarray:
    """(n_mels, frames) normalised log-Mel, ready for a Whisper encoder."""
    audio = np.asarray(audio, dtype=np.float32).ravel()
    if pad_to is not None:
        want = pad_to * HOP_LENGTH
        audio = audio[:want] if audio.size >= want else np.pad(audio, (0, want - audio.size))

    magnitudes = _stft_power(audio)
    mel = mel_filters(n_mels) @ magnitudes

    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    if pad_to is not None and log_spec.shape[1] != pad_to:
        # Guard against off-by-one from the padding arithmetic above.
        fixed = np.zeros((log_spec.shape[0], pad_to), dtype=np.float32)
        keep = min(pad_to, log_spec.shape[1])
        fixed[:, :keep] = log_spec[:, :keep]
        log_spec = fixed
    return log_spec.astype(np.float32)
