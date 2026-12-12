"""Bit-aligned Log-Mel Fbank extractor matching components/esp_tr_vr/src/tr_vr_fbank.cpp."""

from __future__ import annotations

import wave
from pathlib import Path
import numpy as np

SAMPLE_RATE = 16000
FRAME_LENGTH = 400
FRAME_SHIFT = 160
FFT_SIZE = 512
NUM_BINS = FFT_SIZE // 2 + 1  # 257
NUM_MELS = 40
NUM_FRAMES = 240
REQUIRED_SAMPLES = NUM_FRAMES * FRAME_SHIFT + (FRAME_LENGTH - FRAME_SHIFT)  # 38640
FMIN = 80.0
FMAX = 7600.0
PRE_EMPHASIS = 0.97


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * float(np.log10(1.0 + hz / 700.0))


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_hann_window() -> np.ndarray:
    n = np.arange(FRAME_LENGTH, dtype=np.float64)
    win = 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / float(FRAME_LENGTH - 1))
    return win.astype(np.float32)


def build_mel_filterbank() -> np.ndarray:
    mel_min = _hz_to_mel(FMIN)
    mel_max = _hz_to_mel(FMAX)
    mel_points = np.linspace(mel_min, mel_max, NUM_MELS + 2, dtype=np.float64)
    hz_points = np.array([_mel_to_hz(float(m)) for m in mel_points], dtype=np.float64)

    bin_freqs = np.arange(NUM_BINS, dtype=np.float64) * (float(SAMPLE_RATE) / float(FFT_SIZE))
    weights = np.zeros((NUM_MELS, NUM_BINS), dtype=np.float32)

    for m in range(NUM_MELS):
        f_left = hz_points[m]
        f_center = hz_points[m + 1]
        f_right = hz_points[m + 2]
        for k in range(NUM_BINS):
            f = bin_freqs[k]
            if f_left < f <= f_center:
                weights[m, k] = np.float32((f - f_left) / (f_center - f_left))
            elif f_center < f < f_right:
                weights[m, k] = np.float32((f_right - f) / (f_right - f_center))

    return weights


_HANN_WINDOW = build_hann_window()
_MEL_FILTERBANK = build_mel_filterbank()


def required_samples_for_frames(num_frames: int = NUM_FRAMES) -> int:
    return num_frames * FRAME_SHIFT + (FRAME_LENGTH - FRAME_SHIFT)


def pad_or_trim_audio(pcm_int16: np.ndarray, target_len: int = REQUIRED_SAMPLES) -> np.ndarray:
    """Pad with zeros or center-trim int16 audio to target_len."""
    audio = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
    if len(audio) == target_len:
        return audio
    if len(audio) < target_len:
        out = np.zeros(target_len, dtype=np.int16)
        # Place short utterances slightly offset or centered for natural window alignment
        start = (target_len - len(audio)) // 2
        out[start : start + len(audio)] = audio
        return out
    start = (len(audio) - target_len) // 2
    return audio[start : start + target_len]


def pad_or_trim_left_aligned(
    pcm_int16: np.ndarray, target_len: int, lead_samples: int = 0
) -> np.ndarray:
    """Left-align utterance with optional pre-roll lead and right-pad with zeros."""
    audio = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
    out = np.zeros(target_len, dtype=np.int16)
    lead = max(0, min(lead_samples, target_len - 1))
    avail = target_len - lead
    copy_len = min(len(audio), avail)
    out[lead : lead + copy_len] = audio[:copy_len]
    return out


def extract_fbank_from_int16(
    pcm_int16: np.ndarray, num_frames: int = NUM_FRAMES, left_align: bool = False
) -> np.ndarray:
    """Extract normalized [num_frames, 40] float32 log-mel Fbank matching tr_vr_fbank.cpp."""
    req_samples = required_samples_for_frames(num_frames)
    if left_align:
        audio = pad_or_trim_left_aligned(pcm_int16, req_samples)
    else:
        audio = pad_or_trim_audio(pcm_int16, req_samples)
    x = audio.astype(np.float32) / np.float32(32768.0)

    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME_LENGTH)[::FRAME_SHIFT][:num_frames]
    pre_emph = np.empty_like(frames)
    pre_emph[:, 0] = frames[:, 0]
    pre_emph[:, 1:] = frames[:, 1:] - np.float32(PRE_EMPHASIS) * frames[:, :-1]

    windowed = pre_emph * _HANN_WINDOW[np.newaxis, :]
    spec = np.fft.rfft(windowed, n=FFT_SIZE, axis=1)
    power = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)

    mel_energy = power @ _MEL_FILTERBANK.T
    mel_frames = np.log(np.maximum(mel_energy, np.float32(1e-10))).astype(np.float32)

    mean = float(np.mean(mel_frames, dtype=np.float64))
    var = float(np.mean((mel_frames.astype(np.float64) - mean) ** 2))
    std = np.float32(np.sqrt(var + 1e-5))
    return ((mel_frames - np.float32(mean)) / std).astype(np.float32)


def read_wav_int16(wav_path: str | Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit PCM WAV file (stdlib wave fallback if soundfile absent)."""
    path = Path(wav_path)
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(path))
        if info.samplerate != SAMPLE_RATE:
            raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {info.samplerate} Hz")
        if info.subtype == "PCM_16":
            data, _ = sf.read(str(path), dtype="int16", always_2d=True)
            return data[:, 0]
        data_f32, _ = sf.read(str(path), dtype="float32", always_2d=True)
        return np.clip(np.round(data_f32[:, 0] * 32768.0), -32768.0, 32767.0).astype(np.int16)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            if wf.getframerate() != SAMPLE_RATE:
                raise ValueError(f"{path}: expected {SAMPLE_RATE} Hz, got {wf.getframerate()} Hz")
            if wf.getsampwidth() != 2:
                raise ValueError(f"{path}: expected 16-bit PCM")
            n_channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16)
            if n_channels > 1:
                pcm = pcm.reshape(-1, n_channels)[:, 0]
            return pcm


def extract_fbank_from_wav(
    wav_path: str | Path, num_frames: int = NUM_FRAMES, left_align: bool = False
) -> np.ndarray:
    pcm = read_wav_int16(wav_path)
    return extract_fbank_from_int16(pcm, num_frames=num_frames, left_align=left_align)
