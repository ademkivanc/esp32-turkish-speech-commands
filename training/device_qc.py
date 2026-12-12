"""Quality checks for INMP441 device recordings (dataset/device).

A command clip is only useful for CTC fine-tuning if the whole phrase is inside it.
Clips whose speech touches the start or end of the file were cut by the recorder
(the speaker started before capture began, or kept talking past its end); training on
them teaches the model e.g. "mızı" -> "kırmızı", which hurts live recognition.
"""

from __future__ import annotations

import numpy as np

HOP = 160  # 10 ms @ 16 kHz


def frame_rms(pcm: np.ndarray, hop: int = HOP) -> np.ndarray:
    n = len(pcm) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    x = pcm[: n * hop].astype(np.float32).reshape(n, hop)
    return np.sqrt(np.mean(x * x, axis=1))


def edge_issue(pcm: np.ndarray, noise_rms: float | None = None,
               head_frames: int = 8, tail_frames: int = 10) -> str | None:
    """Return a reason string if speech energy reaches the clip edges, else None."""
    rms = frame_rms(pcm)
    if len(rms) < head_frames + tail_frames + 8:
        return "çok kısa"
    peak = float(np.max(rms))
    floor = float(noise_rms) if noise_rms else float(np.percentile(rms, 10))
    # Speech-level threshold: well above the floor and a meaningful fraction of the peak.
    thresh = max(3.0 * floor, 0.20 * peak, 400.0)
    if float(np.mean(rms[:head_frames])) >= thresh:
        return "başı kesik (konuşma kayıt başlamadan başlamış)"
    if float(np.mean(rms[-tail_frames:])) >= thresh:
        return "sonu kesik veya kuyrukta gürültü var"
    return None
