#!/usr/bin/env python3
"""PC reference for esp_tr_vr_selftest_pcm(): prints the same feature/logit checksums with the FP32
model (and the w8a16 ONNX/ESP-PPQ graph is not needed: FP32 vs chip shows quantization/runtime drift).

Usage:
    .venv/bin/python training/selftest_reference.py [sample/dynamic_commands_demo/main/selftest/kirmizi.pcm]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from ctc_model import TurkishCtcNet  # noqa: E402
from features import FRAME_LENGTH, FRAME_SHIFT  # noqa: E402
from live_test import DEMO_COMMANDS, mel_frame, normalized_utterance  # noqa: E402
from vocab import VOCAB_SIZE, greedy_ctc_decode, score_commands_llr  # noqa: E402


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT_DIR / "sample" / "dynamic_commands_demo" / "main" / "selftest" / "kirmizi.pcm")
    pcm = np.fromfile(path, dtype="<i2")
    n_frames = (len(pcm) - FRAME_LENGTH) // FRAME_SHIFT + 1
    mels = [mel_frame(pcm[i * FRAME_SHIFT: i * FRAME_SHIFT + FRAME_LENGTH]) for i in range(n_frames)]
    used = min(n_frames, 240)
    feat = normalized_utterance(mels[-used:], used)
    flat = feat.reshape(-1).astype(np.float64)
    w = (np.arange(flat.size) % 97) + 1
    print(f"[selftest] samples={len(pcm)} frames={used} feat sum={flat.sum():.4f} abs={np.abs(flat).sum():.4f} "
          f"w={(flat * w).sum():.4f} f[0..3]={flat[0]:.4f} {flat[1]:.4f} {flat[2]:.4f} {flat[3]:.4f} "
          f"f[2000]={flat[2000]:.4f}")

    ckpt = torch.load(ROOT_DIR / "models" / "turkish_ctc.pt", map_location="cpu", weights_only=False)
    model = TurkishCtcNet(num_classes=VOCAB_SIZE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        lg = model(torch.from_numpy(feat)[None, None]).squeeze(-1).squeeze(0).permute(1, 0).numpy()
    am = " ".join("." if a == 0 else str(a) for a in lg.argmax(axis=1))
    print(f"[selftest] logits sum={lg.sum():.3f} abs={np.abs(lg).sum():.3f} argmax={am}")
    matched, _, phrase, conf, _ = score_commands_llr(lg, DEMO_COMMANDS, 0.40, 0.18)
    print(f"[selftest] transcript='{greedy_ctc_decode(lg)}' match='{phrase if matched else '-'}' conf={conf:.2f}")


if __name__ == "__main__":
    main()
