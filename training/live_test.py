#!/usr/bin/env python3
"""Live test on the PC using the ESP32 mic stream (sample/mic_recorder firmware).

Runs a faithful Python port of the firmware runtime (tr_vr_vad.cpp EnergyVad, the CTC branch of
inference_worker_task in esp_tr_vr.cpp, FbankExtractor::get_normalized_utterance) with the FP32
model, prints the same "[ctc] ..." lines as the device and saves every decoded window to
dataset/live/ so misrecognitions can be inspected or labelled for fine-tuning.

If a phrase is recognised here but not on the device, the problem is in the firmware runtime;
if it also fails here, the saved WAVs show what the model actually heard.

Usage:
    .venv/bin/python training/live_test.py
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from ctc_model import TurkishCtcNet  # noqa: E402
from features import (  # noqa: E402
    _HANN_WINDOW,
    _MEL_FILTERBANK,
    FFT_SIZE,
    FRAME_LENGTH,
    FRAME_SHIFT,
    PRE_EMPHASIS,
)
from record_device_samples import PcmStream, find_serial_port  # noqa: E402
from vocab import VOCAB_SIZE, greedy_ctc_decode, score_commands_llr  # noqa: E402

DEMO_COMMANDS = {
    1: ["kırmızı"],
    2: ["yeşil"],
    3: ["mavi"],
    4: ["sarı"],
    5: ["ışığı aç", "ışıkları aç", "lambayı aç"],
    6: ["ışığı kapat", "ışıkları kapat", "lambayı kapat"],
    7: ["klimayı 24 derece yap"],
    8: ["perdeyi aç"],
    9: ["müziği durdur"],
    10: ["sola dön"],
    11: ["sağa dön"],
}

# esp_tr_vr.cpp constants
NUM_FRAMES = 240
PRE_ROLL = 30
SETTLE = 25
MIN_UTT = 40
SLIDE_START = 190
SLIDE_STEP = 60
HANGOVER = 25


class EnergyVad:
    """Port of tr_vr_vad.cpp."""

    def __init__(self, thr: float = 460.0, hang: int = HANGOVER, onset: int = 3) -> None:
        self.thr, self.hang, self.onset = thr, hang, onset
        self.hc = self.oc = self.caf = 0
        self.floor = 0.0
        self.init = False
        self.rms = 0.0

    def step(self, fr: np.ndarray) -> bool:
        f = fr.astype(np.float64)
        self.rms = rms = float(np.sqrt(np.mean(f * f)))
        sg = np.signbit(f)
        zcr = np.count_nonzero(sg[1:] != sg[:-1]) / len(f)
        mx = max(self.thr * 12.0, 2000.0)
        if not self.init:
            self.floor, self.init = min(rms, mx), True
        active = self.hc > 0
        th = max(self.thr, self.floor * (1.85 if active else 2.3))
        cap = min(mx, max(self.thr * 2.5, 1000.0))
        if rms >= th and zcr <= 0.45:
            if not active:
                self.oc += 1
                if self.oc < self.onset:
                    return False
            self.oc = self.onset
            self.caf += 1
            if self.caf > 150:
                self.floor = min(cap, 0.99 * self.floor + 0.01 * min(rms, cap))
            self.hc = self.hang
            return True
        self.oc = 0
        if rms < self.floor:
            self.floor = 0.85 * self.floor + 0.15 * rms
        else:
            self.floor = 0.98 * self.floor + 0.02 * min(rms, mx)
        self.floor = min(self.floor, mx)
        if self.hc > 0:
            self.hc -= 1
            self.caf += 1
            if self.caf > 150:
                self.floor = min(cap, 0.99 * self.floor + 0.01 * min(rms, cap))
            return True
        self.caf = 0
        return False


def mel_frame(frame_400: np.ndarray) -> np.ndarray:
    x = frame_400.astype(np.float32) / np.float32(32768.0)
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - np.float32(PRE_EMPHASIS) * x[:-1]
    sp = np.fft.rfft(pe * _HANN_WINDOW, n=FFT_SIZE)
    pw = sp.real.astype(np.float32) ** 2 + sp.imag.astype(np.float32) ** 2
    return np.log(np.maximum(pw @ _MEL_FILTERBANK.T, np.float32(1e-10))).astype(np.float32)


def normalized_utterance(mels: list[np.ndarray], used: int) -> np.ndarray:
    """Port of FbankExtractor::get_normalized_utterance."""
    utt = np.stack(mels[-used:])
    if used < NUM_FRAMES:
        pad = np.repeat(utt[-min(used, 6):].mean(axis=0, keepdims=True), NUM_FRAMES - used, axis=0)
        utt = np.concatenate([utt, pad])
    m = utt.mean(dtype=np.float64)
    s = np.sqrt(((utt.astype(np.float64) - m) ** 2).mean() + 1e-5)
    return ((utt - m) / s).astype(np.float32)


def write_wav(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm.astype("<i2").tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None, help="Serial port (default: auto-detect)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--ckpt", type=Path, default=ROOT_DIR / "models" / "turkish_ctc.pt")
    ap.add_argument("--out", type=Path, default=ROOT_DIR / "dataset" / "live")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--margin", type=float, default=0.18)
    ap.add_argument("--vad-threshold", type=float, default=460.0)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = TurkishCtcNet(num_classes=VOCAB_SIZE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    session = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    stream = PcmStream(args.port or find_serial_port(), args.baud)
    stream.reset_board()
    stream.start()
    t0 = time.time()
    while stream.frames < 20 and time.time() - t0 < 10.0:
        time.sleep(0.1)
    if stream.frames < 20:
        stream.close()
        raise SystemExit("PCM akışı alınamadı. sample/mic_recorder firmware'ini yükleyin.")
    print(f"Canlı test hazır. Komutları demoda söyler gibi söyleyin (Ctrl+C ile çıkış). WAV'lar: {session}")

    vad = EnergyVad(args.vad_threshold)
    pending = np.zeros(0, dtype=np.int16)
    fb_buf = np.zeros(0, dtype=np.int16)      # FbankExtractor sample_buf_
    mels: list[np.ndarray] = []
    pcm_hist: list[np.ndarray] = []           # one 160-sample hop per collected fbank frame
    hop_count = 0
    vad_was = in_utt = False
    utt = since = 0
    rearm_hop = -1
    n_saved = 0

    def decode(used: int) -> bool:
        nonlocal n_saved
        feat = normalized_utterance(mels, used)
        with torch.no_grad():
            lg = model(torch.from_numpy(feat)[None, None]).squeeze(-1).squeeze(0).permute(1, 0).numpy()
        hyp = greedy_ctc_decode(lg)
        matched, cid, phrase, conf, info = score_commands_llr(
            lg, DEMO_COMMANDS, confidence_threshold=args.conf, llr_margin=args.margin)
        tag = phrase if matched else "-"
        print(f"[ctc] frames={used} transcript='{hyp}' match='{tag}' best='{phrase or '-'}' "
              f"conf={conf:.2f} llr={info:.2f}")
        audio = np.concatenate(pcm_hist[-used:]) if used else np.zeros(0, np.int16)
        n_saved += 1
        safe = "".join(c if c.isalnum() else "_" for c in (hyp or "bos"))[:24]
        write_wav(session / f"{n_saved:03d}_{'OK' if matched else 'NO'}_{safe}.wav", audio)
        return bool(matched)

    try:
        while True:
            chunk = stream.q.get()
            pending = np.concatenate([pending, chunk])
            while len(pending) >= FRAME_SHIFT:
                hop, pending = pending[:FRAME_SHIFT], pending[FRAME_SHIFT:]
                hop_count += 1
                # FbankExtractor::push_pcm
                fb_buf = np.concatenate([fb_buf, hop])
                new = 0
                if len(fb_buf) >= FRAME_LENGTH:
                    mels.append(mel_frame(fb_buf[:FRAME_LENGTH]))
                    pcm_hist.append(fb_buf[:FRAME_SHIFT].copy())
                    fb_buf = fb_buf[FRAME_SHIFT:]
                    new = 1
                    if len(mels) > 600:
                        del mels[:-NUM_FRAMES]
                        del pcm_hist[:-NUM_FRAMES]
                if hop_count <= SETTLE:
                    if hop_count == SETTLE:
                        vad = EnergyVad(args.vad_threshold)
                    continue
                va = vad.step(hop)
                if va and not vad_was:
                    print(f"  (konuşma başladı, rms={vad.rms:.0f} floor={vad.floor:.0f})")
                if not in_utt and va and hop_count >= rearm_hop:
                    in_utt, utt, since = True, PRE_ROLL, 0
                if in_utt:
                    utt = min(utt + new, NUM_FRAMES)
                    since += new
                    used = min(utt, len(mels))
                    if not va and vad_was:
                        if utt >= MIN_UTT and since >= 10:
                            decode(used)
                        in_utt, utt, since = False, 0, 0
                    elif utt >= SLIDE_START and since >= SLIDE_STEP:
                        since = 0
                        if decode(used):
                            in_utt, utt = False, 0
                            rearm_hop = hop_count + 60
                vad_was = va
    except KeyboardInterrupt:
        print(f"\nBitti. {n_saved} pencere kaydedildi: {session}")
    finally:
        stream.close()


if __name__ == "__main__":
    main()
