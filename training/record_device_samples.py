#!/usr/bin/env python3
"""Record Turkish command samples directly from the ESP32-S3 INMP441 microphone.

Flash sample/mic_recorder first. The firmware streams post-processed PCM (same
pipeline the recognizer uses) over USB serial; this script prompts you for each
phrase, captures it, trims silence and saves 16 kHz WAVs under dataset/device/.

Usage:
    .venv/bin/python training/record_device_samples.py
"""

from __future__ import annotations

import argparse
import json
import queue
import random
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

try:
    import serial  # type: ignore
    from serial.tools import list_ports  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pyserial is required: .venv/bin/pip install pyserial") from exc

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))
from device_qc import edge_issue  # noqa: E402
from vocab import normalize_turkish_utf8  # noqa: E402

SAMPLE_RATE = 16000
MAGIC = b"\xA5\x5A"

MAIN_PHRASES = [
    "kırmızı", "yeşil", "mavi", "sarı",
    "ışığı aç", "ışıkları aç", "lambayı aç",
    "ışığı kapat", "ışıkları kapat",
    "klimayı yirmi dört derece yap", "perdeyi aç", "müziği durdur",
]
EXTRA_PHRASES = [
    "sesi aç", "sesi kıs", "başlat", "durdur", "perdeyi kapat", "müziği başlat",
]

_TR_ASCII = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def slugify(text: str) -> str:
    return text.translate(_TR_ASCII).lower().replace(" ", "_")


def find_serial_port() -> str:
    """Return the most likely ESP32 USB serial port (UART bridges first, then native USB)."""
    ports = [p.device for p in list_ports.comports() if p.vid is not None]
    for key in ("wchusbserial", "usbserial", "SLAB", "ttyUSB", "COM", "usbmodem", "ttyACM"):
        for dev in ports:
            if key in dev:
                return dev
    raise SystemExit("ESP32 seri portu bulunamadı / no serial port found. Use --port.")


class PcmStream:
    """Background reader that parses framed PCM from the recorder firmware."""

    def __init__(self, port: str, baud: int) -> None:
        self.ser = serial.Serial(port, baud, timeout=0.1)
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.running = True
        self.frames = 0
        self.dropped = 0
        self._last_seq: int | None = None
        self._buf = bytearray()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def reset_board(self) -> None:
        self.ser.dtr = False
        self.ser.rts = True
        time.sleep(0.1)
        self.ser.rts = False

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self.running = False
        self._thread.join(timeout=1.0)
        self.ser.close()

    def _run(self) -> None:
        while self.running:
            chunk = self.ser.read(4096)
            if chunk:
                self._buf.extend(chunk)
                self._parse()

    def _parse(self) -> None:
        buf = self._buf
        while True:
            idx = buf.find(MAGIC)
            if idx < 0:
                del buf[:-1]
                return
            if idx > 0:
                del buf[:idx]
            if len(buf) < 6:
                return
            seq = buf[2] | (buf[3] << 8)
            n = buf[4] | (buf[5] << 8)
            if n == 0 or n > 2048:
                del buf[:2]
                continue
            total = 6 + n * 2
            if len(buf) < total:
                return
            pcm = np.frombuffer(bytes(buf[6:total]), dtype="<i2").copy()
            del buf[:total]
            if self._last_seq is not None:
                gap = (seq - self._last_seq - 1) & 0xFFFF
                if gap and gap < 1000:
                    self.dropped += gap
            self._last_seq = seq
            self.frames += 1
            self.q.put(pcm)

    def flush(self) -> None:
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def capture(self, seconds: float, flush: bool = True) -> np.ndarray:
        if flush:
            self.flush()
        need = int(seconds * SAMPLE_RATE)
        parts: list[np.ndarray] = []
        got = 0
        deadline = time.time() + seconds + 3.0
        while got < need and time.time() < deadline:
            try:
                p = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            parts.append(p)
            got += len(p)
        if not parts:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate(parts)[:need]


def write_wav(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.astype("<i2").tobytes())


def frame_rms(pcm: np.ndarray, hop: int = 160) -> np.ndarray:
    n = len(pcm) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    x = pcm[: n * hop].astype(np.float32).reshape(n, hop)
    return np.sqrt(np.mean(x * x, axis=1))


def trim_speech(pcm: np.ndarray, noise_rms: float) -> tuple[np.ndarray | None, str]:
    rms = frame_rms(pcm)
    if len(rms) == 0:
        return None, "ses alınamadı"
    peak = float(np.max(np.abs(pcm)))
    thresh = max(3.0 * noise_rms, 0.12 * float(np.max(rms)), 150.0)
    active = np.where(rms >= thresh)[0]
    if len(active) < 8:
        return None, "çok sessiz / duyulmadı"
    # Speech touching the raw capture edges means the phrase was cut: never keep it.
    if int(active[0]) < 15:
        return None, "konuşma kayıt başlamadan başlamış (başı kesik) - 'ŞİMDİ' yazısını bekleyin"
    if int(active[-1]) > len(rms) - 20:
        return None, "konuşma kayıt bitince sürüyordu (sonu kesik) - biraz daha hızlı söyleyin"
    start = max(0, int(active[0]) - 20)          # 200 ms pre-roll
    end = min(len(rms), int(active[-1]) + 25)    # 250 ms tail
    seg = pcm[start * 160 : end * 160]
    dur = len(seg) / SAMPLE_RATE
    if dur > 2.35:
        return None, f"çok uzun ({dur:.2f}s) - biraz daha hızlı söyleyin"
    if float(np.mean(np.abs(pcm) > 31000)) > 0.002 or peak >= 32700:
        return None, "çok yüksek (kırpıldı) - biraz uzaklaşın"
    if float(np.max(rms)) < 4.0 * noise_rms:
        return None, "konuşma ortam sesine göre çok zayıf - biraz yaklaşın"
    issue = edge_issue(seg, noise_rms)
    if issue:
        return None, issue
    return seg, f"ok ({dur:.2f}s, tepe rms={float(np.max(rms)):.0f})"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        return np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").copy()


def audit_manifest(out_dir: Path) -> None:
    """Move cut/noisy clips to <out>/_rejected and drop them from the manifest so they get re-recorded."""
    manifest_path = out_dir / "manifest.jsonl"
    if not manifest_path.exists():
        print("manifest.jsonl yok, denetlenecek kayıt bulunamadı.")
        return
    rejected_dir = out_dir / "_rejected"
    keep: list[str] = []
    bad = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        wav_path = Path(row["wav_path"])
        issue = "dosya yok" if not wav_path.exists() else edge_issue(read_wav(wav_path))
        if issue is None:
            keep.append(line)
            continue
        bad += 1
        print(f"  ✗ {wav_path.name}: {issue}")
        if wav_path.exists():
            dst = rejected_dir / wav_path.parent.name / wav_path.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            wav_path.replace(dst)
    manifest_path.write_text("".join(l + "\n" for l in keep), encoding="utf-8")
    print(f"Denetim: {len(keep)} kayıt sağlam, {bad} kayıt {rejected_dir} altına taşındı ve yeniden kaydedilecek.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record commands from ESP32 INMP441 via sample/mic_recorder")
    parser.add_argument("--port", default=None, help="Serial port (default: auto-detect)")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--reps", type=int, default=10, help="Repetitions per main command")
    parser.add_argument("--extra-reps", type=int, default=5, help="Repetitions per extra (non-demo) phrase")
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "dataset" / "device")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--only", nargs="+", default=None,
                        help="Yalnızca bu ifadeleri kaydet (ör. --only kırmızı sarı)")
    parser.add_argument("--audit", action="store_true",
                        help="Kayıt almadan mevcut kayıtları denetle; kesik olanları _rejected/ altına taşı")
    args = parser.parse_args()

    if args.audit:
        audit_manifest(args.out)
        return

    stream = PcmStream(args.port or find_serial_port(), args.baud)
    stream.reset_board()
    stream.start()
    print("ESP32 akışı bekleniyor...")
    t0 = time.time()
    while stream.frames < 50 and time.time() - t0 < 10.0:
        time.sleep(0.1)
    if stream.frames < 50:
        stream.close()
        raise SystemExit("PCM akışı alınamadı. sample/mic_recorder firmware'inin yüklü olduğundan emin olun.")
    print(f"Akış hazır ({stream.frames} çerçeve).")

    args.out.mkdir(parents=True, exist_ok=True)
    noise_dir = args.out / "_noise"
    print("\n>>> 6 saniye SESSİZ kalın (ortam gürültüsü kaydediliyor)...")
    ambient = stream.capture(6.0)
    noise_idx = len(list(noise_dir.glob("ambient_*.wav"))) if noise_dir.exists() else 0
    write_wav(noise_dir / f"ambient_{noise_idx:02d}.wav", ambient)
    noise_rms = float(np.median(frame_rms(ambient))) if len(ambient) else 100.0
    print(f"Ortam gürültüsü rms ≈ {noise_rms:.0f}")

    jobs: list[tuple[str, int]] = []
    if args.only:
        for p in args.only:
            jobs += [(p, r) for r in range(args.reps)]
    else:
        for p in MAIN_PHRASES:
            jobs += [(p, r) for r in range(args.reps)]
        for p in EXTRA_PHRASES:
            jobs += [(p, r) for r in range(args.extra_reps)]
    random.Random(args.seed).shuffle(jobs)

    manifest_path = args.out / "manifest.jsonl"
    existing = set()
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(json.loads(line)["wav_path"])

    todo = []
    for phrase, rep in jobs:
        wav_path = args.out / slugify(phrase) / f"{slugify(phrase)}_{rep:02d}.wav"
        if str(wav_path.resolve()) not in existing:
            todo.append((phrase, rep, wav_path))

    print(f"\nToplam {len(todo)} kayıt alınacak. Her ifadeyi ekranda gördüğünüzde normal sesle, "
          "demoyu kullanacağınız mesafeden söyleyin. Çıkmak için Ctrl+C (kaldığı yerden devam eder).\n")
    try:
        with manifest_path.open("a", encoding="utf-8") as mf:
            for i, (phrase, rep, wav_path) in enumerate(todo, start=1):
                while True:
                    print(f"[{i}/{len(todo)}]  Hazırlanın: «{phrase}»")
                    time.sleep(0.9)
                    # Flush, then keep ~0.35 s of audio from *before* the prompt so an early
                    # start is not cut off; the cut check in trim_speech rejects anything else.
                    stream.flush()
                    time.sleep(0.35)
                    print("    🎤 ŞİMDİ SÖYLEYİN!")
                    pcm = stream.capture(3.2 if len(phrase) < 16 else 3.8, flush=False)
                    seg, msg = trim_speech(pcm, noise_rms)
                    if seg is None:
                        print(f"    ✗ {msg} — tekrar\n")
                        time.sleep(0.5)
                        continue
                    write_wav(wav_path, seg)
                    row = {
                        "wav_path": str(wav_path.resolve()),
                        "text": normalize_turkish_utf8(phrase),
                        "speaker": "device:user",
                        "rep": rep,
                        "duration_s": round(len(seg) / SAMPLE_RATE, 3),
                        "source": "device",
                    }
                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    mf.flush()
                    print(f"    ✓ {msg}\n")
                    time.sleep(0.4)
                    break
    except KeyboardInterrupt:
        print("\nDurduruldu. Tekrar çalıştırırsanız kaldığı yerden devam eder.")
    finally:
        dropped = stream.dropped
        stream.close()
        print(f"Kayıtlar: {args.out}  (kayıp çerçeve: {dropped})")


if __name__ == "__main__":
    main()
