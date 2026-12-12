#!/usr/bin/env python3
"""Run Python<->C++ Fbank parity, Turkish vocab parity, and host C++ unit tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from features import SAMPLE_RATE, extract_fbank_from_int16, required_samples_for_frames  # noqa: E402
from vocab import encode_text  # noqa: E402


def make_test_waveform(num_samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples, dtype=np.float64) / float(SAMPLE_RATE)
    signal = (
        0.35 * np.sin(2.0 * np.pi * 240.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1150.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 3400.0 * t)
        + 0.05 * rng.normal(0.0, 1.0, size=num_samples)
    )
    return np.clip(signal * 16000.0, -32768, 32767).astype(np.int16)


def main() -> None:
    build_dir = ROOT_DIR / "tests" / "host" / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    pcm240 = make_test_waveform(required_samples_for_frames(240), seed=54321)
    fbank240 = extract_fbank_from_int16(pcm240, num_frames=240, left_align=False).astype(np.float32)

    vocab_toks = np.array(encode_text("KLİMAYI 24 DERECE YAP!"), dtype=np.int32)

    pcm240_bin = build_dir / "test_pcm_240.bin"
    fbank240_bin = build_dir / "expected_fbank_240.bin"
    vocab_bin = build_dir / "expected_vocab_toks.bin"
    test_exe = build_dir / "test_core"

    pcm240.tofile(pcm240_bin)
    fbank240.tofile(fbank240_bin)
    vocab_toks.tofile(vocab_bin)

    src_dir = ROOT_DIR / "components" / "esp_tr_vr" / "src"
    inc_dir = ROOT_DIR / "components" / "esp_tr_vr" / "include"

    compile_cmd = [
        "/usr/bin/clang++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc_dir}",
        f"-I{src_dir}",
        str(ROOT_DIR / "tests" / "host" / "test_core.cpp"),
        str(src_dir / "tr_vr_fbank.cpp"),
        str(src_dir / "tr_vr_vad.cpp"),
        str(src_dir / "tr_vr_normalizer.cpp"),
        str(src_dir / "tr_vr_vocab.cpp"),
        str(src_dir / "tr_vr_ctc_decoder.cpp"),
        "-o",
        str(test_exe),
    ]
    print("Compiling host C++ tests...")
    subprocess.run(compile_cmd, check=True)

    print("Running host C++ tests...")
    subprocess.run(
        [
            str(test_exe),
            str(pcm240_bin),
            str(fbank240_bin),
            str(vocab_bin),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
