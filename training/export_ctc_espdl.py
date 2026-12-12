#!/usr/bin/env python3
"""Quantize TurkishCtcNet to w8a16 .espdl via esp-ppq and stage for dynamic_commands_demo."""

from __future__ import annotations

import argparse
import inspect
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from ctc_model import TurkishCtcNet  # noqa: E402
from features import NUM_MELS  # noqa: E402
from vocab import VOCAB_SIZE  # noqa: E402

CTC_FRAMES = 240
DEFAULT_CKPT = ROOT_DIR / "models" / "turkish_ctc.pt"
DEFAULT_CALIB = ROOT_DIR / "models" / "ctc_calib_features.npy"
DEFAULT_OUT = ROOT_DIR / "models" / "turkish_ctc.espdl"
SAMPLE_DIR = ROOT_DIR / "sample" / "dynamic_commands_demo"
SAMPLE_MODEL_DST = SAMPLE_DIR / "main" / "models" / "turkish_ctc.espdl"
SAMPLE_MAIN_CMAKE = SAMPLE_DIR / "main" / "CMakeLists.txt"
SAMPLE_CACHED_ASM = SAMPLE_DIR / ".pio" / "build" / "esp32s3" / "esp-idf" / "main" / "turkish_ctc.espdl.S"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TurkishCtcNet to .espdl")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--target", default="esp32s3")
    parser.add_argument("--quant-type", default="w8a16", choices=["w8a8", "w8a16", "w16a16"])
    parser.add_argument("--no-copy-sample", action="store_true")
    args = parser.parse_args()

    try:
        from esp_ppq.api import espdl_quantize_torch  # type: ignore
    except ImportError as exc:
        raise SystemExit("esp-ppq is required: pip install esp-ppq") from exc

    if not args.ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {args.ckpt}. Run training/train_ctc.py first.")
    if not args.calib.exists():
        raise SystemExit(f"Calibration data not found: {args.calib}. Run training/train_ctc.py first.")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    vocab_size = int(ckpt.get("vocab_size", VOCAB_SIZE))
    model = TurkishCtcNet(num_classes=vocab_size)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    calib_data = np.load(args.calib).astype(np.float32)  # [N, 1, 240, 40]
    calib_tensors = [torch.from_numpy(calib_data[i : i + 1]) for i in range(len(calib_data))]
    calib_steps = min(32, len(calib_tensors))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sig = inspect.signature(espdl_quantize_torch)
    kwargs: dict[str, object] = {
        "model": model,
        "espdl_export_file": str(args.out),
        "calib_dataloader": calib_tensors,
        "calib_steps": calib_steps,
        "input_shape": [1, 1, CTC_FRAMES, NUM_MELS],
        "target": args.target,
        "device": "cpu",
    }
    if "quant_type" in sig.parameters:
        kwargs["quant_type"] = args.quant_type
    elif "num_of_bits" in sig.parameters:
        kwargs["num_of_bits"] = 16 if args.quant_type == "w16a16" else 8

    if "collate_fn" in sig.parameters:
        kwargs["collate_fn"] = lambda batch: batch.to("cpu")

    espdl_quantize_torch(**kwargs)
    print(f"Exported ESP-DL CTC model ({args.quant_type}): {args.out} ({args.out.stat().st_size / 1024.0:.1f} KB)")

    if not args.no_copy_sample:
        SAMPLE_MODEL_DST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out, SAMPLE_MODEL_DST)
        if SAMPLE_CACHED_ASM.exists():
            SAMPLE_CACHED_ASM.unlink()
        if SAMPLE_MAIN_CMAKE.exists():
            SAMPLE_MAIN_CMAKE.touch()
        print(f"Copied model to sample firmware: {SAMPLE_MODEL_DST}")


if __name__ == "__main__":
    main()
