#!/usr/bin/env python3
"""Fine-tune TurkishCtcNet on recordings captured from the ESP32 INMP441 mic.

Inputs:
  dataset/device/manifest.jsonl   (from training/record_device_samples.py)
  dataset/device/_noise/*.wav     (real ambient room noise, used for augmentation)
  models/turkish_ctc.pt           (current base model)

Held-out split: every 5th repetition of each phrase (rep % 5 == 4) is never trained on.
The fine-tuned model replaces models/turkish_ctc.pt only if held-out device accuracy
improves (the previous model is kept as models/turkish_ctc_base.pt).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from ctc_model import TurkishCtcNet  # noqa: E402
from device_qc import edge_issue  # noqa: E402
from features import extract_fbank_from_int16, read_wav_int16  # noqa: E402
from train_ctc import (  # noqa: E402
    CTC_BLANK_ID,
    CTC_SHORT_FRAMES,
    BucketBatchSampler,
    CtcAudioDataset,
    build_calib_240,
    ctc_collate_fn,
    _ctc_worker_init_fn,
    evaluate_ctc,
    levenshtein_distance,
    load_manifest,
)
from vocab import VOCAB_SIZE, greedy_ctc_decode, normalize_turkish_utf8, score_commands_llr  # noqa: E402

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
}
CONF_THRESH = 0.40
LLR_MARGIN = 0.22


def phrase_to_id() -> dict[str, int]:
    out = {}
    for cid, phrases in DEMO_COMMANDS.items():
        for p in phrases:
            out[normalize_turkish_utf8(p)] = cid
    return out


@torch.no_grad()
def eval_device(model: nn.Module, rows: list[dict], device: torch.device, label: str) -> dict:
    model.eval()
    p2id = phrase_to_id()
    in_ok = in_tot = oov_rej = oov_tot = 0
    edit = chars = 0
    misses: list[str] = []
    for r in rows:
        pcm = read_wav_int16(r["wav_path"])
        feat = extract_fbank_from_int16(pcm, num_frames=CTC_SHORT_FRAMES, left_align=True)
        x = torch.from_numpy(feat).unsqueeze(0).unsqueeze(0).to(device)
        logits = model(x).squeeze(-1).squeeze(0).permute(1, 0).cpu().numpy()
        hyp = greedy_ctc_decode(logits)
        edit += levenshtein_distance(hyp, r["text"])
        chars += max(1, len(r["text"]))
        matched, cid, phrase, conf, _ = score_commands_llr(
            logits, DEMO_COMMANDS, confidence_threshold=CONF_THRESH, llr_margin=LLR_MARGIN
        )
        exp = p2id.get(r["text"])
        if exp is not None:
            in_tot += 1
            if matched and cid == exp:
                in_ok += 1
            else:
                misses.append(f"{r['text']!r} -> {phrase if matched else '-'} (hyp={hyp!r}, conf={conf:.2f})")
        else:
            oov_tot += 1
            if not matched:
                oov_rej += 1
            else:
                misses.append(f"[OOV] {r['text']!r} -> {phrase} (hyp={hyp!r}, conf={conf:.2f})")
    res = {
        "in_acc": in_ok / max(1, in_tot),
        "in_ok": in_ok,
        "in_tot": in_tot,
        "oov_rej": oov_rej,
        "oov_tot": oov_tot,
        "cer": edit / max(1, chars),
    }
    print(
        f"[{label}] device held-out: komut {in_ok}/{in_tot} ({100 * res['in_acc']:.1f}%), "
        f"OOV ret {oov_rej}/{oov_tot}, CER {100 * res['cer']:.1f}%"
    )
    for m in misses[:12]:
        print("    miss:", m)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TurkishCtcNet on ESP32 INMP441 recordings")
    parser.add_argument("--device-dir", type=Path, default=ROOT_DIR / "dataset" / "device")
    parser.add_argument("--ctc-dir", type=Path, default=ROOT_DIR / "dataset" / "ctc")
    parser.add_argument("--models-dir", type=Path, default=ROOT_DIR / "models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device-repeat", type=int, default=0, help="0 = auto (~25%% of each epoch)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dev_rows = load_manifest(args.device_dir / "manifest.jsonl")
    dev_rows = [r for r in dev_rows if Path(r["wav_path"]).exists()]
    cut_rows = [r for r in dev_rows if edge_issue(read_wav_int16(r["wav_path"]))]
    if cut_rows:
        print(f"UYARI: {len(cut_rows)} kesik cihaz kaydı atlanıyor "
              "(record_device_samples.py --audit ile ayıklayıp yeniden kaydedin):")
        for r in cut_rows:
            print("    -", Path(r["wav_path"]).name)
        cut_paths = {r["wav_path"] for r in cut_rows}
        dev_rows = [r for r in dev_rows if r["wav_path"] not in cut_paths]
    if not dev_rows:
        raise SystemExit("dataset/device/manifest.jsonl boş. Önce training/record_device_samples.py ile kayıt alın.")
    dev_test = [r for r in dev_rows if int(r.get("rep", 0)) % 5 == 4]
    dev_train = [r for r in dev_rows if int(r.get("rep", 0)) % 5 != 4]
    print(f"Device recordings: {len(dev_rows)} (train {len(dev_train)}, held-out {len(dev_test)})")

    noise_bank = [read_wav_int16(p) for p in sorted((args.device_dir / "_noise").glob("*.wav"))]
    print(f"Real ambient noise clips: {len(noise_bank)}")

    base_train = load_manifest(args.ctc_dir / "manifest_train.jsonl")
    # Subsample large corpora so fine-tuning completes quickly while preserving multi-speaker regularization
    issai_rows = [r for r in base_train if r.get("source") == "issai"]
    khan_rows = [r for r in base_train if r.get("source") == "khanacademy"]
    other_base = [r for r in base_train if r.get("source") not in ("issai", "khanacademy", "device")]
    if len(issai_rows) > 3000:
        issai_rows = random.Random(args.seed).sample(issai_rows, 3000)
    if len(khan_rows) > 3000:
        khan_rows = random.Random(args.seed + 1).sample(khan_rows, 3000)
    base_train = other_base + issai_rows + khan_rows
    val_rows = sorted(load_manifest(args.ctc_dir / "manifest_val.jsonl"), key=lambda r: float(r.get("duration_s", 2.4)))
    repeat = args.device_repeat or max(1, round(0.35 * len(base_train) / max(1, len(dev_train))))
    train_rows = base_train + dev_train * repeat
    print(f"Fine-tune set: {len(base_train)} base + {len(dev_train)} device x{repeat} = {len(train_rows)}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    base_ckpt_path = args.models_dir / "turkish_ctc.pt"
    ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    model = TurkishCtcNet(num_classes=VOCAB_SIZE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    base_res = eval_device(model, dev_test, device, "ÖNCE")
    base_train_res = eval_device(model, dev_train, device, "ÖNCE/train-reps")
    del base_train_res

    train_ds = CtcAudioDataset(train_rows, augment=True, seed=args.seed, noise_bank=noise_bank)
    val_ds = CtcAudioDataset(val_rows, augment=False, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=BucketBatchSampler(train_rows, batch_size=args.batch_size, seed=args.seed),
        collate_fn=ctc_collate_fn,
        num_workers=4,
        persistent_workers=True,
        worker_init_fn=_ctc_worker_init_fn,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=ctc_collate_fn, num_workers=2)

    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_ID, reduction="sum", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=max(1, len(train_loader)), pct_start=0.1
    )

    best_score = base_res["in_acc"] - 0.5 * base_res["cer"] * 0.1
    best_state = None
    best_res = base_res
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss = 0.0
        tot_chars = 0
        for xs, in_lens, targets, tgt_lens, _, _ in train_loader:
            xs = xs.to(device)
            optimizer.zero_grad()
            logits = model(xs).squeeze(-1)
            log_probs = F.log_softmax(logits, dim=1).permute(2, 0, 1)
            n_chars = max(1, int(tgt_lens.sum().item()))
            loss_sum = ctc_loss_fn(log_probs.cpu(), targets, in_lens, tgt_lens)
            loss = loss_sum / float(n_chars)
            if torch.isnan(loss) or torch.isinf(loss):
                scheduler.step()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss_sum.item())
            tot_chars += n_chars

        res = eval_device(model, dev_test, device, f"epoch {epoch:02d}")
        score = res["in_acc"] - 0.05 * res["cer"]
        if epoch % 5 == 0 or epoch == args.epochs:
            _, val_cer, val_fleurs, val_short, _, _ = evaluate_ctc(model, val_loader, device, ctc_loss_fn)
            print(f"    val CER {100 * val_cer:.1f}% (fleurs {100 * val_fleurs:.1f}%, short {100 * val_short:.1f}%)")
        print(f"    train_loss={tot_loss / max(1, tot_chars):.4f}  ({time.time() - t0:.1f}s)", flush=True)
        if score > best_score:
            best_score = score
            best_res = res
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        print("\nİnce ayar held-out cihaz doğruluğunu iyileştirmedi; mevcut model korunuyor.")
        return

    backup = args.models_dir / "turkish_ctc_base.pt"
    shutil.copy2(base_ckpt_path, backup)
    model.load_state_dict(best_state)
    torch.save(
        {
            "model_state_dict": best_state,
            "vocab_size": VOCAB_SIZE,
            "ctc_frames": CTC_SHORT_FRAMES,
            "finetuned_on_device": True,
            "device_heldout": best_res,
        },
        base_ckpt_path,
    )
    print(
        f"\nKaydedildi: {base_ckpt_path}  (held-out komut {best_res['in_ok']}/{best_res['in_tot']}, "
        f"önce {base_res['in_ok']}/{base_res['in_tot']}); eski model: {backup}"
    )

    calib_rows = dev_train + random.Random(args.seed).sample(base_train, k=min(len(base_train), 64))
    calib_ds = CtcAudioDataset(calib_rows, augment=True, seed=args.seed + 1, noise_bank=noise_bank)
    calib = build_calib_240(calib_ds, count=64, seed=args.seed)
    np.save(args.models_dir / "ctc_calib_features.npy", calib)
    print(f"Calibration features updated: {calib.shape}")


if __name__ == "__main__":
    main()
