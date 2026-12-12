#!/usr/bin/env python3
"""Train TurkishCtcNet on variable-length utterances (google/fleurs + short commands)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from ctc_model import TurkishCtcNet  # noqa: E402
from features import (  # noqa: E402
    FRAME_LENGTH,
    FRAME_SHIFT,
    NUM_MELS,
    extract_fbank_from_int16,
    pad_or_trim_left_aligned,
    read_wav_int16,
    required_samples_for_frames,
)
from vocab import (  # noqa: E402
    CTC_BLANK_ID,
    VOCAB_SIZE,
    encode_text,
    greedy_ctc_decode,
    score_commands_llr,
)

CTC_SHORT_FRAMES = 240
CTC_MAX_FRAMES = 1600
CTC_SUBSAMPLE = 4
CTC_LENGTH_BUCKETS = (240, 480, 720, 960, 1280, 1600)
CTC_SHORT_REQ_SAMPLES = required_samples_for_frames(CTC_SHORT_FRAMES)  # 38640

DEFAULT_CTC_DIR = ROOT_DIR / "dataset" / "ctc"
DEFAULT_MODELS_DIR = ROOT_DIR / "models"


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def load_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_num_frames_mult4(num_samples: int) -> int:
    if num_samples <= CTC_SHORT_REQ_SAMPLES:
        return CTC_SHORT_FRAMES
    raw_frames = (num_samples - (FRAME_LENGTH - FRAME_SHIFT) + FRAME_SHIFT - 1) // FRAME_SHIFT
    mult4 = ((raw_frames + 3) // 4) * 4
    return min(CTC_MAX_FRAMES, max(CTC_SHORT_FRAMES, mult4))


class BucketBatchSampler(Sampler[list[int]]):
    """Group utterances of similar duration with mild jitter so BatchNorm & padding stay efficient."""

    def __init__(self, rows: list[dict], batch_size: int, seed: int = 42) -> None:
        self.durations = [float(r.get("duration_s", 2.4)) for r in rows]
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        jitter = self.rng.uniform(-0.4, 0.4, size=len(self.durations))
        order = sorted(range(len(self.durations)), key=lambda i: self.durations[i] + float(jitter[i]))
        batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
        self.rng.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self) -> int:
        return (len(self.durations) + self.batch_size - 1) // self.batch_size


class CtcAudioDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        augment: bool = False,
        seed: int = 42,
        noise_bank: list[np.ndarray] | None = None,
    ) -> None:
        self.rows = rows
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.noise_bank = [n.astype(np.float32) for n in (noise_bank or []) if len(n) > 1600]

    def _real_noise(self, length: int, target_std: float) -> np.ndarray:
        src = self.noise_bank[int(self.rng.integers(0, len(self.noise_bank)))]
        if len(src) < length:
            src = np.tile(src, int(np.ceil(length / len(src))) + 1)
        start = int(self.rng.integers(0, len(src) - length + 1))
        seg = src[start : start + length] - float(np.mean(src))
        std = float(np.std(seg)) + 1e-6
        return seg * (target_std / std)

    def __len__(self) -> int:
        return len(self.rows)

    def _augment_waveform(self, pcm: np.ndarray, tokens_len: int) -> tuple[np.ndarray, int]:
        raw = np.asarray(pcm, dtype=np.float32).reshape(-1)

        # Speed perturbation (0.82x - 1.18x), keeping enough frames for CTC targets
        if len(raw) > 160 and self.rng.random() < 0.60:
            speed = float(self.rng.uniform(0.82, 1.18))
            new_len = max(160, int(round(len(raw) / speed)))
            if (new_len // (FRAME_SHIFT * CTC_SUBSAMPLE)) > (tokens_len + 2):
                x_old = np.linspace(0.0, 1.0, num=len(raw), dtype=np.float64)
                x_new = np.linspace(0.0, 1.0, num=new_len, dtype=np.float64)
                raw = np.interp(x_new, x_old, raw).astype(np.float32)

        # Synthetic 2-tap room reverb (early reflections: 15-60ms & 60-112ms)
        if self.rng.random() < 0.40:
            reverb = np.zeros_like(raw)
            d1 = int(self.rng.integers(240, 961))
            g1 = float(self.rng.uniform(0.15, 0.35))
            if d1 < len(raw):
                reverb[d1:] += raw[:-d1] * g1
            d2 = int(self.rng.integers(960, 1801))
            g2 = float(self.rng.uniform(0.08, 0.22))
            if d2 < len(raw):
                reverb[d2:] += raw[:-d2] * g2
            raw = raw + reverb

        # Random 1st-order microphone EQ tilt modeling INMP441 spectral variance
        if len(raw) > 16 and self.rng.random() < 0.50:
            alpha = float(self.rng.uniform(-0.30, 0.30))
            tilted = raw.copy()
            tilted[1:] = raw[1:] - np.float32(alpha) * raw[:-1]
            raw = tilted

        n_frames = compute_num_frames_mult4(len(raw))
        req_samples = required_samples_for_frames(n_frames)

        if len(raw) <= CTC_SHORT_REQ_SAMPLES - 3200:
            max_lead = min(14400, CTC_SHORT_REQ_SAMPLES - len(raw))
            lead = int(self.rng.integers(0, max_lead + 1))
        else:
            lead = 0
        audio = pad_or_trim_left_aligned(
            np.clip(raw, -32768.0, 32767.0).astype(np.int16),
            req_samples,
            lead_samples=lead,
        ).astype(np.float32)

        audio = audio * float(self.rng.uniform(0.5, 1.8))

        # Colored room noise matched to INMP441 ambient floor (target 2-24 dB SNR)
        if self.rng.random() < 0.80:
            sig_rms = max(100.0, float(np.sqrt(np.mean(audio ** 2))))
            snr_db = float(self.rng.uniform(2.0, 24.0))
            noise_std = float(np.clip(sig_rms / (10.0 ** (snr_db / 20.0)), 30.0, 750.0))
            if self.noise_bank and self.rng.random() < 0.70:
                audio = audio + self._real_noise(len(audio), noise_std)
                return self._finish_audio(audio), n_frames
            white = self.rng.normal(0.0, noise_std * 0.65, size=audio.shape).astype(np.float32)
            rumble_raw = self.rng.normal(0.0, noise_std * 0.75, size=audio.shape).astype(np.float32)
            rumble = np.convolve(
                rumble_raw, np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32), mode="same"
            )
            audio = audio + white + rumble

        return self._finish_audio(audio), n_frames

    def _finish_audio(self, audio: np.ndarray) -> np.ndarray:
        # Occasional mild tanh soft-clipping for robustness on close speakers
        if self.rng.random() < 0.15:
            knee = float(self.rng.uniform(14000.0, 26000.0))
            headroom = max(1.0, 32767.0 - knee)
            over = audio > knee
            under = audio < -knee
            if np.any(over):
                audio[over] = knee + headroom * np.tanh((audio[over] - knee) / headroom)
            if np.any(under):
                audio[under] = -knee + headroom * np.tanh((audio[under] + knee) / headroom)

        return np.clip(audio, -32768.0, 32767.0).astype(np.int16)

    def _spec_augment(self, feat: np.ndarray) -> np.ndarray:
        out = feat.copy()
        n_frames = out.shape[0]
        max_tw = max(2, min(24, n_frames // 10))
        for _ in range(2):
            if self.rng.random() < 0.60:
                t_width = int(self.rng.integers(1, max_tw))
                t0 = int(self.rng.integers(0, max(1, n_frames - t_width)))
                out[t0 : t0 + t_width, :] = 0.0
        for _ in range(2):
            if self.rng.random() < 0.60:
                f_width = int(self.rng.integers(1, 7))
                f0 = int(self.rng.integers(0, max(1, NUM_MELS - f_width)))
                out[:, f0 : f0 + f_width] = 0.0
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        row = self.rows[idx]
        pcm = read_wav_int16(row["wav_path"])
        tokens = encode_text(row["text"])

        if self.augment:
            pcm_aug, n_frames = self._augment_waveform(pcm, len(tokens))
            feat = extract_fbank_from_int16(pcm_aug, num_frames=n_frames, left_align=True)
            feat = self._spec_augment(feat)
        else:
            n_frames = compute_num_frames_mult4(len(pcm))
            feat = extract_fbank_from_int16(pcm, num_frames=n_frames, left_align=True)

        return (
            torch.from_numpy(feat).unsqueeze(0),  # [1, n_frames, 40]
            torch.tensor(tokens, dtype=torch.long),
            row["text"],
            row.get("source", ""),
        )


def ctc_collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor, str, str]]):
    raw_max_t = max(b[0].shape[1] for b in batch)
    max_t = next((b for b in CTC_LENGTH_BUCKETS if b >= raw_max_t), CTC_MAX_FRAMES)
    xs_list = []
    input_lengths = []
    for feat, _, _, _ in batch:
        t_i = feat.shape[1]
        if t_i < max_t:
            padded = F.pad(feat, (0, 0, 0, max_t - t_i), value=0.0)
        else:
            padded = feat
        xs_list.append(padded)
        input_lengths.append(t_i // CTC_SUBSAMPLE)

    xs = torch.stack(xs_list, dim=0)  # [B, 1, max_t, 40]
    targets = torch.cat([b[1] for b in batch], dim=0)
    target_lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    texts = [b[2] for b in batch]
    sources = [b[3] for b in batch]
    return xs, torch.tensor(input_lengths, dtype=torch.long), targets, target_lengths, texts, sources


def evaluate_ctc(
    model: nn.Module, loader: DataLoader, device: torch.device, ctc_loss_fn: nn.CTCLoss
) -> tuple[float, float, float, float, list[tuple[np.ndarray, str, str]], list[tuple[str, str, str]]]:
    model.eval()
    total_loss = 0.0
    total_chars = 0
    edit_dist_sum = 0
    char_len_sum = 0
    fleurs_edit_sum = 0
    fleurs_char_sum = 0
    short_edit_sum = 0
    short_char_sum = 0
    short_preds: list[tuple[np.ndarray, str, str]] = []
    samples: list[tuple[str, str, str]] = []

    with torch.no_grad():
        for xs, input_lengths, targets, target_lengths, texts, sources in loader:
            xs = xs.to(device)
            logits = model(xs).squeeze(-1)  # [B, 31, T_out]
            log_probs_tbc = F.log_softmax(logits, dim=1).permute(2, 0, 1)  # [T_out, B, 31]

            loss = ctc_loss_fn(log_probs_tbc.cpu(), targets, input_lengths, target_lengths)
            if not torch.isnan(loss) and not torch.isinf(loss):
                total_loss += float(loss.item())
                total_chars += int(target_lengths.sum().item())

            logits_btc = logits.permute(0, 2, 1).cpu().numpy()
            for i, ref_text in enumerate(texts):
                t_len = int(input_lengths[i].item())
                seq = logits_btc[i, :t_len]
                hyp = greedy_ctc_decode(seq)
                dist = levenshtein_distance(hyp, ref_text)
                rlen = max(1, len(ref_text))
                edit_dist_sum += dist
                char_len_sum += rlen
                if sources[i].startswith("fleurs"):
                    fleurs_edit_sum += dist
                    fleurs_char_sum += rlen
                else:
                    short_edit_sum += dist
                    short_char_sum += rlen
                if t_len == (CTC_SHORT_FRAMES // CTC_SUBSAMPLE):
                    short_preds.append((seq, ref_text, sources[i]))
                if len(samples) < 8:
                    samples.append((sources[i], ref_text, hyp))

    avg_loss = total_loss / max(1, total_chars)
    cer = float(edit_dist_sum) / float(max(1, char_len_sum))
    fleurs_cer = float(fleurs_edit_sum) / float(max(1, fleurs_char_sum))
    short_cer = float(short_edit_sum) / float(max(1, short_char_sum))
    return avg_loss, cer, fleurs_cer, short_cer, short_preds, samples


def evaluate_dynamic_commands(short_preds: list[tuple[np.ndarray, str, str]]) -> None:
    if not short_preds:
        return
    unique_texts = sorted({txt for _, txt, _ in short_preds})[:20]
    commands = {idx + 1: [txt] for idx, txt in enumerate(unique_texts)}
    text_to_id = {txt: idx + 1 for idx, txt in enumerate(unique_texts)}

    correct = 0
    total = 0
    for logits_tc, ref_text, _ in short_preds:
        if ref_text not in text_to_id:
            continue
        matched, pred_id, _, _, _ = score_commands_llr(
            logits_tc, commands, confidence_threshold=0.45, llr_margin=0.05
        )
        if matched and pred_id == text_to_id[ref_text]:
            correct += 1
        total += 1
    if total > 0:
        print(
            f"Dynamic Command LLR Match Accuracy ({len(commands)} short phrases): "
            f"{correct}/{total} ({100.0 * correct / total:.1f}%)"
        )


def build_calib_240(train_ds: CtcAudioDataset, count: int = 64, seed: int = 42) -> np.ndarray:
    """Build [N, 1, 240, 40] calibration features with light INMP441 room noise."""
    rng = np.random.default_rng(seed)
    n = min(count, len(train_ds))
    chosen = rng.choice(len(train_ds), size=n, replace=False)
    calib_feats = []
    for idx in chosen:
        feat_tensor, _, _, _ = train_ds[int(idx)]  # [1, T, 40]
        t_len = feat_tensor.shape[1]
        if t_len == CTC_SHORT_FRAMES:
            crop = feat_tensor
        else:
            start = int(rng.integers(0, t_len - CTC_SHORT_FRAMES + 1))
            crop = feat_tensor[:, start : start + CTC_SHORT_FRAMES, :]
        calib_feats.append(crop.numpy())
    return np.stack(calib_feats, axis=0).astype(np.float32)


def _ctc_worker_init_fn(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(42 + worker_id * 997)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TurkishCtcNet acoustic model.")
    parser.add_argument("--ctc-dir", type=Path, default=DEFAULT_CTC_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-issai", type=int, default=20000)
    parser.add_argument("--max-khanacademy", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_rows = load_manifest(args.ctc_dir / "manifest_train.jsonl")
    val_rows = load_manifest(args.ctc_dir / "manifest_val.jsonl")
    test_rows = load_manifest(args.ctc_dir / "manifest_test.jsonl")

    if not train_rows:
        raise SystemExit(
            f"No training manifest found at {args.ctc_dir / 'manifest_train.jsonl'}.\n"
            "Run training/prepare_ctc_data.py first."
        )

    if args.max_issai > 0:
        issai_rows = [r for r in train_rows if r.get("source") == "issai"]
        if len(issai_rows) > args.max_issai:
            rng_sub = random.Random(args.seed)
            kept_issai = rng_sub.sample(issai_rows, args.max_issai)
            other_rows = [r for r in train_rows if r.get("source") != "issai"]
            train_rows = other_rows + kept_issai

    if args.max_khanacademy > 0:
        khan_rows = [r for r in train_rows if r.get("source") == "khanacademy"]
        if len(khan_rows) > args.max_khanacademy:
            rng_sub = random.Random(args.seed + 1)
            kept_khan = rng_sub.sample(khan_rows, args.max_khanacademy)
            other_rows = [r for r in train_rows if r.get("source") != "khanacademy"]
            train_rows = other_rows + kept_khan

    real_train_rows = [r for r in train_rows if r.get("source") == "real"]
    if real_train_rows:
        train_rows = list(train_rows) + real_train_rows

    if val_rows:
        val_rows = sorted(val_rows, key=lambda r: float(r.get("duration_s", 2.4)))
    if test_rows:
        test_rows = sorted(test_rows, key=lambda r: float(r.get("duration_s", 2.4)))

    noise_dir = ROOT_DIR / "dataset" / "device" / "_noise"
    noise_bank = [read_wav_int16(p) for p in sorted(noise_dir.glob("*.wav"))] if noise_dir.exists() else []
    print(f"CTC dataset -> train: {len(train_rows)}, val: {len(val_rows)}, test: {len(test_rows)}, real_noise: {len(noise_bank)}")
    train_ds = CtcAudioDataset(train_rows, augment=True, seed=args.seed, noise_bank=noise_bank)
    val_ds = CtcAudioDataset(val_rows if val_rows else train_rows[:64], augment=False, seed=args.seed)
    test_ds = CtcAudioDataset(test_rows if test_rows else val_rows, augment=False, seed=args.seed)

    train_sampler = BucketBatchSampler(train_rows, batch_size=args.batch_size, seed=args.seed)
    nw = max(0, int(args.num_workers))
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        collate_fn=ctc_collate_fn,
        num_workers=nw,
        persistent_workers=(nw > 0),
        worker_init_fn=_ctc_worker_init_fn if nw > 0 else None,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=ctc_collate_fn, num_workers=min(2, nw))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=ctc_collate_fn, num_workers=min(2, nw))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training CTC model on device: {device}")

    model = TurkishCtcNet(num_classes=VOCAB_SIZE).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    ctc_loss_fn = nn.CTCLoss(blank=CTC_BLANK_ID, reduction="sum", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=3e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.15,
    )

    args.models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.models_dir / "turkish_ctc.pt"

    best_cer = float("inf")
    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.time()
        model.train()
        total_loss = 0.0
        total_chars = 0
        for xs, input_lengths, targets, target_lengths, _, _ in train_loader:
            xs = xs.to(device)
            optimizer.zero_grad()
            logits = model(xs).squeeze(-1)  # [B, 31, T_out]
            log_probs_tbc = F.log_softmax(logits, dim=1).permute(2, 0, 1)  # [T_out, B, 31]

            char_count = max(1, int(target_lengths.sum().item()))
            loss_sum = ctc_loss_fn(log_probs_tbc.cpu(), targets, input_lengths, target_lengths)
            loss = loss_sum / float(char_count)
            if torch.isnan(loss) or torch.isinf(loss):
                scheduler.step()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss_sum.item())
            total_chars += char_count

        train_loss = total_loss / max(1, total_chars)
        val_loss, val_cer, val_fleurs_cer, val_short_cer, _, _ = evaluate_ctc(model, val_loader, device, ctc_loss_fn)
        if val_cer <= best_cer:
            best_cer = val_cer
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab_size": VOCAB_SIZE,
                    "ctc_frames": CTC_SHORT_FRAMES,
                    "val_cer": val_cer,
                    "val_fleurs_cer": val_fleurs_cer,
                    "val_short_cer": val_short_cer,
                    "val_loss": val_loss,
                },
                ckpt_path,
            )

        elapsed_s = time.time() - epoch_t0
        if epoch == 1 or epoch % 2 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} "
                f"| val_loss={val_loss:.4f} val_cer={val_cer * 100:.2f}% "
                f"(fleurs={val_fleurs_cer * 100:.2f}% short={val_short_cer * 100:.2f}%, "
                f"best={best_cer * 100:.2f}%, {elapsed_s:.1f}s)",
                flush=True,
            )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_cer, test_fleurs_cer, test_short_cer, short_preds, samples = evaluate_ctc(
        model, test_loader, device, ctc_loss_fn
    )
    print(
        f"\nTest Loss: {test_loss:.4f} | Test CER: {test_cer * 100:.2f}% "
        f"(fleurs={test_fleurs_cer * 100:.2f}%, short={test_short_cer * 100:.2f}%)"
    )
    evaluate_dynamic_commands(short_preds)
    print("Sample greedy transcripts:")
    for src, ref_txt, hyp_txt in samples[:5]:
        print(f"  [{src}] ref='{ref_txt}' | hyp='{hyp_txt}'")

    calib_arr = build_calib_240(train_ds, count=64, seed=args.seed)
    calib_path = args.models_dir / "ctc_calib_features.npy"
    np.save(calib_path, calib_arr)
    print(f"Saved CTC checkpoint: {ckpt_path}")
    print(f"Saved CTC calibration features ({calib_arr.shape}): {calib_path}")


if __name__ == "__main__":
    main()
