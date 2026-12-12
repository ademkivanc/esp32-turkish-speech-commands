#!/usr/bin/env python3
"""Prepare manifest_{train,val,test}.jsonl for Turkish CTC acoustic training."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "training"))

from features import SAMPLE_RATE, read_wav_int16  # noqa: E402
from vocab import encode_text, normalize_turkish_utf8  # noqa: E402

DEFAULT_CTC_DIR = ROOT_DIR / "dataset" / "ctc"
FLEURS_BASE_URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/tr_tr"
OPENSLR108_URL = "https://openslr.trmal.net/resources/108/TR.tgz"
ISSAI_TSC_URL = "https://huggingface.co/datasets/issai/Turkish_Speech_Corpus/resolve/main/ISSAI_TSC_218.tar.gz"

BOOTSTRAP_PHRASES = [
    "ışığı aç", "ışığı kapat", "ışıkları aç", "ışıkları kapat", "lambayı aç", "lambayı kapat",
    "salondaki ışığı aç", "mutfaktaki ışığı kapat", "yatak odası lambasını yak", "koridoru aydınlat",
    "kırmızı", "yeşil", "mavi", "sarı", "beyaz", "turuncu", "mor", "pembe", "kırmızı yak", "yeşil yak",
    "mavi ışık", "sarı ışık", "parlaklığı artır", "parlaklığı azalt", "ekranı aç", "ekranı kapat",
    "sesi aç", "sesi kıs", "sesi artır", "sesi azalt", "sesi tamamen kapat", "sessize al",
    "müziği başlat", "müziği durdur", "şarkıyı değiştir", "sonraki parça", "önceki parça", "duraklat",
    "devam et", "başlat", "durdur", "iptal et", "onayla", "evet", "hayır", "tamam", "bekle",
    "klimayı aç", "klimayı kapat", "klimayı yirmi dört derece yap", "klimayı yirmi iki dereceye ayarla",
    "sıcaklığı artır", "sıcaklığı düşür", "odayı ısıt", "odayı soğut", "fanı çalıştır", "fanı durdur",
    "perdeyi aç", "perdeyi kapat", "panjuru indir", "panjuru kaldır", "kapıyı aç", "kapıyı kilitle",
    "pencereyi aç", "pencereyi kapat", "alarmı kur", "alarmı kapat", "alarmı ertele", "zamanlayıcı kur",
    "saat kaç", "bugün günlerden ne", "hava durumu nasıl", "sıcaklık kaç derece", "nem oranı nedir",
    "kahve makinesini çalıştır", "çay suyunu ısıt", "fırını aç", "fırını kapat", "bulaşık makinesi",
    "çamaşır makinesi", "süpürgeyi başlat", "süpürgeyi şarja gönder", "robotu durdur", "evi temizle",
    "televizyonu aç", "televizyonu kapat", "kanalı değiştir", "bir sonraki kanal", "sesi yükselt",
    "radyoyu aç", "radyoyu kapat", "haberleri oku", "trafiği kontrol et", "yol tarifi ver",
    "sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz",
    "on", "on beş", "yirmi", "yirmi beş", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen",
    "doksan", "yüz", "iki yüz", "beş yüz", "bin", "yüzde elli", "yüzde yetmiş", "yüzde yüz",
    "sağa dön", "sola dön", "ileri git", "geri gel", "yukarı çık", "aşağı in", "hızı artır", "yavaşla",
    "kamera kaydını başlat", "fotoğraf çek", "video kaydet", "ışık seviyesini düşür", "gece modu",
    "gündüz modu", "sinema modu", "uyku moduna geç", "uyanma zamanı", "evden çıkıyorum", "eve geldim",
    "misafir geldi", "parti modu", "çalışma modu", "sessiz mod", "tasarruf modu", "normal mod",
    "günaydın", "iyi akşamlar", "iyi geceler", "merhaba", "nasılsın", "teşekkür ederim", "görüşürüz",
    "bugün hava çok güzel", "yarın yağmur yağacak", "pazar günü buluşalım", "hafta sonu planı",
    "bilgisayarı aç", "bilgisayarı kapat", "telefonu şarja tak", "interneti kontrol et", "modem kapalı",
    "balkon kapısı açık", "bahçe sulamasını başlat", "garaj kapısını aç", "garaj kapısını kapat",
    "kombiyi aç", "kombiyi kapat", "kombiyi kırk beş derece yap", "kaloriferi kıs", "havalandırmayı aç",
]


def _run_curl(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-L",
        "-C",
        "-",
        "-f",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--progress-bar",
        "-o",
        str(dst),
        url,
    ]
    print(f"Downloading {url} -> {dst}")
    subprocess.run(cmd, check=True)


def collect_fleurs_tr(out_dir: Path, max_dur: float = 16.0, max_train: int = 0) -> tuple[list[dict], list[dict]]:
    """
    Download and index google/fleurs tr_tr directly via resumable curl.
    Returns (train_entries, dev_entries).
    """
    fleurs_dir = out_dir / "fleurs"
    fleurs_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict]] = {"train": [], "dev": []}
    for split in ("dev", "train"):
        tsv_path = fleurs_dir / f"{split}.tsv"
        tar_path = fleurs_dir / f"{split}.tar.gz"
        extract_dir = fleurs_dir / split
        done_flag = extract_dir / ".extracted"

        if not tsv_path.exists():
            _run_curl(f"{FLEURS_BASE_URL}/{split}.tsv", tsv_path)
        if not done_flag.exists():
            _run_curl(f"{FLEURS_BASE_URL}/audio/{split}.tar.gz", tar_path)
            extract_dir.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {tar_path.name} -> {extract_dir} ...")
            subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(extract_dir)], check=True)
            done_flag.write_text("ok\n", encoding="utf-8")

        wav_index = {p.name: p.resolve() for p in extract_dir.rglob("*.wav")}
        print(f"[FLEURS {split}] Indexed {len(wav_index)} WAV files")

        kept = 0
        skipped_len = 0
        with tsv_path.open("r", encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 6:
                    continue
                utt_id, fname = cols[0].strip(), cols[1].strip()
                raw_text = cols[3].strip() if cols[3].strip() else cols[2].strip()
                n_samples = int(cols[5].strip())
                dur = float(n_samples) / float(SAMPLE_RATE)
                if dur < 0.40 or dur > max_dur:
                    skipped_len += 1
                    continue

                wav_path = wav_index.get(fname)
                if wav_path is None or not wav_path.exists():
                    continue

                norm = normalize_turkish_utf8(raw_text)
                toks = encode_text(norm)
                max_toks = int(dur * 25.0) - 2
                if len(toks) < 2 or len(toks) > max_toks:
                    skipped_len += 1
                    continue

                results[split].append(
                    {
                        "wav_path": str(wav_path),
                        "text": norm,
                        "speaker": f"fleurs:{split}:{utt_id}",
                        "duration_s": round(dur, 3),
                        "source": "fleurs",
                    }
                )
                kept += 1
                if split == "train" and max_train > 0 and kept >= max_train:
                    break

        print(f"[FLEURS {split}] Kept {kept} utterances (filtered {skipped_len} >{max_dur:.1f}s/short)")

    return results["train"], results["dev"]


def _filter_pair(
    audio_path: Path, raw_text: str, max_dur: float, speaker: str, source: str
) -> dict | None:
    try:
        info = sf.info(str(audio_path))
    except Exception:
        return None
    if info.samplerate != SAMPLE_RATE or info.channels != 1:
        return None
    dur = float(info.duration)
    if dur < 0.40 or dur > max_dur:
        return None
    norm = normalize_turkish_utf8(raw_text)
    toks = encode_text(norm)
    max_toks = int(dur * 25.0) - 2
    if len(toks) < 2 or len(toks) > max_toks:
        return None
    return {
        "wav_path": str(audio_path.resolve()),
        "text": norm,
        "speaker": speaker,
        "duration_s": round(dur, 3),
        "source": source,
    }


def collect_openslr108_tr(
    out_dir: Path, max_dur: float = 16.0, seed: int = 42
) -> tuple[list[dict], list[dict], list[dict]]:
    """Download/index OpenSLR 108 (MediaSpeech Turkish) and split 90/5/5."""
    slr_dir = out_dir / "openslr108"
    tar_path = slr_dir / "TR.tgz"
    raw_dir = slr_dir / "raw"
    done_flag = raw_dir / ".extracted"

    if not done_flag.exists():
        if not tar_path.exists():
            _run_curl(OPENSLR108_URL, tar_path)
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {tar_path.name} -> {raw_dir} ...")
        subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(raw_dir)], check=True)
        done_flag.write_text("ok\n", encoding="utf-8")

    entries: list[dict] = []
    flacs = sorted(raw_dir.rglob("*.flac"))
    for flac in flacs:
        txt_path = flac.with_suffix(".txt")
        if not txt_path.exists():
            continue
        raw_text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
        row = _filter_pair(
            flac, raw_text, max_dur, speaker=f"openslr108:{flac.stem}", source="openslr108"
        )
        if row is not None:
            entries.append(row)

    print(f"[OpenSLR 108] Kept {len(entries)}/{len(flacs)} utterances")
    return split_entries_by_speaker(entries, 0.05, 0.05, seed)


def collect_issai_tr(
    out_dir: Path,
    max_dur: float = 16.0,
    max_train: int = 15000,
    max_dev: int = 800,
    max_test: int = 800,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Stream-extract a disk-safe subset of issai/Turkish_Speech_Corpus without saving the 21 GB tarball."""
    issai_dir = out_dir / "issai"
    done_flag = issai_dir / ".extracted"
    caps = {"Train": max_train, "Dev": max_dev, "Test": max_test}

    if not done_flag.exists():
        issai_dir.mkdir(parents=True, exist_ok=True)
        for sp in caps:
            (issai_dir / sp).mkdir(parents=True, exist_ok=True)

        print(f"Streaming {ISSAI_TSC_URL} (target Train={max_train}, Dev={max_dev}, Test={max_test}) ...")
        proc = subprocess.Popen(
            ["curl", "-sL", "--retry", "5", ISSAI_TSC_URL],
            stdout=subprocess.PIPE,
        )
        assert proc.stdout is not None
        seen_wav: dict[str, set[str]] = {sp: set() for sp in caps}
        seen_txt: dict[str, set[str]] = {sp: set() for sp in caps}
        paired_cnt: dict[str, int] = {sp: 0 for sp in caps}

        try:
            tf = tarfile.open(fileobj=proc.stdout, mode="r|gz")
            for member in tf:
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                if len(parts) < 3:
                    continue
                split = parts[-2]
                if split not in caps:
                    continue
                fname = parts[-1]
                stem, ext = Path(fname).stem, Path(fname).suffix.lower()
                if ext not in (".wav", ".txt"):
                    continue

                already_paired = stem in seen_wav[split] and stem in seen_txt[split]
                if not already_paired and paired_cnt[split] >= caps[split]:
                    # Keep saving the missing half of an already-started stem if needed
                    if stem not in seen_wav[split] and stem not in seen_txt[split]:
                        continue

                dst = issai_dir / split / fname
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                dst.write_bytes(fobj.read())

                if ext == ".wav":
                    seen_wav[split].add(stem)
                else:
                    seen_txt[split].add(stem)

                if stem in seen_wav[split] and stem in seen_txt[split]:
                    paired_cnt[split] += 1
                    if paired_cnt[split] % 2000 == 0:
                        print(f"  [ISSAI {split}] paired {paired_cnt[split]}/{caps[split]}", flush=True)

                if paired_cnt["Train"] >= max_train and paired_cnt["Dev"] >= max_dev and paired_cnt["Test"] >= max_test:
                    break
        finally:
            proc.terminate()
            proc.wait()

        done_flag.write_text(json.dumps(paired_cnt) + "\n", encoding="utf-8")
        print(f"[ISSAI stream] Extracted pairs: {paired_cnt}")

    split_entries: dict[str, list[dict]] = {"Train": [], "Dev": [], "Test": []}
    for sp in ("Train", "Dev", "Test"):
        sp_dir = issai_dir / sp
        if not sp_dir.exists():
            continue
        wavs = sorted(sp_dir.glob("*.wav"))
        for wav in wavs:
            txt_path = wav.with_suffix(".txt")
            if not txt_path.exists():
                continue
            raw_text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
            row = _filter_pair(
                wav, raw_text, max_dur, speaker=f"issai:{sp}:{wav.stem}", source="issai"
            )
            if row is not None:
                split_entries[sp].append(row)
        print(f"[ISSAI {sp}] Kept {len(split_entries[sp])}/{len(wavs)} utterances")

    return split_entries["Train"], split_entries["Dev"], split_entries["Test"]


KHAN_BASE_URL = "https://huggingface.co/datasets/ysdede/khanacademy-turkish/resolve/main/data"
KHAN_FILES = (
    ("train", "train-00000-of-00003.parquet"),
    ("train", "train-00001-of-00003.parquet"),
    ("train", "train-00002-of-00003.parquet"),
    ("test", "test-00000-of-00001.parquet"),
)


def collect_khanacademy_tr(
    out_dir: Path,
    max_dur: float = 16.0,
    max_train: int = 0,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Extract and filter ysdede/khanacademy-turkish from HuggingFace Parquet shards."""
    import io
    import pyarrow.parquet as pq  # type: ignore
    import soundfile as sf  # type: ignore

    khan_dir = out_dir / "khanacademy"
    done_flag = khan_dir / ".done"
    if not done_flag.exists():
        khan_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "test"):
            (khan_dir / split).mkdir(parents=True, exist_ok=True)

        counts = {"train": 0, "test": 0}
        for split, fname in KHAN_FILES:
            pq_path = khan_dir / fname
            if not pq_path.exists():
                url = f"{KHAN_BASE_URL}/{fname}"
                print(f"Downloading {url} ...")
                subprocess.run(["curl", "-L", "--fail", "-o", str(pq_path), url], check=True)

            pf = pq.ParquetFile(pq_path)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["transcription", "audio"])
                texts = tbl["transcription"].to_pylist()
                audios = tbl["audio"].to_pylist()
                for text, aud in zip(texts, audios):
                    if not text or not isinstance(aud, dict) or not aud.get("bytes"):
                        continue
                    norm = normalize_turkish_utf8(str(text).strip())
                    if len(encode_text(norm)) < 2:
                        continue
                    try:
                        data, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32", always_2d=True)
                    except Exception:
                        continue
                    mono = data[:, 0]
                    if sr != SAMPLE_RATE and sr > 0:
                        n_out = max(1, int(round(len(mono) * SAMPLE_RATE / float(sr))))
                        mono = np.interp(
                            np.linspace(0.0, len(mono) - 1, n_out),
                            np.arange(len(mono)),
                            mono,
                        ).astype(np.float32)
                    dur = len(mono) / float(SAMPLE_RATE)
                    if dur < 0.4 or dur > max_dur:
                        continue
                    idx = counts[split]
                    wav_path = khan_dir / split / f"ka_{split}_{idx:06d}.wav"
                    txt_path = wav_path.with_suffix(".txt")
                    pcm16 = np.clip(np.round(mono * 32768.0), -32768.0, 32767.0).astype(np.int16)
                    sf.write(str(wav_path), pcm16, SAMPLE_RATE, subtype="PCM_16")
                    txt_path.write_text(norm, encoding="utf-8")
                    counts[split] += 1
                    if counts[split] % 2000 == 0:
                        print(f"  [KhanAcademy {split}] extracted {counts[split]}", flush=True)
        done_flag.write_text(json.dumps(counts) + "\n", encoding="utf-8")
        print(f"[KhanAcademy] Extracted {counts}")

    train_entries: list[dict] = []
    eval_entries: list[dict] = []
    for split, dst in (("train", train_entries), ("test", eval_entries)):
        sp_dir = khan_dir / split
        if not sp_dir.exists():
            continue
        wavs = sorted(sp_dir.glob("*.wav"))
        for idx, wav in enumerate(wavs):
            txt_path = wav.with_suffix(".txt")
            if not txt_path.exists():
                continue
            raw_text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
            row = _filter_pair(
                wav, raw_text, max_dur, speaker=f"khan:{split}:{idx // 25}", source="khanacademy"
            )
            if row is not None:
                dst.append(row)
        print(f"[KhanAcademy {split}] Kept {len(dst)}/{len(wavs)} utterances")

    if max_train > 0 and len(train_entries) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_entries), size=max_train, replace=False)
        train_entries = [train_entries[int(i)] for i in sorted(idx)]

    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(eval_entries))
    mid = len(eval_entries) // 2
    val_entries = [eval_entries[int(i)] for i in perm[:mid]]
    test_entries = [eval_entries[int(i)] for i in perm[mid:]]
    return train_entries, val_entries, test_entries


def collect_commonvoice_tr(
    cv_path: Path,
    out_dir: Path,
    max_dur: float = 16.0,
    max_train: int = 0,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Ingest a locally downloaded Mozilla Data Collective / Common Voice Turkish directory or .tar.gz."""
    import csv

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise SystemExit("ffmpeg is required to convert Common Voice audio clips to 16 kHz WAV")

    cv_out = out_dir / "commonvoice"
    raw_dir = cv_out / "raw"
    wav_dir = cv_out / "wavs"
    done_flag = cv_out / ".done"

    if cv_path.is_file() and (cv_path.name.endswith(".tar.gz") or cv_path.name.endswith(".tgz")):
        extract_flag = raw_dir / ".extracted"
        if not extract_flag.exists():
            raw_dir.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {cv_path} -> {raw_dir} ...")
            subprocess.run(["tar", "-xzf", str(cv_path), "-C", str(raw_dir)], check=True)
            extract_flag.write_text("ok\n", encoding="utf-8")
        src_root = raw_dir
    else:
        src_root = cv_path

    tsv_candidates = {p.name: p for p in src_root.rglob("*.tsv")}
    clips_dirs = [p for p in src_root.rglob("clips") if p.is_dir()]
    clips_dir = clips_dirs[0] if clips_dirs else src_root

    split_files: dict[str, Path] = {}
    for sp in ("train.tsv", "dev.tsv", "test.tsv"):
        if sp in tsv_candidates:
            split_files[sp.replace(".tsv", "")] = tsv_candidates[sp]
    if not split_files and "validated.tsv" in tsv_candidates:
        split_files["validated"] = tsv_candidates["validated.tsv"]
    if not split_files:
        raise SystemExit(f"No train/dev/test/validated .tsv found under {src_root}")

    wav_dir.mkdir(parents=True, exist_ok=True)
    split_entries: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    validated_entries: list[dict] = []

    for sp_name, tsv_path in split_files.items():
        with tsv_path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for idx, rec in enumerate(reader):
                rel = (rec.get("path") or "").strip()
                sentence = (rec.get("sentence") or "").strip()
                if not rel or not sentence:
                    continue
                norm = normalize_turkish_utf8(sentence)
                if len(encode_text(norm)) < 2:
                    continue
                src_audio = clips_dir / rel
                if not src_audio.exists():
                    src_audio = tsv_path.parent / rel
                if not src_audio.exists():
                    continue
                dst_wav = wav_dir / f"{Path(rel).stem}.wav"
                if not dst_wav.exists():
                    subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-loglevel", "error",
                            "-i", str(src_audio), "-ac", "1", "-ar", str(SAMPLE_RATE),
                            "-sample_fmt", "s16", str(dst_wav),
                        ],
                        check=False,
                    )
                if not dst_wav.exists():
                    continue
                spk = (rec.get("client_id") or f"cv:{sp_name}:{idx}").strip()[:16]
                row = _filter_pair(dst_wav, norm, max_dur, speaker=f"cv:{spk}", source="commonvoice")
                if row is not None:
                    if sp_name == "validated":
                        validated_entries.append(row)
                    else:
                        split_entries[sp_name].append(row)

    if validated_entries:
        tr, va, te = split_entries_by_speaker(validated_entries, 0.05, 0.05, seed)
        split_entries["train"].extend(tr)
        split_entries["dev"].extend(va)
        split_entries["test"].extend(te)

    if max_train > 0 and len(split_entries["train"]) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(split_entries["train"]), size=max_train, replace=False)
        split_entries["train"] = [split_entries["train"][int(i)] for i in sorted(idx)]

    done_flag.write_text("ok\n", encoding="utf-8")
    print(
        f"[CommonVoice] train={len(split_entries['train'])}, "
        f"val={len(split_entries['dev'])}, test={len(split_entries['test'])}"
    )
    return split_entries["train"], split_entries["dev"], split_entries["test"]


async def synthesize_bootstrap_phrases(out_dir: Path, max_phrases: int) -> list[dict]:
    try:
        import edge_tts  # type: ignore
    except ImportError as exc:
        raise SystemExit("edge-tts is required: pip install edge-tts") from exc

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise SystemExit("ffmpeg is required (macOS: brew install ffmpeg)")

    phrases = BOOTSTRAP_PHRASES[:max_phrases]
    voices = ["tr-TR-AhmetNeural", "tr-TR-EmelNeural"]
    rates = ["-10%", "+0%", "+10%"]
    sem = asyncio.Semaphore(8)
    entries: list[dict] = []

    async def synth(
        filename: str, phrase: str, voice: str, rate: str, pitch: str, speaker_tag: str
    ) -> dict | None:
        wav_path = out_dir / "tts_phrases" / filename
        if not wav_path.exists():
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            async with sem:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    tmp_mp3 = Path(tmp.name)
                try:
                    comm = edge_tts.Communicate(
                        text=phrase, voice=voice, rate=rate, pitch=pitch
                    )
                    await comm.save(str(tmp_mp3))
                    subprocess.run(
                        [
                            ffmpeg_bin, "-y", "-loglevel", "error",
                            "-i", str(tmp_mp3), "-ac", "1", "-ar", str(SAMPLE_RATE),
                            "-sample_fmt", "s16", str(wav_path),
                        ],
                        check=True,
                    )
                except Exception as exc:
                    print(f"[warn] TTS failed for {filename} ({phrase}): {exc}")
                    return None
                finally:
                    tmp_mp3.unlink(missing_ok=True)

        pcm = read_wav_int16(wav_path)
        dur = len(pcm) / float(SAMPLE_RATE)
        norm = normalize_turkish_utf8(phrase)
        if dur < 0.35 or dur > 2.35 or len(encode_text(norm)) < 2:
            return None
        return {
            "wav_path": str(wav_path.resolve()),
            "text": norm,
            "speaker": speaker_tag,
            "duration_s": round(dur, 3),
            "source": "tts_phrase",
        }

    tasks = []
    idx = 0
    for phrase_idx, phrase in enumerate(phrases):
        for voice in voices:
            vtag = "ahmet" if "Ahmet" in voice else "emel"
            for rate in rates:
                rtag = rate.replace("%", "").replace("+", "p").replace("-", "m")
                tasks.append(
                    synth(
                        f"{vtag}_{rtag}_{idx:04d}.wav",
                        phrase,
                        voice,
                        rate,
                        "+0Hz",
                        f"tts_phrase:{vtag}_{rtag}_p0hz",
                    )
                )
                idx += 1
            for pitch, ptag in (("-12Hz", "m12hz"), ("+12Hz", "p12hz")):
                tasks.append(
                    synth(
                        f"{vtag}_p0_{ptag}_{phrase_idx:04d}.wav",
                        phrase,
                        voice,
                        "+0%",
                        pitch,
                        f"tts_phrase:{vtag}_p0_{ptag}",
                    )
                )

    print(f"Synthesizing up to {len(tasks)} Turkish CTC phrase samples...")
    results = await asyncio.gather(*tasks)
    for r in results:
        if r is not None:
            entries.append(r)
    return entries


def split_entries_by_speaker(entries: list[dict], val_frac: float, test_frac: float, seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    if not entries:
        return [], [], []
    rng = np.random.default_rng(seed)
    by_spk: dict[str, list[dict]] = {}
    for e in entries:
        by_spk.setdefault(e["speaker"], []).append(e)
    speakers = sorted(by_spk.keys())
    if len(speakers) >= 5:
        perm_spk = [speakers[int(i)] for i in rng.permutation(len(speakers))]
        n_test = max(1, round(test_frac * len(perm_spk)))
        n_val = max(1, round(val_frac * len(perm_spk)))
        test, val, train = [], [], []
        for s in perm_spk[:n_test]:
            test.extend(by_spk[s])
        for s in perm_spk[n_test : n_test + n_val]:
            val.extend(by_spk[s])
        for s in perm_spk[n_test + n_val :]:
            train.extend(by_spk[s])
        return train, val, test

    perm = rng.permutation(len(entries))
    n_test = max(1, int(test_frac * len(entries)))
    n_val = max(1, int(val_frac * len(entries)))
    test = [entries[int(i)] for i in perm[:n_test]]
    val = [entries[int(i)] for i in perm[n_test : n_test + n_val]]
    train = [entries[int(i)] for i in perm[n_test + n_val :]]
    return train, val, test


def write_manifests(train: list[dict], val: list[dict], test: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        p = out_dir / f"manifest_{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(rows):5d} entries -> {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Turkish CTC dataset manifests.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CTC_DIR)
    parser.add_argument("--fleurs", action="store_true", help="Download and include google/fleurs tr_tr")
    parser.add_argument("--openslr108", action="store_true", help="Download and include OpenSLR 108 (MediaSpeech TR)")
    parser.add_argument("--issai", action="store_true", help="Stream-extract and include issai/Turkish_Speech_Corpus")
    parser.add_argument("--max-issai-train", type=int, default=15000, help="Cap ISSAI train pairs (0=all)")
    parser.add_argument("--khanacademy", action="store_true", help="Include ysdede/khanacademy-turkish")
    parser.add_argument("--max-khanacademy-train", type=int, default=0, help="Cap KhanAcademy train pairs (0=all)")
    parser.add_argument("--commonvoice-dir", type=Path, default=None, help="Path to local Mozilla Data Collective / Common Voice TR dir or .tar.gz")
    parser.add_argument("--max-commonvoice-train", type=int, default=0, help="Cap Common Voice train pairs (0=all)")
    parser.add_argument("--max-dur", type=float, default=16.0, help="Max utterance duration in seconds")
    parser.add_argument("--max-fleurs-train", type=int, default=0, help="Cap FLEURS train samples (0=all)")
    parser.add_argument("--generate-tts-phrases", action="store_true", help="Synthesize bootstrap Turkish phrases via Edge-TTS")
    parser.add_argument("--max-phrases", type=int, default=200)
    parser.add_argument("--skip-device", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_all: list[dict] = []
    val_all: list[dict] = []
    test_all: list[dict] = []

    if args.fleurs:
        f_train, f_dev = collect_fleurs_tr(args.out_dir, max_dur=args.max_dur, max_train=args.max_fleurs_train)
        train_all.extend(f_train)
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(f_dev))
        mid = len(f_dev) // 2
        val_all.extend([f_dev[int(i)] for i in perm[:mid]])
        test_all.extend([f_dev[int(i)] for i in perm[mid:]])

    if args.openslr108:
        s_tr, s_va, s_te = collect_openslr108_tr(args.out_dir, max_dur=args.max_dur, seed=args.seed + 10)
        train_all.extend(s_tr)
        val_all.extend(s_va)
        test_all.extend(s_te)

    if args.issai:
        i_tr, i_va, i_te = collect_issai_tr(
            args.out_dir,
            max_dur=args.max_dur,
            max_train=args.max_issai_train,
        )
        train_all.extend(i_tr)
        val_all.extend(i_va)
        test_all.extend(i_te)

    if args.khanacademy:
        k_tr, k_va, k_te = collect_khanacademy_tr(
            args.out_dir,
            max_dur=args.max_dur,
            max_train=args.max_khanacademy_train,
            seed=args.seed + 20,
        )
        train_all.extend(k_tr)
        val_all.extend(k_va)
        test_all.extend(k_te)

    if args.commonvoice_dir is not None:
        c_tr, c_va, c_te = collect_commonvoice_tr(
            args.commonvoice_dir,
            args.out_dir,
            max_dur=args.max_dur,
            max_train=args.max_commonvoice_train,
            seed=args.seed + 30,
        )
        train_all.extend(c_tr)
        val_all.extend(c_va)
        test_all.extend(c_te)

    if not args.skip_device:
        dev_manifest = ROOT_DIR / "dataset" / "device" / "manifest.jsonl"
        if dev_manifest.exists():
            dev_rows = [
                json.loads(line)
                for line in dev_manifest.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            dev_rows = [r for r in dev_rows if Path(r["wav_path"]).exists()]
            dev_te = [r for r in dev_rows if int(r.get("rep", 0)) % 5 == 4]
            dev_tr = [r for r in dev_rows if int(r.get("rep", 0)) % 5 != 4]
            if dev_tr:
                train_all.extend(dev_tr * 20)
            if dev_te:
                test_all.extend(dev_te)
            print(f"Collected device INMP441 entries: {len(dev_tr)} train (x20), {len(dev_te)} held-out test")

    if args.generate_tts_phrases:
        tts_phrases = asyncio.run(synthesize_bootstrap_phrases(args.out_dir, args.max_phrases))
        print(f"Collected {len(tts_phrases)} synthetic CTC phrase entries")
        p_tr, p_va, p_te = split_entries_by_speaker(tts_phrases, 0.10, 0.10, args.seed + 2)
        train_all.extend(p_tr)
        val_all.extend(p_va)
        test_all.extend(p_te)

    if not train_all:
        raise SystemExit("No training entries collected. Pass --fleurs and/or --generate-tts-phrases.")

    write_manifests(train_all, val_all, test_all, args.out_dir)


if __name__ == "__main__":
    main()
