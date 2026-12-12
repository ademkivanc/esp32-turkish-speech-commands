"""Canonical 31-token Turkish CTC vocabulary, normalizer, and Viterbi scorer."""

from __future__ import annotations

import math
import re
import unicodedata
import numpy as np

CTC_BLANK_ID = 0
CTC_SPACE_ID = 1
VOCAB = (
    "<blank>",
    " ",
    "a", "b", "c", "ç", "d", "e", "f", "g",
    "ğ", "h", "ı", "i", "j", "k", "l", "m",
    "n", "o", "ö", "p", "r", "s", "ş", "t",
    "u", "ü", "v", "y", "z",
)
VOCAB_SIZE = len(VOCAB)  # 31
CHAR_TO_ID = {ch: idx for idx, ch in enumerate(VOCAB) if idx >= 1}
_LOAN_MAP = {"q": "k", "w": "v", "x": "k", "â": "a", "î": "i", "û": "u"}

_ONES = ("sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz")
_TENS = ("", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan")
_PUNCT_RE = re.compile(r"[.,!?;:'\"()\[\]/\\]+")
_WS_RE = re.compile(r"\s+")
_DIGIT_RUN_RE = re.compile(r"\d+")


def turkish_int_to_words(value: int) -> str:
    if value < 0:
        return ""
    if value == 0:
        return _ONES[0]
    parts: list[str] = []
    if value >= 1000:
        thousands = value // 1000
        if 1 < thousands < 10:
            parts.append(_ONES[thousands])
        parts.append("bin")
        value %= 1000
    if value >= 100:
        hundreds = value // 100
        if hundreds > 1:
            parts.append(_ONES[hundreds])
        parts.append("yüz")
        value %= 100
    if value >= 10:
        parts.append(_TENS[value // 10])
        value %= 10
    if value > 0:
        parts.append(_ONES[value])
    return " ".join(parts)


def turkish_lower(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return (
        text.replace("İ", "i")
        .replace("I", "ı")
        .replace("Ç", "ç")
        .replace("Ğ", "ğ")
        .replace("Ö", "ö")
        .replace("Ş", "ş")
        .replace("Ü", "ü")
        .lower()
    )


def normalize_turkish_utf8(text: str) -> str:
    s = turkish_lower(text).replace("-", " ")
    s = _PUNCT_RE.sub("", s)

    def _replace_digits(match: re.Match[str]) -> str:
        raw = match.group(0)
        if len(raw) <= 4:
            return f" {turkish_int_to_words(int(raw))} "
        return " " + " ".join(turkish_int_to_words(int(d)) for d in raw) + " "

    s = _DIGIT_RUN_RE.sub(_replace_digits, s)
    return _WS_RE.sub(" ", s).strip()


def encode_text(text: str) -> list[int]:
    norm = normalize_turkish_utf8(text)
    tokens: list[int] = []
    for ch in norm:
        mapped = _LOAN_MAP.get(ch, ch)
        tid = CHAR_TO_ID.get(mapped)
        if tid is None:
            continue
        if tid == CTC_SPACE_ID and (not tokens or tokens[-1] == CTC_SPACE_ID):
            continue
        tokens.append(tid)
    while tokens and tokens[-1] == CTC_SPACE_ID:
        tokens.pop()
    return tokens


def decode_tokens(tokens: list[int]) -> str:
    return "".join(VOCAB[t] for t in tokens if 0 < t < VOCAB_SIZE)


def greedy_ctc_decode(log_probs_or_logits: np.ndarray) -> str:
    arr = np.asarray(log_probs_or_logits, dtype=np.float32)
    best = np.argmax(arr, axis=-1)
    out: list[int] = []
    prev = -1
    for idx in best.tolist():
        if idx != CTC_BLANK_ID and idx != prev:
            if not (idx == CTC_SPACE_ID and (not out or out[-1] == CTC_SPACE_ID)):
                out.append(idx)
        prev = idx
    while out and out[-1] == CTC_SPACE_ID:
        out.pop()
    return decode_tokens(out)


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    shifted = logits - m
    log_z = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True) + 1e-12)
    return (shifted - log_z).astype(np.float32)


def ctc_viterbi_score(log_probs: np.ndarray, tokens: list[int], start_t: int, end_t: int) -> float:
    t_len = end_t - start_t + 1
    l_len = len(tokens)
    if l_len == 0 or t_len < l_len:
        return -1e30
    num_states = 2 * l_len + 1
    neg_inf = -1e30
    prev = np.full(num_states, neg_inf, dtype=np.float32)
    prev[0] = log_probs[start_t, CTC_BLANK_ID]
    prev[1] = log_probs[start_t, tokens[0]]

    for t in range(start_t + 1, end_t + 1):
        row = log_probs[t]
        curr = np.full(num_states, neg_inf, dtype=np.float32)
        for s in range(num_states):
            tok = CTC_BLANK_ID if (s % 2 == 0) else tokens[s // 2]
            best = prev[s]
            if s >= 1 and prev[s - 1] > best:
                best = prev[s - 1]
            if s >= 2 and (s % 2 == 1) and tokens[s // 2] != tokens[s // 2 - 1]:
                if prev[s - 2] > best:
                    best = prev[s - 2]
            if best > neg_inf * 0.5:
                curr[s] = best + row[tok]
        prev = curr
    return float(max(prev[-1], prev[-2]))


def _token_levenshtein(a: list[int], b: list[int]) -> int:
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


def score_commands_llr(
    logits: np.ndarray,
    commands: dict[int, list[str]],
    confidence_threshold: float = 0.55,
    llr_margin: float = 0.12,
) -> tuple[bool, int, str, float, float]:
    log_probs = _log_softmax(np.asarray(logits, dtype=np.float32))
    hyp_tokens = encode_text(greedy_ctc_decode(log_probs))
    if len(hyp_tokens) < 2:
        return False, -1, "", 0.0, -100.0
    blank_thresh = math.log(0.92)
    active = np.where(log_probs[:, CTC_BLANK_ID] <= blank_thresh)[0]
    if len(active) < 3:
        return False, -1, "", 0.0, -100.0
    start_t = max(0, int(active[0]) - 1)
    end_t = min(len(log_probs) - 1, int(active[-1]) + 1)
    norm_frames = float(max(4, len(active)))

    free_score = float(np.sum(np.max(log_probs[start_t : end_t + 1], axis=1)))

    best_per_id: dict[int, tuple[float, float, float, str]] = {}
    for cmd_id, phrases in commands.items():
        for phrase in phrases:
            toks = encode_text(phrase)
            if not toks:
                continue
            sc = ctc_viterbi_score(log_probs, toks, start_t, end_t)
            if sc <= -1e29:
                continue
            llr = (sc - free_score) / norm_frames
            max_len = max(1, len(hyp_tokens), len(toks))
            cer = float(_token_levenshtein(hyp_tokens, toks)) / float(max_len)
            adj_llr = llr - 0.35 * max(0.0, cer - 0.50)
            if cmd_id not in best_per_id or adj_llr > best_per_id[cmd_id][0]:
                best_per_id[cmd_id] = (adj_llr, llr, cer, phrase)

    if not best_per_id:
        return False, -1, "", 0.0, -100.0

    sorted_ids = sorted(best_per_id.items(), key=lambda kv: kv[1][0], reverse=True)
    best_id, (best_adj, best_llr, best_cer, best_phrase) = sorted_ids[0]
    second_adj = sorted_ids[1][1][0] if len(sorted_ids) >= 2 else -1e9
    conf = math.exp(min(0.0, best_llr))
    margin_ok = len(sorted_ids) < 2 or (best_adj - second_adj) >= llr_margin
    matched = (conf >= confidence_threshold) and margin_ok and (best_cer <= 0.68)
    return matched, best_id, best_phrase, conf, best_adj
