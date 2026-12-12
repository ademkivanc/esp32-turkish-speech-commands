#include "tr_vr_vocab.hpp"

#include <cstdint>

#include "tr_vr_normalizer.hpp"

namespace tr_vr {

namespace {

const char *const kTokenStrings[kVocabSize] = {
    "",  /* 0: <blank> */
    " ", /* 1: <space> */
    "a", "b", "c", "\xC3\xA7", "d", "e", "f", "g",
    "\xC4\x9F", "h", "\xC4\xB1", "i", "j", "k", "l", "m",
    "n", "o", "\xC3\xB6", "p", "r", "s", "\xC5\x9F", "t",
    "u", "\xC3\xBC", "v", "y", "z",
};

int utf8_char_to_token(const std::string &s, size_t &idx) {
    const uint8_t b0 = static_cast<uint8_t>(s[idx]);
    if (b0 < 0x80) {
        ++idx;
        if (b0 == ' ') {
            return kCtcSpaceId;
        }
        switch (b0) {
        case 'a': return 2;
        case 'b': return 3;
        case 'c': return 4;
        case 'd': return 6;
        case 'e': return 7;
        case 'f': return 8;
        case 'g': return 9;
        case 'h': return 11;
        case 'i': return 13;
        case 'j': return 14;
        case 'k': return 15;
        case 'l': return 16;
        case 'm': return 17;
        case 'n': return 18;
        case 'o': return 19;
        case 'p': return 21;
        case 'r': return 22;
        case 's': return 23;
        case 't': return 25;
        case 'u': return 26;
        case 'v': return 28;
        case 'y': return 29;
        case 'z': return 30;
        /* Foreign letters occasionally appearing in loanwords */
        case 'q': return 15; /* k */
        case 'w': return 28; /* v */
        case 'x': return 15; /* k */
        default: return -1;
        }
    }

    if ((b0 & 0xE0) == 0xC0 && idx + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[idx + 1]);
        idx += 2;
        if (b0 == 0xC3) {
            if (b1 == 0xA7) return 5;  /* ç */
            if (b1 == 0xB6) return 20; /* ö */
            if (b1 == 0xBC) return 27; /* ü */
            if (b1 == 0xA2) return 2;  /* â -> a */
            if (b1 == 0xAE) return 13; /* î -> i */
            if (b1 == 0xBB) return 26; /* û -> u */
        } else if (b0 == 0xC4) {
            if (b1 == 0x9F) return 10; /* ğ */
            if (b1 == 0xB1) return 12; /* ı */
        } else if (b0 == 0xC5) {
            if (b1 == 0x9F) return 24; /* ş */
        }
        return -1;
    }

    /* Skip unsupported 3/4-byte UTF-8 sequence */
    ++idx;
    while (idx < s.size() && (static_cast<uint8_t>(s[idx]) & 0xC0) == 0x80) {
        ++idx;
    }
    return -1;
}

} /* namespace */

std::vector<int> encode_turkish_text(const std::string &utf8_text) {
    const std::string norm = normalize_turkish_utf8(utf8_text);
    std::vector<int> tokens;
    tokens.reserve(norm.size());

    size_t i = 0;
    while (i < norm.size()) {
        const int tok = utf8_char_to_token(norm, i);
        if (tok < 0) {
            continue;
        }
        if (tok == kCtcSpaceId && (tokens.empty() || tokens.back() == kCtcSpaceId)) {
            continue;
        }
        tokens.push_back(tok);
    }

    while (!tokens.empty() && tokens.back() == kCtcSpaceId) {
        tokens.pop_back();
    }
    return tokens;
}

std::string decode_tokens(const std::vector<int> &tokens) {
    std::string out;
    out.reserve(tokens.size() * 2);
    for (int tok : tokens) {
        if (tok > kCtcBlankId && tok < kVocabSize) {
            out.append(kTokenStrings[tok]);
        }
    }
    return out;
}

std::string greedy_ctc_decode(const float *scores, int num_frames, int vocab_size) {
    if (!scores || num_frames <= 0 || vocab_size <= 0) {
        return "";
    }

    std::vector<int> collapsed;
    collapsed.reserve(static_cast<size_t>(num_frames));

    int prev = -1;
    for (int t = 0; t < num_frames; ++t) {
        const float *row = scores + t * vocab_size;
        int best_c = 0;
        float best_val = row[0];
        for (int c = 1; c < vocab_size; ++c) {
            if (row[c] > best_val) {
                best_val = row[c];
                best_c = c;
            }
        }
        if (best_c != kCtcBlankId && best_c != prev) {
            if (!(best_c == kCtcSpaceId && (collapsed.empty() || collapsed.back() == kCtcSpaceId))) {
                collapsed.push_back(best_c);
            }
        }
        prev = best_c;
    }

    while (!collapsed.empty() && collapsed.back() == kCtcSpaceId) {
        collapsed.pop_back();
    }
    return decode_tokens(collapsed);
}

} /* namespace tr_vr */
