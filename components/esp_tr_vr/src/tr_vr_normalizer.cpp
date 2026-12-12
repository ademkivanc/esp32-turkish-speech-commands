#include "tr_vr_normalizer.hpp"

#include <cstdint>
#include <vector>

namespace tr_vr {

namespace {

inline bool is_ascii_punct_or_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' ||
           c == '.' || c == ',' || c == '!' || c == '?' ||
           c == ';' || c == ':' || c == '\'' || c == '"' ||
           c == '-' || c == '(' || c == ')' || c == '[' ||
           c == ']' || c == '/' || c == '\\';
}

inline void append_space_if_needed(std::string &out) {
    if (!out.empty() && out.back() != ' ') {
        out.push_back(' ');
    }
}

void append_word(std::string &out, const char *word) {
    if (!word || word[0] == '\0') {
        return;
    }
    if (!out.empty() && out.back() != ' ') {
        out.push_back(' ');
    }
    out.append(word);
}

} /* namespace */

std::string turkish_int_to_words(int value) {
    static const char *const kOnes[] = {
        "sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"};
    static const char *const kTens[] = {
        "", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"};

    if (value < 0) {
        return "";
    }
    if (value == 0) {
        return kOnes[0];
    }

    std::string res;
    if (value >= 1000) {
        const int thousands = value / 1000;
        if (thousands > 1 && thousands < 10) {
            append_word(res, kOnes[thousands]);
        }
        append_word(res, "bin");
        value %= 1000;
    }
    if (value >= 100) {
        const int hundreds = value / 100;
        if (hundreds > 1) {
            append_word(res, kOnes[hundreds]);
        }
        append_word(res, "yüz");
        value %= 100;
    }
    if (value >= 10) {
        append_word(res, kTens[value / 10]);
        value %= 10;
    }
    if (value > 0) {
        append_word(res, kOnes[value]);
    }
    return res;
}

std::string normalize_turkish_utf8(const std::string &input) {
    std::string lowered;
    lowered.reserve(input.size());

    const size_t n = input.size();
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b0 = static_cast<uint8_t>(input[i]);

        /* 1-byte ASCII */
        if (b0 < 0x80) {
            if (b0 == 'I') {
                /* Turkish uppercase I -> dotless lowercase ı (U+0131: C4 B1) */
                lowered.push_back(static_cast<char>(0xC4));
                lowered.push_back(static_cast<char>(0xB1));
            } else if (b0 >= 'A' && b0 <= 'Z') {
                lowered.push_back(static_cast<char>(b0 - 'A' + 'a'));
            } else if (is_ascii_punct_or_space(b0)) {
                if (b0 == ' ' || b0 == '\t' || b0 == '\n' || b0 == '\r' || b0 == '-') {
                    append_space_if_needed(lowered);
                }
            } else {
                lowered.push_back(static_cast<char>(b0));
            }
            continue;
        }

        /* 2-byte UTF-8 Turkish uppercase letters */
        if (i + 1 < n && (b0 & 0xE0) == 0xC0) {
            const uint8_t b1 = static_cast<uint8_t>(input[i + 1]);
            if (b0 == 0xC3) {
                if (b1 == 0x87) { /* Ç -> ç */
                    lowered.push_back(static_cast<char>(0xC3));
                    lowered.push_back(static_cast<char>(0xA7));
                    ++i;
                    continue;
                }
                if (b1 == 0x96) { /* Ö -> ö */
                    lowered.push_back(static_cast<char>(0xC3));
                    lowered.push_back(static_cast<char>(0xB6));
                    ++i;
                    continue;
                }
                if (b1 == 0x9C) { /* Ü -> ü */
                    lowered.push_back(static_cast<char>(0xC3));
                    lowered.push_back(static_cast<char>(0xBC));
                    ++i;
                    continue;
                }
            } else if (b0 == 0xC4) {
                if (b1 == 0x9E) { /* Ğ -> ğ */
                    lowered.push_back(static_cast<char>(0xC4));
                    lowered.push_back(static_cast<char>(0x9F));
                    ++i;
                    continue;
                }
                if (b1 == 0xB0) { /* İ -> i (ASCII) */
                    lowered.push_back('i');
                    ++i;
                    continue;
                }
            } else if (b0 == 0xC5) {
                if (b1 == 0x9E) { /* Ş -> ş */
                    lowered.push_back(static_cast<char>(0xC5));
                    lowered.push_back(static_cast<char>(0x9F));
                    ++i;
                    continue;
                }
            }
            lowered.push_back(static_cast<char>(b0));
            lowered.push_back(static_cast<char>(b1));
            ++i;
            continue;
        }

        lowered.push_back(static_cast<char>(b0));
    }

    /* Expand ASCII digit runs (e.g., "24" -> "yirmi dört") */
    std::string out;
    out.reserve(lowered.size() + 16);
    for (size_t i = 0; i < lowered.size();) {
        const char ch = lowered[i];
        if (ch >= '0' && ch <= '9') {
            size_t j = i;
            while (j < lowered.size() && lowered[j] >= '0' && lowered[j] <= '9') {
                ++j;
            }
            const size_t len = j - i;
            if (len <= 4) {
                int val = 0;
                for (size_t k = i; k < j; ++k) {
                    val = val * 10 + (lowered[k] - '0');
                }
                append_word(out, turkish_int_to_words(val).c_str());
            } else {
                for (size_t k = i; k < j; ++k) {
                    append_word(out, turkish_int_to_words(lowered[k] - '0').c_str());
                }
            }
            if (j < lowered.size() && lowered[j] != ' ') {
                out.push_back(' ');
            }
            i = j;
        } else if (ch == ' ') {
            append_space_if_needed(out);
            ++i;
        } else {
            out.push_back(ch);
            ++i;
        }
    }

    while (!out.empty() && out.back() == ' ') {
        out.pop_back();
    }

    return out;
}

} /* namespace tr_vr */
