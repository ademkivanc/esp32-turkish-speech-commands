#ifndef TR_VR_VOCAB_HPP
#define TR_VR_VOCAB_HPP

#include <string>
#include <vector>

namespace tr_vr {

/* Canonical 31-token Turkish CTC vocabulary:
 *  0: <blank>
 *  1: ' ' (space)
 *  2..30: a, b, c, ç, d, e, f, g, ğ, h, ı, i, j, k, l, m, n, o, ö, p, r, s, ş, t, u, ü, v, y, z
 */
constexpr int kVocabSize = 31;
constexpr int kCtcBlankId = 0;
constexpr int kCtcSpaceId = 1;

/**
 * Normalize UTF-8 text and encode to token IDs in [1..30].
 * Collapses consecutive spaces and trims leading/trailing spaces.
 */
std::vector<int> encode_turkish_text(const std::string &utf8_text);

/**
 * Decode token IDs in [1..30] back to UTF-8 string (ignores blanks).
 */
std::string decode_tokens(const std::vector<int> &tokens);

/**
 * Greedy CTC decode over [num_frames x vocab_size] log_probs or logits.
 */
std::string greedy_ctc_decode(const float *scores, int num_frames, int vocab_size);

} /* namespace tr_vr */

#endif /* TR_VR_VOCAB_HPP */
