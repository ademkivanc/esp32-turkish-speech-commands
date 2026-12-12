#include "tr_vr_ctc_decoder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include "tr_vr_normalizer.hpp"
#include "tr_vr_vocab.hpp"

namespace tr_vr {

namespace {

constexpr float kNegInf = -1e30f;

float ctc_viterbi_forced_align(const float *log_probs,
                               int start_t,
                               int end_t,
                               int vocab_size,
                               const std::vector<int> &tokens) {
    const int t_len = end_t - start_t + 1;
    const int l_len = static_cast<int>(tokens.size());
    if (l_len == 0 || t_len < l_len) {
        return kNegInf;
    }

    const int num_states = 2 * l_len + 1;
    std::vector<float> prev(static_cast<size_t>(num_states), kNegInf);
    std::vector<float> curr(static_cast<size_t>(num_states), kNegInf);

    const float *row0 = log_probs + start_t * vocab_size;
    prev[0] = row0[kCtcBlankId];
    prev[1] = row0[tokens[0]];

    for (int t = start_t + 1; t <= end_t; ++t) {
        const float *row = log_probs + t * vocab_size;
        std::fill(curr.begin(), curr.end(), kNegInf);

        for (int s = 0; s < num_states; ++s) {
            const int tok = (s % 2 == 0) ? kCtcBlankId : tokens[static_cast<size_t>(s / 2)];
            float best = prev[static_cast<size_t>(s)];
            if (s >= 1) {
                best = std::max(best, prev[static_cast<size_t>(s - 1)]);
            }
            if (s >= 2 && (s % 2 == 1) &&
                tokens[static_cast<size_t>(s / 2)] != tokens[static_cast<size_t>(s / 2 - 1)]) {
                best = std::max(best, prev[static_cast<size_t>(s - 2)]);
            }
            if (best > kNegInf * 0.5f) {
                curr[static_cast<size_t>(s)] = best + row[tok];
            }
        }
        prev.swap(curr);
    }

    return std::max(prev[static_cast<size_t>(num_states - 1)],
                    prev[static_cast<size_t>(num_states - 2)]);
}

int token_levenshtein(const std::vector<int> &a, const std::vector<int> &b) {
    if (a == b) {
        return 0;
    }
    if (a.empty()) {
        return static_cast<int>(b.size());
    }
    if (b.empty()) {
        return static_cast<int>(a.size());
    }
    std::vector<int> prev(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) {
        prev[j] = static_cast<int>(j);
    }
    std::vector<int> curr(b.size() + 1);
    for (size_t i = 0; i < a.size(); ++i) {
        curr[0] = static_cast<int>(i + 1);
        for (size_t j = 0; j < b.size(); ++j) {
            const int cost = (a[i] == b[j]) ? 0 : 1;
            curr[j + 1] = std::min({curr[j] + 1, prev[j + 1] + 1, prev[j] + cost});
        }
        prev.swap(curr);
    }
    return prev[b.size()];
}

} /* namespace */

bool CtcCommandDecoder::add_command(int command_id, const std::string &utf8_phrase) {
    std::vector<int> tokens = encode_turkish_text(utf8_phrase);
    if (tokens.empty()) {
        return false;
    }

    CtcCommandEntry entry;
    entry.command_id = command_id;
    entry.raw_phrase = utf8_phrase;
    entry.normalized_phrase = normalize_turkish_utf8(utf8_phrase);
    entry.tokens = std::move(tokens);
    entries_.push_back(std::move(entry));
    return true;
}

void CtcCommandDecoder::remove_command(int command_id) {
    entries_.erase(
        std::remove_if(entries_.begin(),
                       entries_.end(),
                       [command_id](const CtcCommandEntry &e) { return e.command_id == command_id; }),
        entries_.end());
}

void CtcCommandDecoder::clear_commands() {
    entries_.clear();
}

CtcDecodeResult CtcCommandDecoder::decode(const float *logits,
                                          int num_frames,
                                          int vocab_size,
                                          float confidence_threshold,
                                          float llr_margin) const {
    CtcDecodeResult result;
    if (!logits || num_frames <= 0 || vocab_size <= kCtcSpaceId) {
        return result;
    }

    /* Frame-wise log-softmax */
    std::vector<float> log_probs(static_cast<size_t>(num_frames * vocab_size), 0.0f);
    for (int t = 0; t < num_frames; ++t) {
        const float *in_row = logits + t * vocab_size;
        float *out_row = log_probs.data() + t * vocab_size;

        float max_val = in_row[0];
        for (int c = 1; c < vocab_size; ++c) {
            max_val = std::max(max_val, in_row[c]);
        }
        double sum_exp = 0.0;
        for (int c = 0; c < vocab_size; ++c) {
            sum_exp += std::exp(static_cast<double>(in_row[c] - max_val));
        }
        const float log_z = max_val + static_cast<float>(std::log(std::max(sum_exp, 1e-12)));
        for (int c = 0; c < vocab_size; ++c) {
            out_row[c] = in_row[c] - log_z;
        }
    }

    result.greedy_transcript = greedy_ctc_decode(log_probs.data(), num_frames, vocab_size);
    if (entries_.empty()) {
        return result;
    }

    const std::vector<int> hyp_tokens = encode_turkish_text(result.greedy_transcript);
    if (hyp_tokens.size() < 2) {
        return result;
    }

    /* Trim leading/trailing pure-blank frames (p(blank) > 0.92) keeping 1-frame padding */
    const float kBlankLogThresh = std::log(0.92f);
    int first_active = -1;
    int last_active = -1;
    int non_blank_frames = 0;
    for (int t = 0; t < num_frames; ++t) {
        if (log_probs[static_cast<size_t>(t * vocab_size + kCtcBlankId)] <= kBlankLogThresh) {
            if (first_active < 0) {
                first_active = t;
            }
            last_active = t;
            ++non_blank_frames;
        }
    }

    if (first_active < 0 || non_blank_frames < 3) {
        return result;
    }

    const int start_t = std::max(0, first_active - 1);
    const int end_t = std::min(num_frames - 1, last_active + 1);
    const float norm_frames = static_cast<float>(std::max(4, non_blank_frames));

    float free_score = 0.0f;
    for (int t = start_t; t <= end_t; ++t) {
        const float *row = log_probs.data() + t * vocab_size;
        float frame_best = row[0];
        for (int c = 1; c < vocab_size; ++c) {
            frame_best = std::max(frame_best, row[c]);
        }
        free_score += frame_best;
    }

    struct IdScore {
        float best_adj_llr = -1e9f;
        float best_llr = -1e9f;
        float best_cer = 1.0f;
        std::string phrase;
    };
    std::map<int, IdScore> best_per_id;

    for (const auto &entry : entries_) {
        const float cmd_score = ctc_viterbi_forced_align(
            log_probs.data(), start_t, end_t, vocab_size, entry.tokens);
        if (cmd_score <= kNegInf * 0.5f) {
            continue;
        }
        const float llr = (cmd_score - free_score) / norm_frames;
        const int max_len = std::max<int>(
            static_cast<int>(hyp_tokens.size()),
            static_cast<int>(entry.tokens.size()));
        const float cer = static_cast<float>(token_levenshtein(hyp_tokens, entry.tokens)) /
                          static_cast<float>(std::max(1, max_len));
        const float adj_llr = llr - 0.35f * std::max(0.0f, cer - 0.50f);
        auto it = best_per_id.find(entry.command_id);
        if (it == best_per_id.end() || adj_llr > it->second.best_adj_llr) {
            best_per_id[entry.command_id] = {adj_llr, llr, cer, entry.raw_phrase};
        }
    }

    if (best_per_id.empty()) {
        return result;
    }

    int best_id = -1;
    float best_adj = -1e9f;
    float second_adj = -1e9f;
    float best_llr = -1e9f;
    float best_cer = 1.0f;
    std::string best_phrase;

    for (const auto &kv : best_per_id) {
        if (kv.second.best_adj_llr > best_adj) {
            second_adj = best_adj;
            best_adj = kv.second.best_adj_llr;
            best_llr = kv.second.best_llr;
            best_cer = kv.second.best_cer;
            best_id = kv.first;
            best_phrase = kv.second.phrase;
        } else if (kv.second.best_adj_llr > second_adj) {
            second_adj = kv.second.best_adj_llr;
        }
    }

    const float confidence = std::exp(std::min(0.0f, best_llr));
    result.command_id = best_id;
    result.matched_phrase = best_phrase;
    result.confidence = confidence;
    result.best_llr = best_adj;
    result.second_llr = second_adj;

    const bool margin_ok = (best_per_id.size() < 2) || ((best_adj - second_adj) >= llr_margin);
    if (confidence >= confidence_threshold && margin_ok && best_cer <= 0.68f) {
        result.matched = true;
    }

    return result;
}

} /* namespace tr_vr */
