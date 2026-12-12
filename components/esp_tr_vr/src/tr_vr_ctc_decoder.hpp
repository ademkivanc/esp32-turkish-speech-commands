#ifndef TR_VR_CTC_DECODER_HPP
#define TR_VR_CTC_DECODER_HPP

#include <cstddef>
#include <string>
#include <vector>

namespace tr_vr {

struct CtcCommandEntry {
    int command_id = -1;
    std::string raw_phrase;
    std::string normalized_phrase;
    std::vector<int> tokens;
};

struct CtcDecodeResult {
    bool matched = false;
    int command_id = -1;
    std::string matched_phrase;
    std::string greedy_transcript;
    float confidence = 0.0f;
    float best_llr = -100.0f;
    float second_llr = -100.0f;
};

class CtcCommandDecoder {
public:
    bool add_command(int command_id, const std::string &utf8_phrase);
    void remove_command(int command_id);
    void clear_commands();

    size_t command_count() const { return entries_.size(); }

    /**
     * Score registered commands against [num_frames x vocab_size] CTC logits
     * using exact log-space CTC Viterbi alignment and free-CTC LLR OOV rejection.
     */
    CtcDecodeResult decode(const float *logits,
                           int num_frames,
                           int vocab_size,
                           float confidence_threshold = 0.55f,
                           float llr_margin = 0.12f) const;

private:
    std::vector<CtcCommandEntry> entries_;
};

} /* namespace tr_vr */

#endif /* TR_VR_CTC_DECODER_HPP */
