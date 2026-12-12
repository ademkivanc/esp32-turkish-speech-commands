#ifndef TR_VR_CTC_ENGINE_HPP
#define TR_VR_CTC_ENGINE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tr_vr {

class CtcEngine {
public:
    static constexpr int kInputFrames = 240;
    static constexpr int kInputMels = 40;

    CtcEngine() = default;
    ~CtcEngine();

    bool load_from_rodata(const uint8_t *model_data, int expected_vocab_size);
    bool load_from_partition(const char *partition_label, int expected_vocab_size);
    void unload();

    bool is_loaded() const { return model_ != nullptr; }

    /**
     * Run CTC acoustic model inference on a [1, 1, 240, 40] normalized Fbank tensor.
     * Outputs row-major [out_frames x vocab_size] floating-point logits.
     */
    bool infer(const float *fbank_240x40, std::vector<float> &out_logits, int &out_frames);

private:
    void *model_ = nullptr;
    int expected_vocab_size_ = 31;
};

} /* namespace tr_vr */

#endif /* TR_VR_CTC_ENGINE_HPP */
