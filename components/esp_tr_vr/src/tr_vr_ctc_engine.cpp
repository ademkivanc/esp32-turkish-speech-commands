#include "tr_vr_ctc_engine.hpp"

#ifdef ESP_PLATFORM

#include <cmath>
#include <map>
#include <string>

#include "dl_model_base.hpp"
#include "dl_tensor_base.hpp"
#include "esp_log.h"

namespace tr_vr {

namespace {
constexpr const char *kTag = "tr_vr_ctc";

void log_ctc_model_info(dl::Model *m) {
    auto inputs = m->get_inputs();
    auto outputs = m->get_outputs();
    if (!inputs.empty()) {
        dl::TensorBase *in = inputs.begin()->second;
        const auto &sh = in->get_shape();
        ESP_LOGI(kTag, "CTC input '%s': shape=[%d,%d,%d,%d] size=%d dtype=%d exp=%d",
                 inputs.begin()->first.c_str(),
                 sh.size() > 0 ? sh[0] : 0,
                 sh.size() > 1 ? sh[1] : 0,
                 sh.size() > 2 ? sh[2] : 0,
                 sh.size() > 3 ? sh[3] : 0,
                 in->get_size(),
                 static_cast<int>(in->get_dtype()),
                 in->get_exponent());
    }
    if (!outputs.empty()) {
        dl::TensorBase *out = outputs.begin()->second;
        const auto &sh = out->get_shape();
        ESP_LOGI(kTag, "CTC output '%s': shape=[%d,%d,%d,%d] size=%d dtype=%d exp=%d",
                 outputs.begin()->first.c_str(),
                 sh.size() > 0 ? sh[0] : 0,
                 sh.size() > 1 ? sh[1] : 0,
                 sh.size() > 2 ? sh[2] : 0,
                 sh.size() > 3 ? sh[3] : 0,
                 out->get_size(),
                 static_cast<int>(out->get_dtype()),
                 out->get_exponent());
    }
}

template <typename T>
void read_tensor_dequantized(dl::TensorBase *tensor, float scale, std::vector<float> &dst) {
    const int n = tensor->get_size();
    dst.resize(static_cast<size_t>(n));
    const auto *ptr = tensor->get_element_ptr<T>();
    for (int i = 0; i < n; ++i) {
        dst[static_cast<size_t>(i)] = static_cast<float>(ptr[i]) * scale;
    }
}

} /* namespace */

CtcEngine::~CtcEngine() {
    unload();
}

bool CtcEngine::load_from_rodata(const uint8_t *model_data, int expected_vocab_size) {
    unload();
    if (!model_data) {
        ESP_LOGE(kTag, "model_data is null");
        return false;
    }

    auto *m = new dl::Model(reinterpret_cast<const char *>(model_data),
                            fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    if (!m || m->get_inputs().empty() || m->get_outputs().empty()) {
        ESP_LOGE(kTag, "Failed to load CTC .espdl model from rodata");
        delete m;
        return false;
    }
    m->minimize();
    log_ctc_model_info(m);
    model_ = static_cast<void *>(m);
    expected_vocab_size_ = expected_vocab_size;
    return true;
}

bool CtcEngine::load_from_partition(const char *partition_label, int expected_vocab_size) {
    unload();
    if (!partition_label) {
        ESP_LOGE(kTag, "partition_label is null");
        return false;
    }

    auto *m = new dl::Model(partition_label, fbs::MODEL_LOCATION_IN_FLASH_PARTITION);
    if (!m || m->get_inputs().empty() || m->get_outputs().empty()) {
        ESP_LOGE(kTag, "Failed to load CTC .espdl model from partition '%s'", partition_label);
        delete m;
        return false;
    }
    m->minimize();
    log_ctc_model_info(m);
    model_ = static_cast<void *>(m);
    expected_vocab_size_ = expected_vocab_size;
    return true;
}

void CtcEngine::unload() {
    if (model_) {
        delete static_cast<dl::Model *>(model_);
        model_ = nullptr;
    }
}

bool CtcEngine::infer(const float *fbank_240x40, std::vector<float> &out_logits, int &out_frames) {
    if (!model_ || !fbank_240x40) {
        return false;
    }

    auto *m = static_cast<dl::Model *>(model_);
    auto inputs = m->get_inputs();
    auto outputs = m->get_outputs();
    if (inputs.empty() || outputs.empty()) {
        return false;
    }

    dl::TensorBase *model_input = inputs.begin()->second;
    dl::TensorBase in_tensor(
        {1, 1, kInputFrames, kInputMels},
        const_cast<float *>(fbank_240x40),
        0,
        dl::DATA_TYPE_FLOAT,
        false);

    if (!model_input->assign(&in_tensor)) {
        ESP_LOGE(kTag, "Failed to assign CTC input tensor");
        return false;
    }

    m->run();

    dl::TensorBase *model_output = outputs.begin()->second;
    const int out_size = model_output->get_size();
    const auto &shape = model_output->get_shape();
    if (out_size <= 0 || expected_vocab_size_ <= 0 || (out_size % expected_vocab_size_) != 0) {
        ESP_LOGE(kTag, "Unexpected CTC output size: %d (vocab=%d)", out_size, expected_vocab_size_);
        return false;
    }

    std::vector<float> raw;
    const dl::dtype_t dtype = model_output->get_dtype();
    const float scale = std::pow(2.0f, static_cast<float>(model_output->get_exponent()));
    if (dtype == dl::DATA_TYPE_INT8) {
        read_tensor_dequantized<int8_t>(model_output, scale, raw);
    } else if (dtype == dl::DATA_TYPE_INT16) {
        read_tensor_dequantized<int16_t>(model_output, scale, raw);
    } else if (dtype == dl::DATA_TYPE_FLOAT) {
        read_tensor_dequantized<float>(model_output, 1.0f, raw);
    } else {
        ESP_LOGE(kTag, "Unsupported CTC output dtype: %d", static_cast<int>(dtype));
        return false;
    }

    out_frames = out_size / expected_vocab_size_;
    const bool is_nchw_channels_first =
        (shape.size() == 4 && shape[1] == expected_vocab_size_ && shape[3] != expected_vocab_size_) ||
        (shape.size() == 3 && shape[1] == expected_vocab_size_ && shape[2] != expected_vocab_size_);

    if (!is_nchw_channels_first) {
        out_logits = std::move(raw);
        return true;
    }

    out_logits.resize(static_cast<size_t>(out_size));
    for (int t = 0; t < out_frames; ++t) {
        for (int c = 0; c < expected_vocab_size_; ++c) {
            out_logits[static_cast<size_t>(t * expected_vocab_size_ + c)] =
                raw[static_cast<size_t>(c * out_frames + t)];
        }
    }
    return true;
}

} /* namespace tr_vr */

#else

namespace tr_vr {

CtcEngine::~CtcEngine() {}
bool CtcEngine::load_from_rodata(const uint8_t *, int) { return false; }
bool CtcEngine::load_from_partition(const char *, int) { return false; }
void CtcEngine::unload() {}
bool CtcEngine::infer(const float *, std::vector<float> &, int &) { return false; }

} /* namespace tr_vr */

#endif /* ESP_PLATFORM */
