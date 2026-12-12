#ifndef TR_VR_I2S_HPP
#define TR_VR_I2S_HPP

#include <cstddef>
#include <cstdint>

#include "esp_tr_vr.h"

namespace tr_vr {

class I2sMic {
public:
    I2sMic() = default;
    ~I2sMic();

    esp_err_t init(const esp_tr_vr_i2s_config_t &cfg);
    esp_err_t start();
    esp_err_t stop();
    void deinit();

    /**
     * Read up to num_samples mono int16 PCM samples from I2S DMA,
     * applying right-shift scaling and 1st-order DC blocking filter.
     */
    esp_err_t read_samples(int16_t *out_pcm, size_t num_samples, size_t *out_read, uint32_t timeout_ms);

private:
    void *rx_chan_ = nullptr;
    uint8_t bit_shift_ = 14;
    bool initialized_ = false;
    bool started_ = false;

    float dc_prev_in_ = 0.0f;
    float dc_prev_out_ = 0.0f;
};

} /* namespace tr_vr */

#endif /* TR_VR_I2S_HPP */
