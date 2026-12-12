#include "tr_vr_i2s.hpp"

#ifdef ESP_PLATFORM

#include <algorithm>
#include <cmath>
#include <vector>

#include "driver/i2s_std.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"

namespace tr_vr {

namespace {
constexpr const char *kTag = "tr_vr_i2s";
constexpr float kDcBlockAlpha = 0.995f;
} /* namespace */

I2sMic::~I2sMic() {
    deinit();
}

esp_err_t I2sMic::init(const esp_tr_vr_i2s_config_t &cfg) {
    if (initialized_) {
        return ESP_ERR_INVALID_STATE;
    }

    bit_shift_ = cfg.bit_shift;

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(
        static_cast<decltype(i2s_chan_config_t::id)>(cfg.i2s_port), I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 6;
    chan_cfg.dma_frame_num = 320;

    i2s_chan_handle_t rx_handle = nullptr;
    esp_err_t err = i2s_new_channel(&chan_cfg, nullptr, &rx_handle);
    if (err != ESP_OK) {
        ESP_LOGE(kTag, "i2s_new_channel failed: %s", esp_err_to_name(err));
        return err;
    }

    i2s_std_config_t std_cfg = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED,
            .bclk = static_cast<gpio_num_t>(cfg.bck_gpio),
            .ws = static_cast<gpio_num_t>(cfg.ws_gpio),
            .dout = I2S_GPIO_UNUSED,
            .din = static_cast<gpio_num_t>(cfg.din_gpio),
            .invert_flags = {
                .mclk_inv = false,
                .bclk_inv = false,
                .ws_inv = false,
            },
        },
    };
    std_cfg.slot_cfg.slot_mask = cfg.channel_left ? I2S_STD_SLOT_LEFT : I2S_STD_SLOT_RIGHT;

    err = i2s_channel_init_std_mode(rx_handle, &std_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(kTag, "i2s_channel_init_std_mode failed: %s", esp_err_to_name(err));
        i2s_del_channel(rx_handle);
        return err;
    }

    rx_chan_ = static_cast<void *>(rx_handle);
    dc_prev_in_ = 0.0f;
    dc_prev_out_ = 0.0f;
    initialized_ = true;
    started_ = false;
    return ESP_OK;
}

esp_err_t I2sMic::start() {
    if (!initialized_) {
        return ESP_ERR_INVALID_STATE;
    }
    if (started_) {
        return ESP_OK;
    }
    esp_err_t err = i2s_channel_enable(static_cast<i2s_chan_handle_t>(rx_chan_));
    if (err == ESP_OK) {
        started_ = true;
    }
    return err;
}

esp_err_t I2sMic::stop() {
    if (!initialized_ || !started_) {
        return ESP_OK;
    }
    esp_err_t err = i2s_channel_disable(static_cast<i2s_chan_handle_t>(rx_chan_));
    if (err == ESP_OK) {
        started_ = false;
    }
    return err;
}

void I2sMic::deinit() {
    if (!initialized_) {
        return;
    }
    stop();
    if (rx_chan_) {
        i2s_del_channel(static_cast<i2s_chan_handle_t>(rx_chan_));
        rx_chan_ = nullptr;
    }
    initialized_ = false;
}

esp_err_t I2sMic::read_samples(int16_t *out_pcm, size_t num_samples, size_t *out_read, uint32_t timeout_ms) {
    if (!initialized_ || !started_ || !out_pcm || num_samples == 0) {
        return ESP_ERR_INVALID_STATE;
    }

    std::vector<int32_t> raw_buf(num_samples);
    size_t bytes_read = 0;
    const size_t bytes_to_read = num_samples * sizeof(int32_t);
    esp_err_t err = i2s_channel_read(
        static_cast<i2s_chan_handle_t>(rx_chan_),
        raw_buf.data(),
        bytes_to_read,
        &bytes_read,
        pdMS_TO_TICKS(timeout_ms));

    const size_t samples_read = bytes_read / sizeof(int32_t);
    for (size_t i = 0; i < samples_read; ++i) {
        const float x = static_cast<float>(raw_buf[i] >> bit_shift_);
        const float y = x - dc_prev_in_ + kDcBlockAlpha * dc_prev_out_;
        dc_prev_in_ = x;
        dc_prev_out_ = y;

        constexpr float kKnee = 26000.0f;
        constexpr float kHeadroom = 6767.0f;
        float limited = y;
        if (y > kKnee) {
            limited = kKnee + kHeadroom * std::tanh((y - kKnee) / kHeadroom);
        } else if (y < -kKnee) {
            limited = -kKnee + kHeadroom * std::tanh((y + kKnee) / kHeadroom);
        }
        const float soft_clamped = std::max(-32768.0f, std::min(32767.0f, limited));
        out_pcm[i] = static_cast<int16_t>(soft_clamped);
    }

    if (out_read) {
        *out_read = samples_read;
    }
    return err;
}

} /* namespace tr_vr */

#else

namespace tr_vr {

I2sMic::~I2sMic() {}
esp_err_t I2sMic::init(const esp_tr_vr_i2s_config_t &) { return ESP_FAIL; }
esp_err_t I2sMic::start() { return ESP_FAIL; }
esp_err_t I2sMic::stop() { return ESP_OK; }
void I2sMic::deinit() {}
esp_err_t I2sMic::read_samples(int16_t *, size_t, size_t *out_read, uint32_t) {
    if (out_read) {
        *out_read = 0;
    }
    return ESP_FAIL;
}

} /* namespace tr_vr */

#endif /* ESP_PLATFORM */
