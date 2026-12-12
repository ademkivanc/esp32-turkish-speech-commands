/*
 * INMP441 -> USB serial PCM streamer for collecting on-device training data.
 *
 * Uses the exact same capture pipeline as esp_tr_vr (tr_vr::I2sMic: 32-bit I2S,
 * right shift, DC-blocking HPF, tanh soft limiter) so recordings match what the
 * recognizer sees at runtime.
 *
 * Frame format (little endian), one frame every 20 ms:
 *   0xA5 0x5A | uint16 seq | uint16 n_samples (=320) | int16 pcm[n_samples]
 */

#include <cstdint>
#include <cstring>

#include "driver/uart.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "tr_vr_i2s.hpp"

static const char *TAG = "mic_recorder";

static constexpr uart_port_t kUart = UART_NUM_0;
static constexpr int kStreamBaud = 921600;
static constexpr size_t kFrameSamples = 320; /* 20 ms @ 16 kHz */
static constexpr uint8_t kBitShift = 13;     /* must match dynamic_commands_demo */

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "INMP441 kayit modu: %d baud ile PCM akisi baslayacak", kStreamBaud);
    vTaskDelay(pdMS_TO_TICKS(200));

    esp_tr_vr_i2s_config_t mic_cfg = {};
    mic_cfg.enabled = true;
    mic_cfg.i2s_port = 0;
    mic_cfg.bck_gpio = 15;
    mic_cfg.ws_gpio = 16;
    mic_cfg.din_gpio = 17;
    mic_cfg.channel_left = true;
    mic_cfg.bit_shift = kBitShift;

    tr_vr::I2sMic mic;
    ESP_ERROR_CHECK(mic.init(mic_cfg));
    ESP_ERROR_CHECK(mic.start());

    /* Silence all logging before switching the console UART to binary streaming. */
    esp_log_level_set("*", ESP_LOG_NONE);
    vTaskDelay(pdMS_TO_TICKS(50));

    uart_config_t uart_cfg = {};
    uart_cfg.baud_rate = kStreamBaud;
    uart_cfg.data_bits = UART_DATA_8_BITS;
    uart_cfg.parity = UART_PARITY_DISABLE;
    uart_cfg.stop_bits = UART_STOP_BITS_1;
    uart_cfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    uart_cfg.source_clk = UART_SCLK_DEFAULT;
    ESP_ERROR_CHECK(uart_driver_install(kUart, 1024, 16384, 0, nullptr, 0));
    ESP_ERROR_CHECK(uart_param_config(kUart, &uart_cfg));

    static uint8_t frame[6 + kFrameSamples * sizeof(int16_t)];
    static int16_t pcm[kFrameSamples];
    uint16_t seq = 0;

    /* Discard the first 300 ms while the DC-blocking filter settles. */
    for (int i = 0; i < 15; ++i) {
        size_t n = 0;
        mic.read_samples(pcm, kFrameSamples, &n, 100);
    }

    while (true) {
        size_t got = 0;
        while (got < kFrameSamples) {
            size_t n = 0;
            mic.read_samples(pcm + got, kFrameSamples - got, &n, 100);
            got += n;
        }
        frame[0] = 0xA5;
        frame[1] = 0x5A;
        frame[2] = static_cast<uint8_t>(seq & 0xFF);
        frame[3] = static_cast<uint8_t>(seq >> 8);
        frame[4] = static_cast<uint8_t>(kFrameSamples & 0xFF);
        frame[5] = static_cast<uint8_t>(kFrameSamples >> 8);
        std::memcpy(frame + 6, pcm, sizeof(pcm));
        uart_write_bytes(kUart, frame, sizeof(frame));
        ++seq;
    }
}
