/*
 * ESP-SR independent Turkish Voice Recognition (esp_tr_vr) public C API.
 */

#ifndef ESP_TR_VR_H
#define ESP_TR_VR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef ESP_PLATFORM
#include "esp_err.h"
#include "sdkconfig.h"
#else
#ifndef ESP_ERR_T_DEFINED
#define ESP_ERR_T_DEFINED
typedef int esp_err_t;
#endif
#ifndef ESP_OK
#define ESP_OK 0
#define ESP_FAIL (-1)
#define ESP_ERR_INVALID_ARG 0x102
#define ESP_ERR_INVALID_STATE 0x103
#define ESP_ERR_NO_MEM 0x101
#define ESP_ERR_TIMEOUT 0x107
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifdef CONFIG_TR_VR_CONFIDENCE_THRESHOLD
#define ESP_TR_VR_DEFAULT_CONF_THRESH (CONFIG_TR_VR_CONFIDENCE_THRESHOLD / 100.0f)
#else
#define ESP_TR_VR_DEFAULT_CONF_THRESH 0.40f
#endif

#ifdef CONFIG_TR_VR_COOLDOWN_MS
#define ESP_TR_VR_DEFAULT_COOLDOWN_MS CONFIG_TR_VR_COOLDOWN_MS
#else
#define ESP_TR_VR_DEFAULT_COOLDOWN_MS 1000
#endif

#ifdef CONFIG_TR_VR_VAD_THRESHOLD
#define ESP_TR_VR_DEFAULT_VAD_THRESHOLD CONFIG_TR_VR_VAD_THRESHOLD
#else
#define ESP_TR_VR_DEFAULT_VAD_THRESHOLD 460
#endif

#ifdef CONFIG_TR_VR_AUDIO_TASK_CORE
#define ESP_TR_VR_DEFAULT_AUDIO_CORE CONFIG_TR_VR_AUDIO_TASK_CORE
#else
#define ESP_TR_VR_DEFAULT_AUDIO_CORE 0
#endif

#ifdef CONFIG_TR_VR_INFER_TASK_CORE
#define ESP_TR_VR_DEFAULT_INFER_CORE CONFIG_TR_VR_INFER_TASK_CORE
#else
#define ESP_TR_VR_DEFAULT_INFER_CORE 1
#endif

typedef enum {
    ESP_TR_VR_EVENT_COMMAND = 0,     /**< Recognized command emitted */
    ESP_TR_VR_EVENT_VAD_START = 1,   /**< Speech activity started */
    ESP_TR_VR_EVENT_VAD_STOP = 2     /**< Speech activity ended */
} esp_tr_vr_event_type_t;

typedef struct {
    esp_tr_vr_event_type_t type;
    int command_id;                  /**< Id passed to esp_tr_vr_add_command() */
    const char *label;               /**< Matched UTF-8 command label */
    const char *transcript;          /**< What the model heard (greedy CTC transcript) */
    float confidence;                /**< Confidence score [0.0, 1.0] */
    uint32_t infer_time_ms;          /**< Model inference latency in milliseconds */
} esp_tr_vr_event_t;

typedef void (*esp_tr_vr_event_cb_t)(const esp_tr_vr_event_t *event, void *user_ctx);

typedef struct {
    bool enabled;                    /**< If false, caller pushes PCM via esp_tr_vr_feed_pcm() */
    int i2s_port;                    /**< I2S controller port (e.g. 0) */
    int bck_gpio;                    /**< I2S BCK / SCK GPIO */
    int ws_gpio;                     /**< I2S WS / LRCK GPIO */
    int din_gpio;                    /**< I2S DIN / SD GPIO */
    bool channel_left;               /**< true: L/R pin tied to GND (left slot), false: VDD (right) */
    uint8_t bit_shift;               /**< Right shift from 32-bit I2S word to int16 (default 13) */
} esp_tr_vr_i2s_config_t;

typedef struct {
    const uint8_t *model_data;       /**< Pointer to embedded .espdl rodata binary */
    const char *model_partition;     /**< Optional flash partition label if model_data is NULL */
    float confidence_threshold;      /**< Min confidence to trigger (default 0.40f) */
    float llr_margin;                /**< Min per-frame LLR lead over 2nd-best command (default 0.18f) */
    uint32_t cooldown_ms;            /**< Suppression period after trigger (default 1000 ms) */
    float vad_rms_threshold;         /**< VAD RMS threshold in int16 scale (default 460.0f) */
    int audio_task_core;             /**< FreeRTOS core for I2S task (default 0) */
    int infer_task_core;             /**< FreeRTOS core for Fbank + ESP-DL inference task (default 1) */
    esp_tr_vr_i2s_config_t i2s;
    esp_tr_vr_event_cb_t event_cb;
    void *user_ctx;
} esp_tr_vr_config_t;

#define ESP_TR_VR_CONFIG_DEFAULT() { \
    .model_data = NULL, \
    .model_partition = NULL, \
    .confidence_threshold = ESP_TR_VR_DEFAULT_CONF_THRESH, \
    .llr_margin = 0.18f, \
    .cooldown_ms = ESP_TR_VR_DEFAULT_COOLDOWN_MS, \
    .vad_rms_threshold = (float)ESP_TR_VR_DEFAULT_VAD_THRESHOLD, \
    .audio_task_core = ESP_TR_VR_DEFAULT_AUDIO_CORE, \
    .infer_task_core = ESP_TR_VR_DEFAULT_INFER_CORE, \
    .i2s = { \
        .enabled = true, \
        .i2s_port = 0, \
        .bck_gpio = 15, \
        .ws_gpio = 16, \
        .din_gpio = 17, \
        .channel_left = true, \
        .bit_shift = 13, \
    }, \
    .event_cb = NULL, \
    .user_ctx = NULL, \
}

typedef struct esp_tr_vr_ctx *esp_tr_vr_handle_t;

esp_err_t esp_tr_vr_init(const esp_tr_vr_config_t *config, esp_tr_vr_handle_t *out_handle);
esp_err_t esp_tr_vr_start(esp_tr_vr_handle_t handle);
esp_err_t esp_tr_vr_stop(esp_tr_vr_handle_t handle);
esp_err_t esp_tr_vr_feed_pcm(esp_tr_vr_handle_t handle, const int16_t *pcm, size_t num_samples);
esp_err_t esp_tr_vr_reset(esp_tr_vr_handle_t handle);
esp_err_t esp_tr_vr_deinit(esp_tr_vr_handle_t handle);

/**
 * Runtime command registration.
 * Multiple phrases may share the same command_id as aliases.
 */
esp_err_t esp_tr_vr_add_command(esp_tr_vr_handle_t handle, int command_id, const char *utf8_phrase);
esp_err_t esp_tr_vr_remove_command(esp_tr_vr_handle_t handle, int command_id);
esp_err_t esp_tr_vr_clear_commands(esp_tr_vr_handle_t handle);

/**
 * Diagnostic: decode a complete 16 kHz PCM utterance (<= ~2.4 s) offline through
 * Fbank -> ESP-DL CTC -> command decoder and log feature/logit checksums that
 * training/selftest_reference.py reproduces on the PC. Call before esp_tr_vr_start()
 * or after esp_tr_vr_stop(): it uses the same model instance as the inference task.
 */
esp_err_t esp_tr_vr_selftest_pcm(esp_tr_vr_handle_t handle, const int16_t *pcm, size_t num_samples);

#ifdef __cplusplus
}
#endif

#endif /* ESP_TR_VR_H */
