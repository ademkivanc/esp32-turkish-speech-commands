#include <cstdio>

#include "driver/gpio.h"
#include "esp_log.h"
#include "esp_tr_vr.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "sdkconfig.h"

static const char *TAG = "dynamic_ctc_demo";

#ifdef HAVE_TR_CTC_MODEL
extern const uint8_t turkish_ctc_espdl_start[] asm("_binary_turkish_ctc_espdl_start");
#endif

#ifdef HAVE_SELFTEST_PCM
/* 16 kHz int16 "kırmızı" captured live from the INMP441 (training/live_test.py), decoded once at
 * boot to compare the on-chip Fbank + ESP-DL output with training/selftest_reference.py. */
extern const uint8_t selftest_pcm_start[] asm("_binary_kirmizi_pcm_start");
extern const uint8_t selftest_pcm_end[] asm("_binary_kirmizi_pcm_end");
#endif

enum {
    CMD_KIRMIZI = 1,
    CMD_YESIL = 2,
    CMD_MAVI = 3,
    CMD_SARI = 4,
    CMD_ISIGI_AC = 5,
    CMD_ISIGI_KAPAT = 6,
    CMD_KLIMA_24 = 7,
    CMD_PERDE_AC = 8,
    CMD_MUZIK_DURDUR = 9,
    CMD_SOLA_DON = 10,
    CMD_SAGA_DON = 11,
};

struct LedChannel {
    gpio_num_t gpio;
    const char *name;
    bool state;
};

static LedChannel s_leds[4] = {
    {static_cast<gpio_num_t>(CONFIG_DEMO_LED_KIRMIZI_GPIO), "Kırmızı", false},
    {static_cast<gpio_num_t>(CONFIG_DEMO_LED_YESIL_GPIO), "Yeşil", false},
    {static_cast<gpio_num_t>(CONFIG_DEMO_LED_MAVI_GPIO), "Mavi", false},
    {static_cast<gpio_num_t>(CONFIG_DEMO_LED_SARI_GPIO), "Sarı", false},
};

static void set_led(size_t idx, bool on) {
    s_leds[idx].state = on;
    gpio_set_level(s_leds[idx].gpio, on ? 1 : 0);
}

static void toggle_led(size_t idx) {
    set_led(idx, !s_leds[idx].state);
    ESP_LOGI(TAG, "LED [%s] -> %s", s_leds[idx].name, s_leds[idx].state ? "AÇIK" : "KAPALI");
}

static void set_all_leds(bool on) {
    for (size_t i = 0; i < 4; ++i) {
        set_led(i, on);
    }
    ESP_LOGI(TAG, "Tüm LED'ler -> %s", on ? "AÇIK" : "KAPALI");
}

/* Blinking runs in its own task: the voice callback executes on the inference task and must not
 * block for ~1 s, or the 640 ms PCM stream buffer would overflow and audio would be dropped. */
static QueueHandle_t s_blink_queue = nullptr;

static void blink_task(void *) {
    size_t idx = 0;
    while (true) {
        if (xQueueReceive(s_blink_queue, &idx, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        const bool prev = s_leds[idx].state;
        for (int i = 0; i < 4; ++i) {
            gpio_set_level(s_leds[idx].gpio, 1);
            vTaskDelay(pdMS_TO_TICKS(150));
            gpio_set_level(s_leds[idx].gpio, 0);
            vTaskDelay(pdMS_TO_TICKS(150));
        }
        set_led(idx, prev);
    }
}

static void blink_led(size_t idx) {
    ESP_LOGI(TAG, "LED [%s] -> YANIP SÖNÜYOR", s_leds[idx].name);
    if (s_blink_queue) {
        xQueueSend(s_blink_queue, &idx, 0);
    }
}

static void init_leds() {
    gpio_config_t io_conf = {};
    io_conf.mode = GPIO_MODE_OUTPUT;
    io_conf.pull_down_en = GPIO_PULLDOWN_DISABLE;
    io_conf.pull_up_en = GPIO_PULLUP_DISABLE;
    io_conf.intr_type = GPIO_INTR_DISABLE;

    uint64_t mask = 0;
    for (const auto &led : s_leds) {
        mask |= (1ULL << static_cast<uint32_t>(led.gpio));
    }
    io_conf.pin_bit_mask = mask;
    ESP_ERROR_CHECK(gpio_config(&io_conf));

    for (size_t i = 0; i < 4; ++i) {
        set_led(i, true);
        vTaskDelay(pdMS_TO_TICKS(120));
        set_led(i, false);
    }

    s_blink_queue = xQueueCreate(4, sizeof(size_t));
    xTaskCreate(blink_task, "led_blink", 2048, nullptr, 3, nullptr);
}

#ifdef HAVE_TR_CTC_MODEL
static void on_voice_event(const esp_tr_vr_event_t *event, void *user_ctx) {
    (void)user_ctx;
    if (!event) {
        return;
    }

    if (event->type == ESP_TR_VR_EVENT_VAD_START) {
        ESP_LOGI(TAG, "Konuşma başladı...");
        return;
    }
    if (event->type == ESP_TR_VR_EVENT_VAD_STOP) {
        ESP_LOGI(TAG, "Konuşma bitti, CTC çözümleniyor...");
        return;
    }
    if (event->type != ESP_TR_VR_EVENT_COMMAND) {
        return;
    }

    ESP_LOGI(TAG, "Dinamik Komut: '%s' (id=%d, transkript='%s', güven=%.2f, süre=%lu ms)",
             event->label ? event->label : "",
             event->command_id,
             event->transcript ? event->transcript : "",
             event->confidence,
             static_cast<unsigned long>(event->infer_time_ms));

    switch (event->command_id) {
    case CMD_KIRMIZI:
        toggle_led(0);
        break;
    case CMD_YESIL:
        toggle_led(1);
        break;
    case CMD_MAVI:
        toggle_led(2);
        break;
    case CMD_SARI:
        toggle_led(3);
        break;
    case CMD_ISIGI_AC:
        set_all_leds(true);
        break;
    case CMD_ISIGI_KAPAT:
        set_all_leds(false);
        break;
    case CMD_SOLA_DON:
        blink_led(0); /* Kırmızı */
        break;
    case CMD_SAGA_DON:
        blink_led(3); /* Sarı */
        break;
    case CMD_KLIMA_24:
    case CMD_PERDE_AC:
    case CMD_MUZIK_DURDUR:
        ESP_LOGI(TAG, "Dinamik aksiyon tetiklendi -> '%s'", event->label ? event->label : "");
        break;
    default:
        break;
    }
}
#endif

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "ESP32-S3 Türkçe Sesli Komut Örneği Başlatılıyor...");
    init_leds();

#ifndef HAVE_TR_CTC_MODEL
    ESP_LOGW(TAG, "Gömülü CTC modeli (models/turkish_ctc.espdl) bulunamadı!");
    ESP_LOGW(TAG, "Lütfen training/{prepare_ctc_data.py,train_ctc.py,export_ctc_espdl.py} çalıştırın.");
    while (true) {
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
#else
    esp_tr_vr_config_t cfg = ESP_TR_VR_CONFIG_DEFAULT();
    cfg.model_data = turkish_ctc_espdl_start;
    cfg.confidence_threshold = 0.40f;
    cfg.llr_margin = 0.18f;
    cfg.vad_rms_threshold = 460.0f;
    cfg.i2s.enabled = true;
    cfg.i2s.bit_shift = 13;
    cfg.i2s.bck_gpio = CONFIG_DEMO_I2S_BCK_GPIO;
    cfg.i2s.ws_gpio = CONFIG_DEMO_I2S_WS_GPIO;
    cfg.i2s.din_gpio = CONFIG_DEMO_I2S_DIN_GPIO;
#ifdef CONFIG_DEMO_I2S_CHANNEL_LEFT
    cfg.i2s.channel_left = true;
#else
    cfg.i2s.channel_left = false;
#endif
    cfg.event_cb = on_voice_event;

    esp_tr_vr_handle_t vr = nullptr;
    ESP_ERROR_CHECK(esp_tr_vr_init(&cfg, &vr));

    /* Yeniden eğitim olmadan çalışma zamanında metinle dinamik komut ekleme */
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_KIRMIZI, "kırmızı"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_YESIL, "yeşil"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_MAVI, "mavi"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_SARI, "sarı"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_ISIGI_AC, "ışığı aç"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_ISIGI_AC, "ışıkları aç"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_ISIGI_AC, "lambayı aç"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_ISIGI_KAPAT, "ışığı kapat"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_ISIGI_KAPAT, "ışıkları kapat"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_ISIGI_KAPAT, "lambayı kapat"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_KLIMA_24, "klimayı 24 derece yap"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_PERDE_AC, "perdeyi aç"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_MUZIK_DURDUR, "müziği durdur"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_SOLA_DON, "sola dön"));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, CMD_SAGA_DON, "sağa dön"));

#ifdef HAVE_SELFTEST_PCM
    esp_tr_vr_selftest_pcm(vr,
                           reinterpret_cast<const int16_t *>(selftest_pcm_start),
                           static_cast<size_t>(selftest_pcm_end - selftest_pcm_start) / sizeof(int16_t));
#endif

    ESP_ERROR_CHECK(esp_tr_vr_start(vr));

    ESP_LOGI(TAG, "Dinamik Komutlar Aktif! İstediğiniz komutu söyleyin...");

    while (true) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
#endif
}
