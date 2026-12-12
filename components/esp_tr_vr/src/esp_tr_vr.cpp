#include "esp_tr_vr.h"

#ifdef ESP_PLATFORM

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/stream_buffer.h"
#include "freertos/task.h"
#include "tr_vr_ctc_decoder.hpp"
#include "tr_vr_ctc_engine.hpp"
#include "tr_vr_fbank.hpp"
#include "tr_vr_i2s.hpp"
#include "tr_vr_vad.hpp"
#include "tr_vr_vocab.hpp"

namespace {
constexpr const char *kTag = "esp_tr_vr";
constexpr size_t kFrameHopSamples = tr_vr::FbankExtractor::kFrameShift; /* 160 = 10 ms */
constexpr size_t kStreamBufBytes = kFrameHopSamples * sizeof(int16_t) * 64; /* ~640 ms */
constexpr int kCtcPreRollFrames = 30; /* 300 ms pre-roll before VAD start */
constexpr uint32_t kStartupSettleFrames = 25; /* 250 ms I2S DC-HPF settle */
constexpr int kCtcMinUtteranceFrames = 40; /* 400 ms min speech length */
constexpr int kCtcSlideStartFrames = 190; /* 1.9 s before sliding CTC fires on long speech */
constexpr int kCtcSlideStepFrames = 60; /* 600 ms sliding CTC stride while speaking */
constexpr int kCtcHangoverFrames = 25; /* 250 ms endpointing */
constexpr int kCtcOnsetFrames = 3; /* 30 ms of speech before triggering */
constexpr uint32_t kInferStackBytes = 16384;
} /* namespace */

struct esp_tr_vr_ctx {
    esp_tr_vr_config_t cfg;
    std::unique_ptr<tr_vr::FbankExtractor> fbank;
    std::unique_ptr<tr_vr::EnergyVad> vad;
    std::unique_ptr<tr_vr::CtcEngine> ctc_engine;
    std::unique_ptr<tr_vr::CtcCommandDecoder> ctc_decoder;
    std::unique_ptr<tr_vr::I2sMic> mic;

    SemaphoreHandle_t decoder_mutex = nullptr;
    StreamBufferHandle_t pcm_stream = nullptr;
    TaskHandle_t audio_task = nullptr;
    TaskHandle_t infer_task = nullptr;

    volatile bool running = false;
    volatile bool reset_requested = false;
};

static uint32_t now_ms() {
    return static_cast<uint32_t>(esp_timer_get_time() / 1000LL);
}

static void audio_capture_task(void *arg) {
    auto *ctx = static_cast<esp_tr_vr_ctx *>(arg);
    int16_t frame[kFrameHopSamples];

    while (ctx->running) {
        size_t read_count = 0;
        esp_err_t err = ctx->mic->read_samples(frame, kFrameHopSamples, &read_count, 50);
        if (err == ESP_OK && read_count > 0) {
            xStreamBufferSend(ctx->pcm_stream, frame, read_count * sizeof(int16_t), pdMS_TO_TICKS(10));
        }
    }

    ctx->audio_task = nullptr;
    vTaskDelete(nullptr);
}

static bool run_ctc_utterance(esp_tr_vr_ctx *ctx,
                              int utt_frames,
                              std::vector<float> &window_buf,
                              std::vector<float> &logits,
                              uint32_t &last_cmd_ms,
                              int &last_cmd_id) {
    ctx->fbank->get_normalized_utterance(utt_frames, window_buf.data());
    const int64_t t0 = esp_timer_get_time();
    int out_frames = 0;
    const bool ok = ctx->ctc_engine->infer(window_buf.data(), logits, out_frames);
    const uint32_t latency_ms = static_cast<uint32_t>((esp_timer_get_time() - t0) / 1000LL);
    if (!ok || out_frames <= 0) {
        return false;
    }

    tr_vr::CtcDecodeResult res;
    if (ctx->decoder_mutex && xSemaphoreTake(ctx->decoder_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
        res = ctx->ctc_decoder->decode(
            logits.data(),
            out_frames,
            tr_vr::kVocabSize,
            ctx->cfg.confidence_threshold,
            ctx->cfg.llr_margin);
        xSemaphoreGive(ctx->decoder_mutex);
    }

    const float margin = (res.second_llr > -1e8f) ? (res.best_llr - res.second_llr) : 0.0f;
    /* best= is the closest command even when rejected, so live misses can be diagnosed */
    ESP_LOGI(kTag, "[ctc] frames=%d transcript='%s' match='%s' best='%s' conf=%.2f llr=%.2f margin=%.2f latency=%lums",
             utt_frames,
             res.greedy_transcript.c_str(),
             res.matched ? res.matched_phrase.c_str() : "-",
             res.matched_phrase.empty() ? "-" : res.matched_phrase.c_str(),
             res.confidence,
             res.best_llr,
             margin,
             static_cast<unsigned long>(latency_ms));

    if (res.matched) {
        const uint32_t t_now = now_ms();
        const bool in_cooldown =
            (res.command_id == last_cmd_id) && ((t_now - last_cmd_ms) < ctx->cfg.cooldown_ms);
        if (!in_cooldown) {
            last_cmd_ms = t_now;
            last_cmd_id = res.command_id;
            if (ctx->cfg.event_cb) {
                esp_tr_vr_event_t ev = {};
                ev.type = ESP_TR_VR_EVENT_COMMAND;
                ev.command_id = res.command_id;
                ev.label = res.matched_phrase.c_str();
                ev.transcript = res.greedy_transcript.c_str();
                ev.confidence = res.confidence;
                ev.infer_time_ms = latency_ms;
                ctx->cfg.event_cb(&ev, ctx->cfg.user_ctx);
            }
        }
        return true;
    }
    return false;
}

static void inference_worker_task(void *arg) {
    auto *ctx = static_cast<esp_tr_vr_ctx *>(arg);
    int16_t frame[kFrameHopSamples];
    std::vector<float> window_buf(
        static_cast<size_t>(ctx->fbank->num_frames() * tr_vr::FbankExtractor::kNumMels));
    std::vector<float> logits;

    bool vad_was_active = false;
    bool in_utterance = false;
    int utt_frames = 0;
    int frames_since_ctc = 0;
    uint32_t frame_counter = 0;
    uint32_t ctc_rearm_after_ms = 0;
    uint32_t last_cmd_ms = 0;
    int last_cmd_id = -1;

    while (ctx->running) {
        if (ctx->reset_requested) {
            ctx->fbank->reset();
            ctx->vad->reset();
            xStreamBufferReset(ctx->pcm_stream);
            vad_was_active = false;
            in_utterance = false;
            utt_frames = 0;
            frames_since_ctc = 0;
            frame_counter = 0;
            ctc_rearm_after_ms = 0;
            last_cmd_ms = 0;
            last_cmd_id = -1;
            ctx->reset_requested = false;
        }

        const size_t rx_bytes = xStreamBufferReceive(
            ctx->pcm_stream, frame, sizeof(frame), pdMS_TO_TICKS(50));
        if (rx_bytes < sizeof(frame)) {
            continue;
        }

        if (frame_counter < kStartupSettleFrames) {
            ctx->fbank->push_pcm(frame, kFrameHopSamples);
            ++frame_counter;
            if (frame_counter == kStartupSettleFrames) {
                ctx->vad->reset();
            }
            continue;
        }

        const bool vad_active = ctx->vad->process_frame(frame, kFrameHopSamples);
        ++frame_counter;
        if ((frame_counter % 200U) == 0U) {
            ESP_LOGI(kTag, "[mic] rms=%.1f floor=%.1f vad=%d frames=%zu",
                     ctx->vad->last_rms(),
                     ctx->vad->noise_floor(),
                     vad_active ? 1 : 0,
                     ctx->fbank->frames_collected());
        }

        if (vad_active && !vad_was_active) {
            if (ctx->cfg.event_cb) {
                esp_tr_vr_event_t ev = {};
                ev.type = ESP_TR_VR_EVENT_VAD_START;
                ctx->cfg.event_cb(&ev, ctx->cfg.user_ctx);
            }
        } else if (!vad_active && vad_was_active) {
            if (ctx->cfg.event_cb) {
                esp_tr_vr_event_t ev = {};
                ev.type = ESP_TR_VR_EVENT_VAD_STOP;
                ctx->cfg.event_cb(&ev, ctx->cfg.user_ctx);
            }
        }

        const int new_frames = ctx->fbank->push_pcm(frame, kFrameHopSamples);

        if (!in_utterance && vad_active && now_ms() >= ctc_rearm_after_ms) {
            in_utterance = true;
            utt_frames = kCtcPreRollFrames;
            frames_since_ctc = 0;
        }
        if (in_utterance) {
            const int max_frames = ctx->fbank->num_frames();
            utt_frames = std::min(utt_frames + new_frames, max_frames);
            frames_since_ctc += new_frames;
            const bool ended_by_vad = (!vad_active && vad_was_active);
            if (ended_by_vad) {
                if (utt_frames >= kCtcMinUtteranceFrames && frames_since_ctc >= 10) {
                    run_ctc_utterance(
                        ctx, utt_frames, window_buf, logits, last_cmd_ms, last_cmd_id);
                }
                in_utterance = false;
                utt_frames = 0;
                frames_since_ctc = 0;
            } else if (utt_frames >= kCtcSlideStartFrames &&
                       frames_since_ctc >= kCtcSlideStepFrames) {
                frames_since_ctc = 0;
                const bool matched = run_ctc_utterance(
                    ctx, utt_frames, window_buf, logits, last_cmd_ms, last_cmd_id);
                if (matched) {
                    in_utterance = false;
                    utt_frames = 0;
                    ctc_rearm_after_ms = now_ms() + 600U;
                }
            }
        }
        vad_was_active = vad_active;
    }

    ctx->infer_task = nullptr;
    vTaskDelete(nullptr);
}

extern "C" {

esp_err_t esp_tr_vr_init(const esp_tr_vr_config_t *config, esp_tr_vr_handle_t *out_handle) {
    if (!config || !out_handle) {
        return ESP_ERR_INVALID_ARG;
    }
    auto *ctx = new (std::nothrow) esp_tr_vr_ctx();
    if (!ctx) {
        return ESP_ERR_NO_MEM;
    }

    ctx->cfg = *config;
    ctx->vad = std::make_unique<tr_vr::EnergyVad>(
        config->vad_rms_threshold, kCtcHangoverFrames, kCtcOnsetFrames);

    ctx->fbank = std::make_unique<tr_vr::FbankExtractor>(tr_vr::CtcEngine::kInputFrames);
    ctx->ctc_engine = std::make_unique<tr_vr::CtcEngine>();
    ctx->ctc_decoder = std::make_unique<tr_vr::CtcCommandDecoder>();
    ctx->decoder_mutex = xSemaphoreCreateMutex();
    if (!ctx->decoder_mutex) {
        delete ctx;
        return ESP_ERR_NO_MEM;
    }

    bool model_ok = false;
    if (config->model_data) {
        model_ok = ctx->ctc_engine->load_from_rodata(config->model_data, tr_vr::kVocabSize);
    } else if (config->model_partition) {
        model_ok = ctx->ctc_engine->load_from_partition(config->model_partition, tr_vr::kVocabSize);
    }
    if (!model_ok) {
        ESP_LOGE(kTag, "Failed to load CTC .espdl model");
        vSemaphoreDelete(ctx->decoder_mutex);
        delete ctx;
        return ESP_FAIL;
    }

    if (config->i2s.enabled) {
        ctx->mic = std::make_unique<tr_vr::I2sMic>();
        esp_err_t i2s_err = ctx->mic->init(config->i2s);
        if (i2s_err != ESP_OK) {
            if (ctx->decoder_mutex) {
                vSemaphoreDelete(ctx->decoder_mutex);
            }
            delete ctx;
            return i2s_err;
        }
    }

    ctx->pcm_stream = xStreamBufferCreate(kStreamBufBytes, kFrameHopSamples * sizeof(int16_t));
    if (!ctx->pcm_stream) {
        if (ctx->decoder_mutex) {
            vSemaphoreDelete(ctx->decoder_mutex);
        }
        delete ctx;
        return ESP_ERR_NO_MEM;
    }

    *out_handle = ctx;
    ESP_LOGI(kTag, "Initialized esp_tr_vr (conf=%.2f)",
             config->confidence_threshold);
    return ESP_OK;
}

esp_err_t esp_tr_vr_start(esp_tr_vr_handle_t handle) {
    if (!handle) {
        return ESP_ERR_INVALID_ARG;
    }
    if (handle->running) {
        return ESP_OK;
    }

    if (handle->mic) {
        esp_err_t err = handle->mic->start();
        if (err != ESP_OK) {
            return err;
        }
    }

    handle->running = true;

    BaseType_t ok_infer = xTaskCreatePinnedToCore(
        inference_worker_task,
        "tr_vr_infer",
        kInferStackBytes,
        handle,
        5,
        &handle->infer_task,
        handle->cfg.infer_task_core);

    if (ok_infer != pdPASS) {
        handle->running = false;
        if (handle->mic) {
            handle->mic->stop();
        }
        return ESP_ERR_NO_MEM;
    }

    if (handle->mic) {
        BaseType_t ok_audio = xTaskCreatePinnedToCore(
            audio_capture_task,
            "tr_vr_audio",
            4096,
            handle,
            6,
            &handle->audio_task,
            handle->cfg.audio_task_core);
        if (ok_audio != pdPASS) {
            esp_tr_vr_stop(handle);
            return ESP_ERR_NO_MEM;
        }
    }

    return ESP_OK;
}

esp_err_t esp_tr_vr_stop(esp_tr_vr_handle_t handle) {
    if (!handle) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!handle->running) {
        return ESP_OK;
    }

    handle->running = false;
    while (handle->audio_task != nullptr || handle->infer_task != nullptr) {
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    if (handle->mic) {
        handle->mic->stop();
    }
    return ESP_OK;
}

esp_err_t esp_tr_vr_feed_pcm(esp_tr_vr_handle_t handle, const int16_t *pcm, size_t num_samples) {
    if (!handle || !pcm || num_samples == 0) {
        return ESP_ERR_INVALID_ARG;
    }
    if (!handle->pcm_stream) {
        return ESP_ERR_INVALID_STATE;
    }

    const size_t bytes = num_samples * sizeof(int16_t);
    const size_t sent = xStreamBufferSend(handle->pcm_stream, pcm, bytes, pdMS_TO_TICKS(20));
    return (sent == bytes) ? ESP_OK : ESP_ERR_TIMEOUT;
}

esp_err_t esp_tr_vr_reset(esp_tr_vr_handle_t handle) {
    if (!handle) {
        return ESP_ERR_INVALID_ARG;
    }
    handle->reset_requested = true;
    return ESP_OK;
}

esp_err_t esp_tr_vr_deinit(esp_tr_vr_handle_t handle) {
    if (!handle) {
        return ESP_ERR_INVALID_ARG;
    }
    esp_tr_vr_stop(handle);
    if (handle->mic) {
        handle->mic->deinit();
    }
    if (handle->pcm_stream) {
        vStreamBufferDelete(handle->pcm_stream);
        handle->pcm_stream = nullptr;
    }
    if (handle->decoder_mutex) {
        vSemaphoreDelete(handle->decoder_mutex);
        handle->decoder_mutex = nullptr;
    }
    delete handle;
    return ESP_OK;
}

esp_err_t esp_tr_vr_add_command(esp_tr_vr_handle_t handle, int command_id, const char *utf8_phrase) {
    if (!handle || !utf8_phrase || !handle->ctc_decoder || !handle->decoder_mutex) {
        return ESP_ERR_INVALID_ARG;
    }
    if (xSemaphoreTake(handle->decoder_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }
    const bool ok = handle->ctc_decoder->add_command(command_id, utf8_phrase);
    xSemaphoreGive(handle->decoder_mutex);
    return ok ? ESP_OK : ESP_ERR_INVALID_ARG;
}

esp_err_t esp_tr_vr_remove_command(esp_tr_vr_handle_t handle, int command_id) {
    if (!handle || !handle->ctc_decoder || !handle->decoder_mutex) {
        return ESP_ERR_INVALID_ARG;
    }
    if (xSemaphoreTake(handle->decoder_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }
    handle->ctc_decoder->remove_command(command_id);
    xSemaphoreGive(handle->decoder_mutex);
    return ESP_OK;
}

esp_err_t esp_tr_vr_clear_commands(esp_tr_vr_handle_t handle) {
    if (!handle || !handle->ctc_decoder || !handle->decoder_mutex) {
        return ESP_ERR_INVALID_ARG;
    }
    if (xSemaphoreTake(handle->decoder_mutex, pdMS_TO_TICKS(100)) != pdTRUE) {
        return ESP_ERR_TIMEOUT;
    }
    handle->ctc_decoder->clear_commands();
    xSemaphoreGive(handle->decoder_mutex);
    return ESP_OK;
}

esp_err_t esp_tr_vr_selftest_pcm(esp_tr_vr_handle_t handle, const int16_t *pcm, size_t num_samples) {
    if (!handle || !pcm || num_samples == 0 || !handle->ctc_engine || !handle->ctc_decoder) {
        return ESP_ERR_INVALID_ARG;
    }
    if (handle->running) {
        return ESP_ERR_INVALID_STATE;
    }

    /* Heap-allocated: FbankExtractor holds ~41 KB of mel weights, too large for app_main's stack */
    auto fb_ptr = std::make_unique<tr_vr::FbankExtractor>(tr_vr::CtcEngine::kInputFrames);
    tr_vr::FbankExtractor &fb = *fb_ptr;
    fb.push_pcm(pcm, num_samples);
    const int used = static_cast<int>(std::min<size_t>(fb.frames_collected(),
                                                       static_cast<size_t>(fb.num_frames())));
    std::vector<float> feat(static_cast<size_t>(fb.num_frames() * tr_vr::FbankExtractor::kNumMels));

    /* Feature checksum isolates the esp-dsp FFT / Fbank path from the ESP-DL model */
    fb.get_normalized_utterance(used, feat.data());
    double f_sum = 0.0, f_abs = 0.0, f_w = 0.0;
    for (size_t i = 0; i < feat.size(); ++i) {
        f_sum += feat[i];
        f_abs += std::fabs(feat[i]);
        f_w += feat[i] * static_cast<double>((i % 97) + 1);
    }
    ESP_LOGI(kTag, "[selftest] samples=%u frames=%d feat sum=%.4f abs=%.4f w=%.4f f[0..3]=%.4f %.4f %.4f %.4f f[2000]=%.4f",
             static_cast<unsigned>(num_samples), used, f_sum, f_abs, f_w,
             feat[0], feat[1], feat[2], feat[3], feat[2000]);

    std::vector<float> logits;
    int out_frames = 0;
    const int64_t t0 = esp_timer_get_time();
    if (!handle->ctc_engine->infer(feat.data(), logits, out_frames) || out_frames <= 0) {
        return ESP_FAIL;
    }
    const uint32_t latency_ms = static_cast<uint32_t>((esp_timer_get_time() - t0) / 1000LL);

    /* Per-step argmax ids (blank = '.') and logit checksum vs the FP32 PC reference */
    const int v = tr_vr::kVocabSize;
    std::string argmax_str;
    double l_sum = 0.0, l_abs = 0.0;
    for (int t = 0; t < out_frames; ++t) {
        const float *row = logits.data() + t * v;
        int best = 0;
        for (int c = 0; c < v; ++c) {
            l_sum += row[c];
            l_abs += std::fabs(row[c]);
            if (row[c] > row[best]) {
                best = c;
            }
        }
        char buf[12];
        if (best == 0) {
            argmax_str += ". ";
        } else {
            snprintf(buf, sizeof(buf), "%d ", best);
            argmax_str += buf;
        }
    }
    ESP_LOGI(kTag, "[selftest] logits sum=%.3f abs=%.3f argmax=%s", l_sum, l_abs, argmax_str.c_str());

    const tr_vr::CtcDecodeResult res = handle->ctc_decoder->decode(
        logits.data(), out_frames, v, handle->cfg.confidence_threshold, handle->cfg.llr_margin);
    ESP_LOGI(kTag, "[selftest] transcript='%s' match='%s' best='%s' conf=%.2f latency=%lums",
             res.greedy_transcript.c_str(),
             res.matched ? res.matched_phrase.c_str() : "-",
             res.matched_phrase.empty() ? "-" : res.matched_phrase.c_str(),
             res.confidence,
             static_cast<unsigned long>(latency_ms));
    return ESP_OK;
}

} /* extern "C" */

#else

extern "C" {
esp_err_t esp_tr_vr_init(const esp_tr_vr_config_t *, esp_tr_vr_handle_t *) { return ESP_FAIL; }
esp_err_t esp_tr_vr_start(esp_tr_vr_handle_t) { return ESP_FAIL; }
esp_err_t esp_tr_vr_stop(esp_tr_vr_handle_t) { return ESP_OK; }
esp_err_t esp_tr_vr_feed_pcm(esp_tr_vr_handle_t, const int16_t *, size_t) { return ESP_FAIL; }
esp_err_t esp_tr_vr_reset(esp_tr_vr_handle_t) { return ESP_OK; }
esp_err_t esp_tr_vr_deinit(esp_tr_vr_handle_t) { return ESP_OK; }
esp_err_t esp_tr_vr_add_command(esp_tr_vr_handle_t, int, const char *) { return ESP_FAIL; }
esp_err_t esp_tr_vr_remove_command(esp_tr_vr_handle_t, int) { return ESP_FAIL; }
esp_err_t esp_tr_vr_clear_commands(esp_tr_vr_handle_t) { return ESP_FAIL; }
esp_err_t esp_tr_vr_selftest_pcm(esp_tr_vr_handle_t, const int16_t *, size_t) { return ESP_FAIL; }
}

#endif /* ESP_PLATFORM */
