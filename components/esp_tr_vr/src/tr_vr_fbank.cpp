#include "tr_vr_fbank.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef ESP_PLATFORM
#include <cstdint>

#include "esp_dsp.h"
#include "esp_log.h"
#endif

namespace tr_vr {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double hz_to_mel(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

inline double mel_to_hz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

#ifndef ESP_PLATFORM
void portable_radix2_fft(float *data, int n) {
    /* Bit-reversal permutation */
    int j = 0;
    for (int i = 0; i < n; ++i) {
        if (i < j) {
            std::swap(data[2 * i], data[2 * j]);
            std::swap(data[2 * i + 1], data[2 * j + 1]);
        }
        int m = n >> 1;
        while (m >= 1 && j >= m) {
            j -= m;
            m >>= 1;
        }
        j += m;
    }

    /* Cooley-Tukey iterative butterfly */
    for (int len = 2; len <= n; len <<= 1) {
        const double angle = -2.0 * kPi / static_cast<double>(len);
        const float wlen_re = static_cast<float>(std::cos(angle));
        const float wlen_im = static_cast<float>(std::sin(angle));

        for (int i = 0; i < n; i += len) {
            float w_re = 1.0f;
            float w_im = 0.0f;
            const int half = len >> 1;
            for (int k = 0; k < half; ++k) {
                const int idx1 = 2 * (i + k);
                const int idx2 = 2 * (i + k + half);

                const float u_re = data[idx1];
                const float u_im = data[idx1 + 1];
                const float v_re = data[idx2] * w_re - data[idx2 + 1] * w_im;
                const float v_im = data[idx2] * w_im + data[idx2 + 1] * w_re;

                data[idx1] = u_re + v_re;
                data[idx1 + 1] = u_im + v_im;
                data[idx2] = u_re - v_re;
                data[idx2 + 1] = u_im - v_im;

                const float next_w_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_w_re;
            }
        }
    }
}
#endif /* !ESP_PLATFORM */

} /* namespace */

FbankExtractor::FbankExtractor(int num_frames)
    : num_frames_(std::max(1, num_frames)),
      mel_ring_(static_cast<size_t>(std::max(1, num_frames)) * kNumMels, 0.0f) {
#ifdef ESP_PLATFORM
    /* The ESP32-S3 (aes3) dsps_fft2r_fc32 silently returns wrong spectra on a buffer that is not
     * 16-byte aligned: the log-mel features then drift from training and "kırmızı" decodes as
     * "krimue". alignas(16) on fft_buf_ guarantees it as long as the object itself is aligned. */
    if ((reinterpret_cast<uintptr_t>(fft_buf_) & 0xF) != 0) {
        ESP_LOGE("tr_vr_fbank", "fft_buf_ is not 16-byte aligned (%p): FFT results will be wrong",
                 static_cast<void *>(fft_buf_));
    }
#endif
    init_tables();
    reset();
}

void FbankExtractor::init_tables() {
#ifdef ESP_PLATFORM
    static bool s_fft_inited = false;
    if (!s_fft_inited) {
        dsps_fft2r_init_fc32(nullptr, kFftSize);
        s_fft_inited = true;
    }
#endif

    for (int n = 0; n < kFrameLength; ++n) {
        const double phase = (2.0 * kPi * static_cast<double>(n)) /
                             static_cast<double>(kFrameLength - 1);
        hann_window_[n] = static_cast<float>(0.5 - 0.5 * std::cos(phase));
    }

    const double mel_min = hz_to_mel(static_cast<double>(kFmin));
    const double mel_max = hz_to_mel(static_cast<double>(kFmax));
    double mel_hz_points[kNumMels + 2];
    for (int i = 0; i < kNumMels + 2; ++i) {
        const double frac = static_cast<double>(i) / static_cast<double>(kNumMels + 1);
        mel_hz_points[i] = mel_to_hz(mel_min + frac * (mel_max - mel_min));
    }

    const double bin_hz_step = static_cast<double>(kSampleRate) / static_cast<double>(kFftSize);
    for (int m = 0; m < kNumMels; ++m) {
        const double f_left = mel_hz_points[m];
        const double f_center = mel_hz_points[m + 1];
        const double f_right = mel_hz_points[m + 2];

        for (int k = 0; k < kNumBins; ++k) {
            const double f = static_cast<double>(k) * bin_hz_step;
            double w = 0.0;
            if (f > f_left && f <= f_center) {
                w = (f - f_left) / (f_center - f_left);
            } else if (f > f_center && f < f_right) {
                w = (f_right - f) / (f_right - f_center);
            }
            mel_weights_[m][k] = static_cast<float>(w);
        }
    }
}

void FbankExtractor::reset() {
    std::memset(sample_buf_, 0, sizeof(sample_buf_));
    std::fill(mel_ring_.begin(), mel_ring_.end(), 0.0f);
    std::memset(fft_buf_, 0, sizeof(fft_buf_));
    buffered_samples_ = 0;
    ring_head_ = 0;
    frames_collected_ = 0;
}

void FbankExtractor::run_fft_512(float *complex_interleaved_1024) {
#ifdef ESP_PLATFORM
    dsps_fft2r_fc32(complex_interleaved_1024, kFftSize);
    dsps_bit_rev_fc32(complex_interleaved_1024, kFftSize);
#else
    portable_radix2_fft(complex_interleaved_1024, kFftSize);
#endif
}

void FbankExtractor::compute_frame(const int16_t *frame_400, float *out_mel_40) {
    float x_prev = static_cast<float>(frame_400[0]) / 32768.0f;
    fft_buf_[0] = x_prev * hann_window_[0];
    fft_buf_[1] = 0.0f;

    for (int n = 1; n < kFrameLength; ++n) {
        const float x_curr = static_cast<float>(frame_400[n]) / 32768.0f;
        const float pre_emph = x_curr - kPreEmphasis * x_prev;
        x_prev = x_curr;
        fft_buf_[2 * n] = pre_emph * hann_window_[n];
        fft_buf_[2 * n + 1] = 0.0f;
    }

    for (int n = kFrameLength; n < kFftSize; ++n) {
        fft_buf_[2 * n] = 0.0f;
        fft_buf_[2 * n + 1] = 0.0f;
    }

    run_fft_512(fft_buf_);

    float power[kNumBins];
    for (int k = 0; k < kNumBins; ++k) {
        const float re = fft_buf_[2 * k];
        const float im = fft_buf_[2 * k + 1];
        power[k] = re * re + im * im;
    }

    for (int m = 0; m < kNumMels; ++m) {
        float energy = 0.0f;
        const float *weights = mel_weights_[m];
        for (int k = 0; k < kNumBins; ++k) {
            energy += power[k] * weights[k];
        }
        out_mel_40[m] = std::log(std::max(energy, 1e-10f));
    }
}

int FbankExtractor::push_pcm(const int16_t *pcm, size_t num_samples) {
    if (!pcm || num_samples == 0) {
        return 0;
    }

    int new_frames = 0;
    size_t offset = 0;

    while (offset < num_samples) {
        const size_t space = static_cast<size_t>(kFrameLength) - buffered_samples_;
        const size_t to_copy = std::min(space, num_samples - offset);
        std::memcpy(sample_buf_ + buffered_samples_, pcm + offset, to_copy * sizeof(int16_t));
        buffered_samples_ += to_copy;
        offset += to_copy;

        if (buffered_samples_ == static_cast<size_t>(kFrameLength)) {
            float *dst_row = mel_ring_.data() + ring_head_ * kNumMels;
            compute_frame(sample_buf_, dst_row);
            ring_head_ = (ring_head_ + 1) % static_cast<size_t>(num_frames_);
            ++frames_collected_;
            ++new_frames;

            constexpr size_t kOverlap = static_cast<size_t>(kFrameLength - kFrameShift);
            std::memmove(sample_buf_, sample_buf_ + kFrameShift, kOverlap * sizeof(int16_t));
            buffered_samples_ = kOverlap;
        }
    }

    return new_frames;
}

void FbankExtractor::apply_cmvn(float *buf, int total_elems) const {
    if (total_elems <= 0) {
        return;
    }
    double sum = 0.0;
    for (int i = 0; i < total_elems; ++i) {
        sum += static_cast<double>(buf[i]);
    }
    const double mean = sum / static_cast<double>(total_elems);
    double var_sum = 0.0;
    for (int i = 0; i < total_elems; ++i) {
        const double diff = static_cast<double>(buf[i]) - mean;
        var_sum += diff * diff;
    }
    const float std_dev = static_cast<float>(std::sqrt(var_sum / static_cast<double>(total_elems) + 1e-5));
    const float inv_std = 1.0f / std_dev;
    const float mean_f = static_cast<float>(mean);

    for (int i = 0; i < total_elems; ++i) {
        buf[i] = (buf[i] - mean_f) * inv_std;
    }
}

void FbankExtractor::get_normalized_utterance(int active_frames, float *out_buf) const {
    const int total = num_frames_ * kNumMels;
    const int avail = static_cast<int>(
        std::min<size_t>(frames_collected_, static_cast<size_t>(num_frames_)));
    const int used = std::max(0, std::min(active_frames, avail));

    if (used == 0) {
        std::fill(out_buf, out_buf + total, 0.0f);
        return;
    }

    const size_t n_f = static_cast<size_t>(num_frames_);
    const size_t oldest = (ring_head_ + n_f - static_cast<size_t>(used)) % n_f;
    for (int t = 0; t < used; ++t) {
        const size_t src_row = (oldest + static_cast<size_t>(t)) % n_f;
        const float *src = mel_ring_.data() + src_row * kNumMels;
        std::memcpy(out_buf + t * kNumMels, src, kNumMels * sizeof(float));
    }

    if (used < num_frames_) {
        float pad_frame[kNumMels];
        const int tail_count = std::min(used, 6);
        std::fill(pad_frame, pad_frame + kNumMels, 0.0f);
        for (int k = used - tail_count; k < used; ++k) {
            const float *src = out_buf + k * kNumMels;
            for (int m = 0; m < kNumMels; ++m) {
                pad_frame[m] += src[m] / static_cast<float>(tail_count);
            }
        }
        for (int t = used; t < num_frames_; ++t) {
            std::memcpy(out_buf + t * kNumMels, pad_frame, kNumMels * sizeof(float));
        }
    }

    apply_cmvn(out_buf, total);
}

} /* namespace tr_vr */
