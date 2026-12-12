#include "tr_vr_vad.hpp"

#include <algorithm>
#include <cmath>

namespace tr_vr {

EnergyVad::EnergyVad(float rms_threshold, int hangover_frames, int onset_frames)
    : rms_threshold_(rms_threshold),
      hangover_frames_(hangover_frames),
      onset_frames_(std::max(1, onset_frames)) {
    reset();
}

void EnergyVad::reset() {
    hangover_counter_ = 0;
    onset_counter_ = 0;
    continuous_active_frames_ = 0;
    noise_floor_ = 0.0f;
    floor_initialized_ = false;
    last_rms_ = 0.0f;
}

bool EnergyVad::process_frame(const int16_t *samples, size_t count) {
    if (!samples || count == 0) {
        return hangover_counter_ > 0;
    }

    double sum_sq = 0.0;
    size_t zero_crossings = 0;
    int16_t prev = samples[0];

    for (size_t i = 0; i < count; ++i) {
        const double s = static_cast<double>(samples[i]);
        sum_sq += s * s;
        if (i > 0 && ((prev < 0 && samples[i] >= 0) || (prev >= 0 && samples[i] < 0))) {
            ++zero_crossings;
        }
        prev = samples[i];
    }

    last_rms_ = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count)));
    const float zcr = static_cast<float>(zero_crossings) / static_cast<float>(count);
    const float max_floor = std::max(rms_threshold_ * 12.0f, 2000.0f);

    if (!floor_initialized_) {
        noise_floor_ = std::min(last_rms_, max_floor);
        floor_initialized_ = true;
    }

    const bool currently_active = (hangover_counter_ > 0);
    const float mult = currently_active ? 1.85f : 2.3f;
    const float dynamic_thresh = std::max(rms_threshold_, noise_floor_ * mult);
    const bool speech_band_zcr = (zcr <= 0.45f);
    const bool frame_active = (last_rms_ >= dynamic_thresh) && speech_band_zcr;

    if (frame_active) {
        if (!currently_active) {
            ++onset_counter_;
            if (onset_counter_ < onset_frames_) {
                return false;
            }
        }
        onset_counter_ = onset_frames_;
        ++continuous_active_frames_;
        if (continuous_active_frames_ > 150) {
            const float active_floor_cap = std::min(max_floor, std::max(rms_threshold_ * 2.5f, 1000.0f));
            noise_floor_ = std::min(active_floor_cap, 0.99f * noise_floor_ + 0.01f * std::min(last_rms_, active_floor_cap));
        }
        hangover_counter_ = hangover_frames_;
        return true;
    }

    onset_counter_ = 0;
    /* Asymmetric adaptation keeps startup pops or loud noise from locking out speech */
    if (last_rms_ < noise_floor_) {
        noise_floor_ = 0.85f * noise_floor_ + 0.15f * last_rms_;
    } else {
        noise_floor_ = 0.98f * noise_floor_ + 0.02f * std::min(last_rms_, max_floor);
    }
    noise_floor_ = std::min(noise_floor_, max_floor);

    if (hangover_counter_ > 0) {
        --hangover_counter_;
        ++continuous_active_frames_;
        if (continuous_active_frames_ > 150) {
            const float active_floor_cap = std::min(max_floor, std::max(rms_threshold_ * 2.5f, 1000.0f));
            noise_floor_ = std::min(active_floor_cap, 0.99f * noise_floor_ + 0.01f * std::min(last_rms_, active_floor_cap));
        }
        return true;
    }

    continuous_active_frames_ = 0;
    return false;
}

} /* namespace tr_vr */
