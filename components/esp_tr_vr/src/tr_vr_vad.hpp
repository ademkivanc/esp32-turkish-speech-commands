#ifndef TR_VR_VAD_HPP
#define TR_VR_VAD_HPP

#include <cstddef>
#include <cstdint>

namespace tr_vr {

class EnergyVad {
public:
    explicit EnergyVad(float rms_threshold = 250.0f,
                       int hangover_frames = 25,
                       int onset_frames = 1);

    void reset();
    void set_threshold(float rms_threshold) { rms_threshold_ = rms_threshold; }

    /**
     * Process one audio frame (typically 160 samples = 10 ms at 16 kHz).
     * Returns true if voice activity is active (or inside hangover window).
     */
    bool process_frame(const int16_t *samples, size_t count);

    float last_rms() const { return last_rms_; }
    float noise_floor() const { return noise_floor_; }

private:
    float rms_threshold_;
    int hangover_frames_;
    int hangover_counter_ = 0;
    int onset_frames_ = 1;
    int onset_counter_ = 0;
    int continuous_active_frames_ = 0;
    float noise_floor_ = 0.0f;
    bool floor_initialized_ = false;
    float last_rms_ = 0.0f;
};

} /* namespace tr_vr */

#endif /* TR_VR_VAD_HPP */
