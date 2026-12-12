#ifndef TR_VR_FBANK_HPP
#define TR_VR_FBANK_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace tr_vr {

class FbankExtractor {
public:
    static constexpr int kSampleRate = 16000;
    static constexpr int kFrameLength = 400;
    static constexpr int kFrameShift = 160;
    static constexpr int kFftSize = 512;
    static constexpr int kNumBins = kFftSize / 2 + 1; /* 257 */
    static constexpr int kNumMels = 40;
    static constexpr int kNumFrames = 240;
    static constexpr float kFmin = 80.0f;
    static constexpr float kFmax = 7600.0f;
    static constexpr float kPreEmphasis = 0.97f;

    explicit FbankExtractor(int num_frames = kNumFrames);

    void reset();

    /**
     * Compute 40 log-mel filterbank energies for a single 400-sample frame.
     */
    void compute_frame(const int16_t *frame_400, float *out_mel_40);

    /**
     * Push arbitrary number of 16 kHz mono int16 PCM samples into the sliding window.
     * Returns the number of new 10 ms frames computed.
     */
    int push_pcm(const int16_t *pcm, size_t num_samples);

    int num_frames() const { return num_frames_; }
    int required_samples() const {
        return num_frames_ * kFrameShift + (kFrameLength - kFrameShift);
    }

    /**
     * True once at least num_frames_ frames have been collected.
     */
    bool is_ready() const { return frames_collected_ >= static_cast<size_t>(num_frames_); }

    size_t frames_collected() const { return frames_collected_; }

    /**
     * Extract the most recent min(active_frames, num_frames_) frames to [0..used-1],
     * pad [used..num_frames_-1] with trailing quiet-floor estimate, and apply CMVN.
     */
    void get_normalized_utterance(int active_frames, float *out_buf) const;

private:
    void init_tables();
    void run_fft_512(float *complex_interleaved_1024);
    void apply_cmvn(float *buf, int total_elems) const;

    int num_frames_;
    float hann_window_[kFrameLength];
    float mel_weights_[kNumMels][kNumBins];
    alignas(16) float fft_buf_[kFftSize * 2]; /* esp-dsp aes3 SIMD FFT needs 16-byte alignment */

    int16_t sample_buf_[kFrameLength];
    size_t buffered_samples_ = 0;

    std::vector<float> mel_ring_;
    size_t ring_head_ = 0;
    size_t frames_collected_ = 0;
};

} /* namespace tr_vr */

#endif /* TR_VR_FBANK_HPP */
