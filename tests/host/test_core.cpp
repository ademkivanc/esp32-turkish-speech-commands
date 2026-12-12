#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "esp_tr_vr.h"
#include "tr_vr_ctc_decoder.hpp"
#include "tr_vr_fbank.hpp"
#include "tr_vr_normalizer.hpp"
#include "tr_vr_vad.hpp"
#include "tr_vr_vocab.hpp"

namespace {

template <typename T>
std::vector<T> load_binary(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "Failed to open binary file: %s\n", path.c_str());
        std::abort();
    }
    const std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<T> buf(static_cast<size_t>(size) / sizeof(T));
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), size)) {
        std::fprintf(stderr, "Failed to read binary file: %s\n", path.c_str());
        std::abort();
    }
    return buf;
}

void verify_fbank_parity_for_frames(int num_frames,
                                    const std::string &pcm_path,
                                    const std::string &expected_path) {
    const std::vector<int16_t> pcm = load_binary<int16_t>(pcm_path);
    const std::vector<float> expected = load_binary<float>(expected_path);

    tr_vr::FbankExtractor fbank(num_frames);
    assert(pcm.size() == static_cast<size_t>(fbank.required_samples()));
    assert(expected.size() == static_cast<size_t>(num_frames * tr_vr::FbankExtractor::kNumMels));

    size_t offset = 0;
    const size_t first_chunk = 333;
    fbank.push_pcm(pcm.data(), first_chunk);
    offset += first_chunk;

    while (offset < pcm.size()) {
        const size_t chunk = std::min<size_t>(160, pcm.size() - offset);
        fbank.push_pcm(pcm.data() + offset, chunk);
        offset += chunk;
    }

    assert(fbank.is_ready());
    assert(fbank.frames_collected() == static_cast<size_t>(num_frames));

    std::vector<float> actual(expected.size(), 0.0f);
    fbank.get_normalized_utterance(num_frames, actual.data());

    double max_abs_diff = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = static_cast<double>(actual[i]);
        const double b = static_cast<double>(expected[i]);
        max_abs_diff = std::max(max_abs_diff, std::abs(a - b));
        dot += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }

    const double cosine_sim = dot / (std::sqrt(norm_a) * std::sqrt(norm_b));
    std::printf("[Fbank-%d Parity] max_abs_diff = %.6e, cosine_similarity = %.8f\n",
                num_frames, max_abs_diff, cosine_sim);

    assert(max_abs_diff < 1e-4);
    assert(cosine_sim > 0.9999);
}

void test_vad() {
    tr_vr::EnergyVad vad(250.0f, 25);

    std::vector<int16_t> quiet(160, 0);
    for (int i = 0; i < 160; ++i) {
        quiet[static_cast<size_t>(i)] = static_cast<int16_t>((i % 2 == 0) ? 15 : -15);
    }
    for (int f = 0; f < 5; ++f) {
        assert(!vad.process_frame(quiet.data(), quiet.size()));
    }

    std::vector<int16_t> speech(160, 0);
    for (int i = 0; i < 160; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        speech[static_cast<size_t>(i)] =
            static_cast<int16_t>(3500.0 * std::sin(2.0 * 3.1415926535 * 440.0 * t));
    }
    assert(vad.process_frame(speech.data(), speech.size()));

    for (int f = 0; f < 25; ++f) {
        assert(vad.process_frame(quiet.data(), quiet.size()));
    }
    assert(!vad.process_frame(quiet.data(), quiet.size()));

    /* Noisy-room self-healing: jump from quiet floor (~100 RMS) to steady ~707 RMS ambient noise */
    tr_vr::EnergyVad noisy_vad(120.0f, 30);
    std::vector<int16_t> quiet_room(160, 0);
    std::vector<int16_t> ambient_noise(160, 0);
    std::vector<int16_t> loud_speech(160, 0);
    for (int i = 0; i < 160; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        quiet_room[static_cast<size_t>(i)] =
            static_cast<int16_t>(140.0 * std::sin(2.0 * 3.1415926535 * 300.0 * t));
        ambient_noise[static_cast<size_t>(i)] =
            static_cast<int16_t>(1000.0 * std::sin(2.0 * 3.1415926535 * 300.0 * t));
        loud_speech[static_cast<size_t>(i)] =
            static_cast<int16_t>(3535.0 * std::sin(2.0 * 3.1415926535 * 440.0 * t));
    }
    for (int f = 0; f < 10; ++f) {
        assert(!noisy_vad.process_frame(quiet_room.data(), quiet_room.size()));
    }
    assert(noisy_vad.process_frame(ambient_noise.data(), ambient_noise.size()));
    for (int f = 0; f < 350; ++f) {
        noisy_vad.process_frame(ambient_noise.data(), ambient_noise.size());
    }
    assert(!noisy_vad.process_frame(ambient_noise.data(), ambient_noise.size()));
    assert(noisy_vad.process_frame(loud_speech.data(), loud_speech.size()));

    /* 3-frame onset debounce ignores 1-2 frame clicks and triggers on 3rd consecutive frame */
    tr_vr::EnergyVad debounced_vad(120.0f, 30, 3);
    for (int f = 0; f < 10; ++f) {
        assert(!debounced_vad.process_frame(quiet_room.data(), quiet_room.size()));
    }
    assert(!debounced_vad.process_frame(loud_speech.data(), loud_speech.size()));
    assert(!debounced_vad.process_frame(loud_speech.data(), loud_speech.size()));
    assert(debounced_vad.process_frame(loud_speech.data(), loud_speech.size()));

    /* Intermittent room bumps (alternating 500 RMS and 250 RMS) must not lock VAD=1 forever */
    tr_vr::EnergyVad inter_vad(120.0f, 25, 3);
    std::vector<int16_t> base_room(160, 0);
    std::vector<int16_t> bump_room(160, 0);
    for (int i = 0; i < 160; ++i) {
        const double t = static_cast<double>(i) / 16000.0;
        base_room[static_cast<size_t>(i)] =
            static_cast<int16_t>(353.0 * std::sin(2.0 * 3.1415926535 * 300.0 * t));
        bump_room[static_cast<size_t>(i)] =
            static_cast<int16_t>(707.0 * std::sin(2.0 * 3.1415926535 * 300.0 * t));
    }
    for (int f = 0; f < 10; ++f) {
        inter_vad.process_frame(base_room.data(), base_room.size());
    }
    for (int f = 0; f < 350; ++f) {
        const auto &frm = ((f / 5) % 2 == 0) ? bump_room : base_room;
        inter_vad.process_frame(frm.data(), frm.size());
    }
    assert(!inter_vad.process_frame(bump_room.data(), bump_room.size()));
    inter_vad.process_frame(loud_speech.data(), loud_speech.size());
    inter_vad.process_frame(loud_speech.data(), loud_speech.size());
    assert(inter_vad.process_frame(loud_speech.data(), loud_speech.size()));

    std::printf("[VAD] Passed quiet/speech/hangover + noisy-room + intermittent + debounce assertions\n");
}

void test_normalizer_and_vocab(const std::string &vocab_expected_path) {
    assert(tr_vr::normalize_turkish_utf8("IŞIĞI AÇ!") == "ışığı aç");
    assert(tr_vr::normalize_turkish_utf8("İSTANBUL'DAN SESİ KIS?") == "istanbuldan sesi kıs");
    assert(tr_vr::normalize_turkish_utf8("KIRMIZI, YEŞİL, MAVİ, SARI") == "kırmızı yeşil mavi sarı");
    assert(tr_vr::normalize_turkish_utf8("  ĞÜÇÖŞİI   BAŞLAT!! ") == "ğüçöşiı başlat");

    /* Number-to-words checks */
    assert(tr_vr::turkish_int_to_words(0) == "sıfır");
    assert(tr_vr::turkish_int_to_words(24) == "yirmi dört");
    assert(tr_vr::turkish_int_to_words(100) == "yüz");
    assert(tr_vr::turkish_int_to_words(1000) == "bin");
    assert(tr_vr::turkish_int_to_words(2026) == "iki bin yirmi altı");
    assert(tr_vr::normalize_turkish_utf8("KLİMAYI 24 DERECE YAP!") == "klimayı yirmi dört derece yap");

    const std::vector<int> actual_toks = tr_vr::encode_turkish_text("KLİMAYI 24 DERECE YAP!");
    const std::vector<int> expected_toks = load_binary<int32_t>(vocab_expected_path);
    assert(actual_toks == expected_toks);
    assert(tr_vr::decode_tokens(actual_toks) == "klimayı yirmi dört derece yap");

    std::printf("[Normalizer+Vocab] Passed Turkish UTF-8, numbers, and Python<->C++ token parity\n");
}

std::vector<float> synthesize_ctc_logits_for_text(const std::string &utf8_text, int total_frames = 60) {
    const std::vector<int> toks = tr_vr::encode_turkish_text(utf8_text);
    assert(!toks.empty());
    assert(total_frames >= static_cast<int>(toks.size()) + 4);

    std::vector<float> logits(static_cast<size_t>(total_frames * tr_vr::kVocabSize), -6.0f);
    /* Leading/trailing blanks */
    for (int t = 0; t < total_frames; ++t) {
        logits[static_cast<size_t>(t * tr_vr::kVocabSize + tr_vr::kCtcBlankId)] = 6.0f;
    }

    int t_cursor = 3;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i > 0 && toks[i] == toks[i - 1]) {
            /* Leave 1 blank frame between repeated characters */
            ++t_cursor;
        }
        float *row = logits.data() + t_cursor * tr_vr::kVocabSize;
        row[tr_vr::kCtcBlankId] = -6.0f;
        row[toks[i]] = 7.0f;
        ++t_cursor;
    }
    return logits;
}

void test_ctc_decoder() {
    tr_vr::CtcCommandDecoder decoder;
    assert(decoder.add_command(1, "ışığı aç"));
    assert(decoder.add_command(1, "lambayı aç")); /* alias */
    assert(decoder.add_command(2, "ışığı kapat"));
    assert(decoder.add_command(3, "klimayı 24 derece yap"));
    assert(decoder.command_count() == 4);

    /* Exact match */
    const auto logits_open = synthesize_ctc_logits_for_text("ışığı aç", 60);
    const auto r1 = decoder.decode(logits_open.data(), 60, tr_vr::kVocabSize, 0.55f, 0.12f);
    assert(r1.matched && r1.command_id == 1);
    assert(r1.greedy_transcript == "ışığı aç");
    assert(r1.confidence > 0.90f);

    /* Alias match */
    const auto logits_alias = synthesize_ctc_logits_for_text("lambayı aç", 60);
    const auto r2 = decoder.decode(logits_alias.data(), 60, tr_vr::kVocabSize, 0.55f, 0.12f);
    assert(r2.matched && r2.command_id == 1);
    assert(r2.matched_phrase == "lambayı aç");

    /* Number-normalized match */
    const auto logits_num = synthesize_ctc_logits_for_text("klimayı yirmi dört derece yap", 60);
    const auto r3 = decoder.decode(logits_num.data(), 60, tr_vr::kVocabSize, 0.55f, 0.12f);
    assert(r3.matched && r3.command_id == 3);

    /* OOV rejection: unrelated Turkish sentence must NOT match any command */
    const auto logits_oov = synthesize_ctc_logits_for_text("bugün hava çok güzel", 60);
    const auto r_oov = decoder.decode(logits_oov.data(), 60, tr_vr::kVocabSize, 0.55f, 0.12f);
    assert(!r_oov.matched);
    assert(r_oov.greedy_transcript == "bugün hava çok güzel");

    /* Runtime removal */
    decoder.remove_command(3);
    assert(decoder.command_count() == 3);
    const auto r_removed = decoder.decode(logits_num.data(), 60, tr_vr::kVocabSize, 0.55f, 0.12f);
    assert(!r_removed.matched);

    /* Short-command false trigger guard: 1-char / unrelated transcripts must NOT match "sarı" */
    assert(decoder.add_command(4, "sarı"));
    const auto logits_1ch = synthesize_ctc_logits_for_text("a", 60);
    const auto r_1ch = decoder.decode(logits_1ch.data(), 60, tr_vr::kVocabSize, 0.40f, 0.22f);
    assert(!r_1ch.matched);

    const auto logits_garbage = synthesize_ctc_logits_for_text("auz daradada", 60);
    const auto r_garbage = decoder.decode(logits_garbage.data(), 60, tr_vr::kVocabSize, 0.40f, 0.22f);
    assert(!r_garbage.matched);

    std::printf("[CTC Decoder] Passed exact/alias/number/CER-guard/removal assertions\n");
}

} /* namespace */

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr,
                     "Usage: %s <pcm.bin> <fbank.bin> <vocab_toks.bin>\n",
                     argv[0]);
        return 1;
    }

    verify_fbank_parity_for_frames(tr_vr::FbankExtractor::kNumFrames, argv[1], argv[2]);
    test_vad();
    test_normalizer_and_vocab(argv[3]);
    test_ctc_decoder();

    std::printf("ALL HOST C++ UNIT & PARITY TESTS PASSED\n");
    return 0;
}
