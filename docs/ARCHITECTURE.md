# `esp_tr_vr` Mimari ve C API Referansı

Bu belge [components/esp_tr_vr](../components/esp_tr_vr/CMakeLists.txt) bileşeninin uçtan uca ses işleme boru hattını, dinamik Türkçe CTC çıkarım motorunu, FreeRTOS görev yapısını ve C API'sini belgeler. Bileşen yalnızca `espressif/esp-dl` (`^3.0.0`) ve `espressif/esp-dsp` (`^1.4.0`) kullanır; **sıfır `esp-sr` bağımlılığına** sahiptir ([idf_component.yml](../components/esp_tr_vr/idf_component.yml)).

## Uçtan Uca Ses İşleme Boru Hattı

```mermaid
flowchart LR
    Mic["INMP441 I2S 32-bit"] --> I2S["tr_vr_i2s: bit_shift + DC-HPF + tanh limiter"]
    I2S --> Ring["StreamBuffer (10 ms / 160 örnek)"]
    Ring --> VAD["tr_vr_vad: Adaptif RMS + ZCR Histerezis"]
    Ring --> Fbank["tr_vr_fbank: Pre-emph + 512 FFT + 40 Mel + CMVN"]
    Fbank -- "240x40" --> CTC["tr_vr_ctc_engine: TurkishCtcNet (.espdl)"]
    CTC --> Dec["tr_vr_ctc_decoder: Greedy + Viterbi LLR + CER Koruma"]
    Dec --> CB["esp_tr_vr_event_cb_t"]
```

## Bileşen Modülleri

### 1. I2S Mikrofon Yakalama ([tr_vr_i2s.hpp](../components/esp_tr_vr/src/tr_vr_i2s.hpp), [tr_vr_i2s.cpp](../components/esp_tr_vr/src/tr_vr_i2s.cpp))
- **Donanım Formatı:** `16 kHz`, 32-bit I2S Philips mono (`I2S_STD_SLOT_LEFT` veya `I2S_STD_SLOT_RIGHT`), 6 DMA tanımlayıcı × 320 çerçeve.
- **Ölçekleme ve DC Filtreleme:** Ham 32-bit örnek `cfg.i2s.bit_shift` kadar sağa kaydırılır (`13` değeri `sample/mic_recorder` ve `sample/dynamic_commands_demo` ile kalibre edilmiştir). Ardından `alpha = 0.995f` katsayılı IIR DC-blok yüksek geçiren filtre (`y = x - x_prev + 0.995 * y_prev`) DC kaymasını temizler.
- **Yumuşak Sınırlayıcı (`tanh` soft-limiter):** `|y| > 26000` eşiğini aşan yüksek seslerde sert kırpmayı önlemek için `26000 + 6767 * tanh((y - 26000) / 6767)` eğrisi uygulanıp `int16_t` aralığına (`[-32768, 32767]`) indirgenir.

### 2. Adaptif Ses Etkinliği Algılama — VAD ([tr_vr_vad.hpp](../components/esp_tr_vr/src/tr_vr_vad.hpp), [tr_vr_vad.cpp](../components/esp_tr_vr/src/tr_vr_vad.cpp))
- **Gürültü Tabanı Takibi & Histerezis:** Her 10 ms çerçevede RMS ve sıfır geçiş oranı (`zcr <= 0.45f`) hesaplanır. Başlangıç tetiği `max(rms_threshold, noise_floor * 2.3f)`, konuşma içi tutma eşiği ise `max(rms_threshold, noise_floor * 1.85f)` şeklindedir.
- **Debouncing & Hangover:** Geçici tıklamaları elemek için `onset_frames = 3` (30 ms ardışık konuşma çerçevesi) ve konuşma sonu kestirimi için `kCtcHangoverFrames = 25` (250 ms) kullanılır.
- **Taşma Korumalı Taban Güncellemesi:** `continuous_active_frames_ > 150` durumunda VAD'nin sürekli açık kilitlenmesini önlemek için `active_floor_cap = min(max_floor, max(rms_threshold * 2.5f, 1000.0f))` tavanı ile taban yavaşça iyileşir; böylece yüksek sesli bir komut sonrasında taban `2000+` seviyesine fırlayıp bir sonraki komutu sağırlaştırmaz.

### 3. Log-Mel Filterbank Çıkarımı ([tr_vr_fbank.hpp](../components/esp_tr_vr/src/tr_vr_fbank.hpp), [tr_vr_fbank.cpp](../components/esp_tr_vr/src/tr_vr_fbank.cpp))
- **Parametreler (Python [training/features.py](../training/features.py) ile bit-hizalı):**
  - Örnekleme hızı: `16 kHz`
  - Çerçeve: `400` örnek (`25 ms`), Kaydırma: `160` örnek (`10 ms`)
  - Ön vurgu (`pre_emphasis`): `0.97`
  - Pencereleme: Periyodik olmayan `Hann` penceresi (`N - 1` paydası ile)
  - FFT: `512` nokta (ESP32-S3 üzerinde `esp-dsp` `dsps_fft2r_fc32` + `dsps_bit_rev_fc32`; host testlerinde yerleşik radix-2 FFT)
  - Mel filtre bankası: `40` kanal, `80 Hz – 7600 Hz`, doğal logaritma + tüm pencere üzerinden global **CMVN** (`(x - mean) / sqrt(var + 1e-5)`).
- **Pencereleme:**
  - `get_normalized_utterance`: Aktif konuşma çerçevelerini (`<= 240`) başa hizalar, kalan çerçeveleri son 6 çerçevenin ortalamasıyla doldurur ve `240 x 40` üzerinde CMVN uygular.
- **Doğrulanan Python ↔ C++ Eşliği** ([run_parity_test.py](../tests/host/run_parity_test.py)):
  - `Fbank-240`: `max_abs_diff = 1.08e-5`, `cosine_similarity = 1.00000000`

### 4. Dinamik Türkçe CTC Motoru ve Çözücü
- **Akustik Model ([ctc_model.py](../training/ctc_model.py), [tr_vr_ctc_engine.cpp](../components/esp_tr_vr/src/tr_vr_ctc_engine.cpp)):**
  - `TurkishCtcNet`: `440.703` parametre; 2× zaman alt-örnekleme yapan 4 katmanlı stem (`[B, 128, 60, 1]`) + 8 adet artık derinlemesine ayrılabilir 1D evrişim bloğu (`128 -> 224` kanal, çekirdek boyutu `7..13`) + `224 -> 31` başlık.
  - Giriş: `[1, 240, 40, 1]` (`exp=-12`), Çıkış: `[1, 60, 1, 31]` (`exp=-10`, 40 ms/adım).
- **Türkçe Normalizer ve 31 Token Sözlük ([tr_vr_normalizer.cpp](../components/esp_tr_vr/src/tr_vr_normalizer.cpp), [tr_vr_vocab.cpp](../components/esp_tr_vr/src/tr_vr_vocab.cpp)):**
  - 31 token: `0: <blank>`, `1: " "` (boşluk), `2..30`: 29 küçük Türkçe harf (`a..z` + `ç, ğ, ı, ö, ş, ü`; yabancı harfler `q->k`, `w->v`, `x->k` eşlenir).
  - UTF-8 Türkçe küçük harf dönüşümü (`İ -> i`, `I -> ı`, `Ç/Ğ/Ö/Ş/Ü` desteği) ve rakam→yazı çevirisi (ör. `"klimayı 24 derece yap"` -> `"klimayı yirmi dört derece yap"`).
- **CTC Viterbi & LLR OOV Çözücü ([tr_vr_ctc_decoder.cpp](../components/esp_tr_vr/src/tr_vr_ctc_decoder.cpp)):**
  1. Çerçeve bazlı `log_softmax` hesaplanır ve açgözlü (`greedy`) transkript çıkarılır; en az 2 token üretilmemişse reddedilir (`hyp_tokens.size() < 2`).
  2. Baştaki ve sondaki saf blank çerçeveler (`p(blank) > 0.92`) 1 çerçeve pay bırakılarak kırpılır; en az 3 aktif çerçeve aranır.
  3. Kayıtlı her dinamik komut için aktif aralıkta **CTC Viterbi zorunlu hizalama** (`cmd_score`) ve serbest en iyi çerçeve yolu (`free_score`) hesaplanır.
  4. Boş olmayan çerçeve sayısına normalize edilen Log-Likelihood Ratio (`llr = (cmd_score - free_score) / norm_frames`) ile açgözlü transkript–komut arasındaki **Levenshtein CER cezası** birleştirilir:
     $$\text{adj\_llr} = \text{llr} - 0.35 \cdot \max(0,\, \text{cer} - 0.50)$$
  5. Eşleşme koşulu: `conf = exp(min(0, best_llr)) >= confidence_threshold`, komşu en iyi komuta fark `(best_adj - second_adj) >= llr_margin` ve `best_cer <= 0.68f`.

### 5. Çift Çekirdek FreeRTOS Zamanlaması ([esp_tr_vr.cpp](../components/esp_tr_vr/src/esp_tr_vr.cpp))
- **Core 0 (`tr_vr_audio`, öncelik 6, 4 KB yığın):** I2S DMA'dan 10 ms'lik `160` örnekli blokları okuyup `StreamBuffer`'a (`64` çerçeve kapasiteli) aktarır.
- **Core 1 (`tr_vr_infer`, öncelik 5, 16 KB yığın):**
  - İlk `250 ms` (`kStartupSettleFrames = 25`) DC filtresinin oturması beklenir ve VAD sıfırlanır.
  - VAD aktifleştiğinde `kCtcPreRollFrames = 30` (`300 ms`) ön pay eklenir. Konuşma bittiğinde (`ended_by_vad`) veya uzun konuşmada kilitlenmeyi önlemek için `kCtcSlideStartFrames = 190` çerçeveden sonra her `kCtcSlideStepFrames = 60` (`600 ms`) adımda bir CTC çıkarımı çalıştırılır; komut eşleşirse `600 ms` yeniden kurulum süresi (`ctc_rearm_after_ms`) uygulanır.
- **Thread Güvenliği:** Dinamik komut ekleme/silme çağrıları (`decoder_mutex`) çıkarım görevinden bağımsız olarak güvenlidir.

## Genel C API Özeti ([esp_tr_vr.h](../components/esp_tr_vr/include/esp_tr_vr.h))

| Fonksiyon | Açıklama |
| :--- | :--- |
| `esp_tr_vr_init(const esp_tr_vr_config_t *config, esp_tr_vr_handle_t *out_handle)` | Bileşeni başlatır, `.espdl` modelini rodata veya flash bölümünden yükler, isteğe bağlı I2S kanalını kurar. |
| `esp_tr_vr_start(esp_tr_vr_handle_t handle)` | I2S kaydını (etkinse) ve Core 0 / Core 1 FreeRTOS görevlerini başlatır. |
| `esp_tr_vr_stop(esp_tr_vr_handle_t handle)` | Görevleri ve I2S arayüzünü temiz biçimde durdurur. |
| `esp_tr_vr_feed_pcm(esp_tr_vr_handle_t handle, const int16_t *pcm, size_t num_samples)` | `i2s.enabled = false` iken dışarıdan `16 kHz int16` PCM beslemek için kullanılır. |
| `esp_tr_vr_reset(esp_tr_vr_handle_t handle)` | Fbank, VAD ve akış tamponunu sıfırlar. |
| `esp_tr_vr_deinit(esp_tr_vr_handle_t handle)` | Tüm kaynakları, mutex ve tamponları serbest bırakır. |
| `esp_tr_vr_add_command(handle, command_id, utf8_phrase)` | Çalışma zamanında Türkçe komut/eşanlamlı cümle ekler (aynı `command_id` altında birden çok ifade verilebilir). |
| `esp_tr_vr_remove_command(handle, command_id)` | Belirtilen `command_id` kayıtlarını kaldırır. |
| `esp_tr_vr_selftest_pcm(handle, pcm, num_samples)` | Teşhis: hazır bir PCM klibini çipte çözüp öznitelik/logit özetini loglar (`esp_tr_vr_start` öncesinde çağrılır). |
| `esp_tr_vr_clear_commands(handle)` | Tüm dinamik komutlarını temizler. |

### Önemli Yapılandırma Alanları (`esp_tr_vr_config_t`)
- `confidence_threshold`: Tetikleme için en düşük güven (varsayılan `0.40f`).
- `llr_margin`: 1. ve 2. komut arasındaki minimum normalize LLR farkı (`0.18f`).
- `vad_rms_threshold`: VAD taban eşiği (`bit_shift=13` için `460.0f` önerilir).
- `i2s.bit_shift`: 32-bit I2S sağa kaydırma bit sayısı (`sample/dynamic_commands_demo` ve `sample/mic_recorder` için `13`).
- `event_cb`: `ESP_TR_VR_EVENT_VAD_START`, `ESP_TR_VR_EVENT_VAD_STOP` ve `ESP_TR_VR_EVENT_COMMAND` (`label`, `transcript`, `confidence`, `infer_time_ms`) olaylarını alır.

## ESP32-S3 Donanım Profili (Demo Derlemesi)

- **Hedef Kart:** ESP32-S3 (`QFN56 rev v0.2`), `240 MHz`, `16 MB Quad Flash`, `8 MB Octal PSRAM`
- **Bellek Ayak İzi (`sample/dynamic_commands_demo`):**
  - RAM: `%9.4` (`30.816 / 327.680 byte` dahili SRAM)
  - Flash: `%47.2` (`1.978.431 / 4.194.304 byte` app bölümü içinde gömülü `502.4 KB` `.espdl` dahil)
- **Gerçek Zamanlı Çıkarım Gecikmesi:** CTC modeli için seri porttan ölçülen çıkarım süresi **`112–116 ms`**.
