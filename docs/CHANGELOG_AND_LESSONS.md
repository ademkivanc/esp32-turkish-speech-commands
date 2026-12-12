# Değişiklik Günlüğü, Kıyaslamalar ve Mühendislik Dersleri

Bu belge projenin geliştirme sürecinde ölçülen nicel iyileştirmeleri, karşılaşılan kritik hataların kök neden analizlerini ve uygulanan kalıcı çözümleri özetler.

---

## 1. CTC Model Gelişim Tablosu

| Aşama | Eğitim Verisi & Öne Çıkan Değişiklikler | Val CER | Test CER (Genel / FLEURS) | Cihaz Held-Out / `w8a16` Eşliği |
| :--- | :--- | :--- | :--- | :--- |
| **Başlangıç (Baseline)** | FLEURS `tr_tr` + sentetik TTS ifadeleri | — | FLEURS `39.50%` | İlk çalışma zamanı prototipi |
| **Çok-Kaynaklı (1. Tur)** | + OpenSLR 108 (`2.261`) + ISSAI (`25k` alt küme) + INMP441 (`51` ses, `2` oda gürültüsü) | `25.10%` | Test `25.46%` / FLEURS `21.63%` | Cihaz held-out `8/9`, CER `5.1%` (`w8a16` `503.7 KB`) |
| **Güncel (Son Sürüm)** | + `ysdede/khanacademy-turkish` (`20.783` train) + güçlendirilmiş hız (`0.82x–1.18x`), konum ve oda gürültüsü (`2–24 dB`) + cihaz ince ayar (`bit_shift=13`, VAD taban tavanı) | **`20.96%`** (ince ayar sonrası `21.5%`) | Test **`23.16%`** / FLEURS **`21.73%`** | Cihaz held-out **`8/9 (88.9%)`**, CER **`4.3%`**; `w8a16` (`502.4 KB`) vs `FP32` birebir eşit (**`42/43 = %97.7`** @ 10/5 dB SNR, görünmeyen `kırmızı` **`11/11`**, FLEURS OOV reddi **`99/100`**) |

### En Son Model (`w8a16` `TorchExecutor` vs `FP32`) Ayrıntılı Doğrulama Matrisi

| Test Koşulu (`dataset/device` ve ek setler) | FP32 | `w8a16` (`.espdl` eşdeğeri) | `"kırmızı"` Alt Kümesi |
| :--- | :--- | :--- | :--- |
| `dataset/device` temiz | `41/43 (%95.3)` | `41/43 (%95.3)` | `2/3` (`kirmizi_03` 0 ms önpaysız kırpılmadan ötürü; ön pay eklenince `3/3`) |
| `dataset/device` + `10 dB SNR` gerçek oda gürültüsü | `42/43 (%97.7)` | `42/43 (%97.7)` | **`3/3`** |
| `dataset/device` + `5 dB SNR` gerçek oda gürültüsü | `42/43 (%97.7)` | `42/43 (%97.7)` | **`3/3`** |
| `dataset/device` `0.85x` hız | `42/43 (%97.7)` | `42/43 (%97.7)` | **`3/3`** |
| `dataset/device` `1.15x` hız | `40/43 (%93.0)` | `40/43 (%93.0)` | `2/3` |
| Görünmeyen gerçek + TTS `kırmızı` kayıtları (`clean`, `10 dB`, `5 dB`) | **`11/11`** | **`11/11`** | **`11/11`** |
| `100` adet FLEURS test cümlesi **OOV reddi** (`conf=0.40, llr_margin=0.18`) | **`99/100 (%99.0)`** | **`99/100 (%99.0)`** | — |

---

## 2. Çözülen Kritik Sorunlar ve Mühendislik Dersleri

### Sorun 1: Canlı ESP32-S3 Üzerinde `"kırmızı"` Kelimesinin Bozulması (`bit_shift` ve VAD Taban Kilitlenmesi)
- **Belirti:** Python'da hem `FP32` hem `w8a16` üzerinde `dataset/device/kirmizi/*.wav` kayıtları temiz tanınmasına rağmen canlı ESP32-S3 üzerinde `"kırmızı"` söylendiğinde transkriptler `'kırı'`, `'kiriar'`, `'krilar'`, `'kırın al'` şeklinde bozuluyor ve tek seferde zor algılanıyordu. Kısa süreli denenmiş fonetik takma adlar (`"kırma"`, `"kırı"` vb.) yanlış yaklaşım olduğu için tamamen kaldırıldı.
- **Kök Neden:** `sample/mic_recorder` ve `dataset/device` kayıtları `bit_shift = 13` (`ambient` RMS `326–357`) ile alınmıştı; fakat `sample/dynamic_commands_demo` içinde `bit_shift = 12` (+6 dB) bırakılmıştı. İki kat artan ortam gürültüsü (`rms ~650`) sabit `vad_rms_threshold = 360.0f` eşiğinin sürekli üstünde kalarak `vad=1` durumunu kilitledi. Uzun süreli `vad=1` sırasında [tr_vr_vad.cpp](../components/esp_tr_vr/src/tr_vr_vad.cpp) içindeki gürültü tabanı sınırsız artıp `floor = 2128` (`eşik = 4895`) değerine tırmandı ve kısa `"kırmızı"` kelimelerini dilimledi.
- **Çözüm:**
  1. [sample/dynamic_commands_demo/main/main.cpp](../sample/dynamic_commands_demo/main/main.cpp) içinde `cfg.i2s.bit_shift = 13` ve `cfg.vad_rms_threshold = 460.0f` yapıldı (canlı açılışta `rms=137.7 floor=223.7` doğrulandı).
  2. [tr_vr_vad.cpp](../components/esp_tr_vr/src/tr_vr_vad.cpp) içindeki aktif iyileştirme döngüsüne `active_floor_cap = min(max_floor, max(rms_threshold * 2.5f, 1000.0f))` tavanı eklendi.
  3. Tüm fonetik hileler temizlendi; yalnızca gerçek Türkçe komutlar (ek olarak `"lambayı kapat"`) bırakıldı.

### Sorun 2: Kısa Komutlarda Yanlış Pozitif (`"" -> sarı`, `'klarıka' -> sarı`)
- **Kök Neden:** Uzun `240` çerçeveli penceredeki boş (blank) çerçeveler serbest/zorunlu CTC skor farkını sulandırıyordu.
- **Çözüm ([tr_vr_ctc_decoder.cpp](../components/esp_tr_vr/src/tr_vr_ctc_decoder.cpp), [vocab.py](../training/vocab.py)):**
  - LLR yalnızca boş olmayan çerçeve sayısına (`p(blank) <= 0.92`) bölündü.
  - Açgözlü transkriptte en az `2` token şartı getirildi.
  - Token Levenshtein CER cezası (`0.35 * max(0, cer - 0.50)`) ve üst sınır (`cer <= 0.68`) eklendi.

### Sorun 3: `WAV/FLOAT -> int16` Kırpma Hatası
- **Kök Neden:** `soundfile.read(..., dtype="int16")` float/24-bit WAV dosyalarını `-1..1` aralığında okuyup `int16`'ya çevirirken sinyali tamamen sıfırlıyordu.
- **Çözüm:** [training/features.py](../training/features.py) içindeki `read_wav_int16` fonksiyonu `PCM_16` dışı biçimleri `float32 * 32768.0` olarak ölçekleyecek şekilde düzeltildi; [vocab.py](../training/vocab.py) içine Unicode `NFC` normalizasyonu eklendi.

### Sorun 4: Apple MPS Değişken Uzunluk Yeniden Derleme Yavaşlığı
- **Kök Neden:** Her batch farklı maksimum zaman boyutuna sahip olduğunda PyTorch MPS çekirdekleri her adımda yeniden derleniyor (~120 sn/epoch ekstra yük).
- **Çözüm:** [train_ctc.py](../training/train_ctc.py) içindeki `ctc_collate_fn` girişleri 6 sabit kovaya (`240, 480, 720, 960, 1280, 1600`) yuvarlar.

### Sorun 5: I2S Başlangıç Çıtırtısı, Kayan CTC Kilitlenmesi ve PlatformIO Önbelleği
- **Çözüm:**
  - [esp_tr_vr.cpp](../components/esp_tr_vr/src/esp_tr_vr.cpp): İlk `250 ms` DC-HPF oturma süresi, `300 ms` pre-roll ve uzun konuşmada `190` çerçeveden itibaren `60` çerçevede bir çalışan kilitlenmeyen kayan CTC penceresi eklendi.
  - [export_ctc_espdl.py](../training/export_ctc_espdl.py): Yeni `.espdl` üretildiğinde PlatformIO'nun eski `.espdl.S` dosyasını bağlamasını engellemek için önbellek `.S` silinir ve `main/CMakeLists.txt` dokunulur.

### Sorun 6: Canlıda `"kırmızı"` Tanınmıyor (`'kölüialı'`, `'kürmie'`) — Hizasız esp-dsp FFT Tamponu (KÖK NEDEN)
- **Belirti:** Aynı INMP441 akışı PC'de firmware mantığının birebir Python kopyasıyla ([training/live_test.py](../training/live_test.py)) çalıştırıldığında `kırmızı` **14**, `sarı` **11** kez doğru eşleşirken (yanlış komut tetiklenmedi) ESP32-S3 üzerinde bozuk transkriptler çıkıyordu.
- **Teşhis:** Yeni `esp_tr_vr_selftest_pcm()` API'si, firmware'e gömülü canlı bir `kırmızı` klibini (`main/selftest/kirmizi.pcm`; kişisel ses kaydı olduğu için repoda yer almaz) açılışta çipte çözer ve öznitelik/logit sağlama toplamlarını basar; [selftest_reference.py](../training/selftest_reference.py) aynı değerleri PC'de üretir. Çipte öznitelikler modelden *önce* sapıyordu (`abs=7032.7` ↔ PC `7348.3`) ve sonuç `'krimue'` idi. Host eşlik testleri taşınabilir FFT'yi kullandığı için esp-dsp yolunu hiç denemiyordu.
- **Kök Neden:** [tr_vr_fbank.hpp](../components/esp_tr_vr/src/tr_vr_fbank.hpp) içindeki `fft_buf_` 16 bayta hizalı değildi; ESP32-S3'ün SIMD (`aes3`) `dsps_fft2r_fc32` sürümü hizasız tamponda hata vermeden yanlış spektrum üretir.
- **Çözüm:** `alignas(16) float fft_buf_[...]` + kurucuda hizalama kontrolü (`ESP_LOGE`). Sonrasında çipte `abs=7348.2615` (PC `7348.2611`), argmax dizisi birebir aynı, transkript `'kırmızı'` (`conf=1.00`).
- **Ders:** Host eşlik testi yalnızca host kodunu doğrular; çipe özgü hızlandırılmış yollar (esp-dsp, ESP-DL) için cihaz üzerinde altın-değer öz-testi şarttır. `main/selftest/kirmizi.pcm` (16 kHz, mono, int16) eklendiğinde açılıştaki `[selftest]` satırı bu regresyonu yakalar.

### Sorun 7: Kesik Cihaz Kayıtları (`dataset/device`)
- **Bulgu:** `51` cihaz kaydının `10`'u kesikti (`kirmizi_03` başı kesik; held-out'taki tek hata `muzigi_durdur_04` de başı kesik). Kayıt aracı "ŞİMDİ" yazısından sonra tamponu boşalttığı için erken başlayan konuşmanın başı kayboluyordu.
- **Çözüm:** [training/device_qc.py](../training/device_qc.py) `edge_issue()`; [record_device_samples.py](../training/record_device_samples.py) istemden önceki `~0.35 s`'yi tutar, kesik çekimleri reddeder, `--audit` (kesikleri `_rejected/`'a taşır) ve `--only` seçenekleri; [finetune_device.py](../training/finetune_device.py) kesik kayıtları atlar; cihaz logu reddedilen çözümlerde de `best='...'` yazar.
