# ESP32 Türkçe Sesli Komutlar

[English](README.md) | **Türkçe**

**ESP32-S3** için çevrimdışı Türkçe sesli komut tanıma. Bulut yok, Wi-Fi yok, ESP-SR yok.
Yeni komut eklemek için metnini yazmanız yeterli; modeli yeniden eğitmeniz gerekmez.

```cpp
esp_tr_vr_add_command(vr, 1, "kırmızı");
esp_tr_vr_add_command(vr, 2, "ışıkları aç");
esp_tr_vr_add_command(vr, 3, "sola dön");
```

![Breadboard üzerinde ESP32-S3, INMP441 mikrofon ve dört LED](docs/images/breadboard.jpg)

▶️ **[Demo videosunu YouTube'da izleyin](https://youtube.com/shorts/Ige_jD_4JKA)**

## Özellikler

- **Tamamen çevrimdışı:** ses çipin dışına çıkmaz.
- **Metinden komut:** Türkçe ifadeleri çalışma anında ekleyin, silin veya aynı komuta birden çok ifade bağlayın.
- **Küçük ve hızlı:** 502 KB model, 240 MHz ESP32-S3 üzerinde yaklaşık 115 ms çıkarım.
- **Baştan sona açık:** firmware, modeller ve eğitim scriptleri bu repoda.
- **Altyapı:** [ESP-DL](https://github.com/espressif/esp-dl) ve [ESP-DSP](https://github.com/espressif/esp-dsp).

## Hızlı başlangıç

### 1. Malzemeler

- 16 MB flash ve 8 MB octal PSRAM'li bir ESP32-S3 kartı (N16R8). Örnekler bu modele göre ayarlıdır; başka kartlar için
  `sdkconfig.defaults`, `partitions.csv` ve `platformio.ini` dosyalarını düzenleyin.
- INMP441 I2S mikrofon
- 4 LED (kırmızı, yeşil, mavi, sarı) ve 4 adet 220–330 Ω direnç
- Breadboard ve jumper kablolar

### 2. Bağlantılar

| INMP441 | ESP32-S3 | | LED (direnç üzerinden) | ESP32-S3 |
| :--- | :--- | :--- | :--- | :--- |
| `VDD` | `3V3` (5 V değil) | | Kırmızı | `GPIO 4` |
| `GND` | `GND` | | Yeşil | `GPIO 5` |
| `L/R` | `GND` | | Mavi | `GPIO 6` |
| `SCK` | `GPIO 15` | | Sarı | `GPIO 7` |
| `WS` | `GPIO 16` | | | |
| `SD` | `GPIO 17` | | | |

Her GPIO'yu bir dirence, direnci LED'in uzun bacağına (anot), kısa bacağı da `GND`'ye bağlayın.

### 3. Derleme ve yükleme

Eğitilmiş modeller repoda hazır gelir, eğitim yapmanız gerekmez. [PlatformIO](https://platformio.org/) ile:

```bash
git clone https://github.com/ademkivanc/esp32-turkish-speech-commands.git
cd esp32-turkish-speech-commands/sample/dynamic_commands_demo
pio run -t upload
pio device monitor
```

### 4. Konuşun

| Söyleyin | Sonuç |
| :--- | :--- |
| "kırmızı", "yeşil", "mavi", "sarı" | İlgili LED'i açar/kapatır |
| "ışığı aç", "ışıkları aç", "lambayı aç" | Tüm LED'ler yanar |
| "ışığı kapat", "ışıkları kapat", "lambayı kapat" | Tüm LED'ler söner |
| "sola dön" | Kırmızı LED yanıp söner |
| "sağa dön" | Sarı LED yanıp söner |
| "klimayı 24 derece yap", "perdeyi aç", "müziği durdur" | Seri loga yazılır |

Bir komut kaçarsa seri log, modelin ne duyduğunu (`transcript`) ve en yakın komutu (`best`) gösterir.

## Kendi projenizde kullanın

[components/esp_tr_vr](components/esp_tr_vr) klasörünü ESP-IDF projenizin `components/` klasörüne kopyalayın ve
`turkish_ctc.espdl` dosyasını demonun [CMakeLists.txt](sample/dynamic_commands_demo/main/CMakeLists.txt) dosyasındaki
gibi gömün.

```cpp
#include <cstdio>
#include "esp_tr_vr.h"

extern const uint8_t model[] asm("_binary_turkish_ctc_espdl_start");

static void on_event(const esp_tr_vr_event_t *e, void *) {
    if (e->type == ESP_TR_VR_EVENT_COMMAND) {
        printf("%d: %s (%.2f)\n", e->command_id, e->label, e->confidence);
    }
}

extern "C" void app_main(void) {
    esp_tr_vr_config_t cfg = ESP_TR_VR_CONFIG_DEFAULT();   // I2S pinleri: 15 / 16 / 17
    cfg.model_data = model;
    cfg.event_cb = on_event;

    esp_tr_vr_handle_t vr;
    ESP_ERROR_CHECK(esp_tr_vr_init(&cfg, &vr));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, 1, "kapıyı aç"));
    ESP_ERROR_CHECK(esp_tr_vr_start(vr));
}
```

Callback, tanıma görevi üzerinde çalışır. Kısa tutun ve uzun işleri başka bir göreve taşıyın; aksi halde ses kaybolur.

**Arduino IDE** desteklenmez, çünkü bileşen ESP-DL'i ESP-IDF bileşen yöneticisi üzerinden kullanır.

## Nasıl çalışır?

```mermaid
flowchart LR
    A[INMP441<br/>16 kHz ses] --> B[Konuşma<br/>algılama]
    B --> C[Log-mel öznitelikler<br/>240 × 40]
    C --> D[TurkishCtcNet<br/>ESP-DL, int8/int16]
    D --> E[Harf olasılıkları<br/>60 adım × 31 sembol]
    E --> F[Komutlarınızla<br/>eşleştirme]
    F --> G[Callback]
```

1. **Dinleme.** Konuşma algılayıcı (VAD) oda gürültüsünü takip eder, konuşmanın başını ve sonunu bulur. İlk ses
   kesilmesin diye başlangıçtan önceki 300 ms de saklanır.
2. **Öznitelik çıkarma.** Her 10 ms'lik adım 40 log-mel enerjisine dönüşür. En fazla 2,4 saniyelik konuşma `240 × 40`
   boyutunda bir görüntü oluşturur.
3. **Model.** `TurkishCtcNet` küçük bir evrişimli ağdır (440.703 parametre). Her 40 ms için 29 Türkçe harfin, boşluğun ve
   CTC "blank" sembolünün olasılığını üretir.
4. **Komut eşleştirme.** Kayıtlı her ifade harflere çevrilir ve bu olasılıklarla hizalanır (Viterbi). Skoru, kısıtsız en
   iyi okumayla ve ikinci en iyi komutla karşılaştırılır. Zayıf veya belirsiz eşleşmeler reddedilir.

Model komutları değil harfleri tahmin ettiği için yeni bir komutun yalnızca metni yeterlidir.

## Nasıl eğitildi?

| Adım | Ne yapılıyor? | Script |
| :--- | :--- | :--- |
| 1. Veri | Açık Türkçe konuşma veri setleri ve sentetik komut ifadeleri, yaklaşık 115.000 eğitim kaydı | [prepare_ctc_data.py](training/prepare_ctc_data.py) |
| 2. Eğitim | CTC kaybı, 30 epoch; hız, yankı, mikrofon EQ, gürültü ve SpecAugment ile veri çoğaltma | [train_ctc.py](training/train_ctc.py) |
| 3. İnce ayar | Gerçek INMP441 mikrofonuyla alınmış az sayıda kayıt | [finetune_device.py](training/finetune_device.py) |
| 4. Kuantizasyon | ESP-PPQ ile 8 bit ağırlık ve 16 bit aktivasyon, `.espdl` olarak dışa aktarma | [export_ctc_espdl.py](training/export_ctc_espdl.py) |

Kaynaklar FLEURS, OpenSLR 108, ISSAI Turkish Speech Corpus ve Khan Academy Turkish'tir. Veri setleri ve ses kayıtları bu
repoda yer almaz; açık olanları scriptler indirir.

### Doğruluk

| Ölçüm | Sonuç |
| :--- | :--- |
| Karakter hata oranı, 3.547 test cümlesi | %24,3 |
| Karakter hata oranı, yalnızca FLEURS | %22,6 |
| Komut olmayan konuşmada yanlış tetikleme | 3.369 cümlede 2 |

Bu sayılar kuantize edilmemiş modelle bilgisayarda ölçüldü. %24 karakter hata oranı dikte için fazla yüksektir, ancak kısa
bir komut listesiyle eşleştirme birçok harf hatasını tolere eder. Sistem gerçek donanımda **tek bir konuşmacıyla** test
edildi; başka seslerde sonuç değişebilir. Ayrıntılar [model kartında](models/README.md) (İngilizce).

### Kendiniz eğitin veya uyarlayın

Python 3.11 veya 3.12 ve `ffmpeg` gerekir. Komutları repo kök dizininde çalıştırın:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt

python training/prepare_ctc_data.py --fleurs --openslr108 --issai --max-issai-train 25000 \
    --khanacademy --generate-tts-phrases --max-phrases 200
python -u training/train_ctc.py --epochs 30 --batch-size 24 --num-workers 4
python training/export_ctc_espdl.py
```

Modeli kendi sesinize ve mikrofonunuza uyarlamak için [mic_recorder](sample/mic_recorder) firmware'ini yükleyin, sonra:

```bash
python training/record_device_samples.py      # komutları ESP32 üzerinden kaydedin
python -u training/finetune_device.py      # yukarıda hazırlanan veri setini de ister
python training/export_ctc_espdl.py
```

`python training/live_test.py`, tanıyıcıyı ESP32 mikrofonundan gelen canlı sesle bilgisayarda çalıştırır; hata ayıklarken
işe yarar.

## Repo yapısı

| Yol | İçerik |
| :--- | :--- |
| [components/esp_tr_vr](components/esp_tr_vr) | ESP-IDF bileşeni (C API) |
| [models](models) | Eğitilmiş modeller ve model kartı |
| [sample/dynamic_commands_demo](sample/dynamic_commands_demo) | Demo: metinden komutlar |
| [sample/mic_recorder](sample/mic_recorder) | Mikrofon sesini bilgisayara aktarır |
| [training](training) | Veri hazırlama, eğitim, ince ayar ve dışa aktarma |
| [tests/host](tests/host) | C++ ve Python eşlik testleri: `python tests/host/run_parity_test.py` |

Ayrıntılı dokümanlar: [mimari ve API](docs/ARCHITECTURE.md), [eğitim boru hattı](docs/TRAINING_PIPELINE.md),
[değişiklik günlüğü ve dersler](docs/CHANGELOG_AND_LESSONS.md).

## Lisans ve atıf

Projeyi kullanabilir, değiştirebilir ve dağıtabilirsiniz (kodu ticari olarak da), ancak **kaynak göstermeniz zorunludur**:

- **Kod:** [Apache License 2.0](LICENSE). Kodu veya onunla yapılmış bir ürünü dağıtıyorsanız [NOTICE](NOTICE) dosyasındaki
  atfı dokümantasyonunuzda, kaynak kodunuzda ya da "hakkında" ekranınızda bulundurun.
- **Model ağırlıkları:** [CC BY-NC-SA 4.0](models/LICENSE), **ticari kullanıma kapalı**; çünkü eğitim verisinin bir kısmı
  ticari olmayan lisanslıdır. Bu lisans da atıf ister. Kaynaklar için [model kartına](models/README.md) bakın.

Önerilen atıf metni:

> Bu projede ademkivanc tarafından geliştirilen [ESP32 Turkish Speech Commands](https://github.com/ademkivanc/esp32-turkish-speech-commands) kullanılmıştır.

Bu bağımsız bir projedir, Espressif ile bağlantısı yoktur.
