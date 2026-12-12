# Dinamik Türkçe Komut Tanıma Örneği

Bu örnek proje, yeniden model eğitimi gerektirmeden çalışma zamanında `esp_tr_vr_add_command(...)` ile metin olarak eklenen Türkçe komutları (**MultiNet muadili** 31 token'lı `TurkishCtcNet` akustik model + CTC Viterbi/LLR OOV çözücüsü) çalıştırır.

## Donanım Bağlantısı

- **INMP441:** `VDD -> 3.3V`, `GND -> GND`, `L/R -> GND` (`channel_left = true`), `SCK -> GPIO 15`, `WS -> GPIO 16`, `SD -> GPIO 17`
- **LED'ler (220–330Ω direnç ile):** Kırmızı `GPIO 4`, Yeşil `GPIO 5`, Mavi `GPIO 6`, Sarı `GPIO 7`

## Etkin Ses Ayarları ve Dinamik Komutlar ([main/main.cpp](main/main.cpp))

- **I2S & VAD Ayarları:** `i2s.bit_shift = 13` ([sample/mic_recorder](../mic_recorder/README.md) ile uyumlu), `vad_rms_threshold = 460.0f`, `confidence_threshold = 0.40f`, `llr_margin = 0.18f`
- **Kayıtlı Komutlar (temiz Türkçe ifadeler, fonetik hile yok):**
  - LED Kontrolü: `"kırmızı"`, `"yeşil"`, `"mavi"`, `"sarı"`
  - Genel Aydınlatma: `"ışığı aç"`, `"ışıkları aç"`, `"lambayı aç"` / `"ışığı kapat"`, `"ışıkları kapat"`, `"lambayı kapat"`
  - Akıllı Ev Eylemleri (log): `"klimayı 24 derece yap"`, `"perdeyi aç"`, `"müziği durdur"`
  - Yanıp Sönme: `"sola dön"` (kırmızı LED), `"sağa dön"` (sarı LED)

## Model Hazırlama, İnce Ayar ve Yükleme

1. **Çok-kaynaklı CTC veri setini hazırlayın** (`FLEURS` + `OpenSLR 108` + `ISSAI` + `KhanAcademy Turkish` + `Edge-TTS` + yerel `dataset/device`):
   ```bash
   .venv/bin/python training/prepare_ctc_data.py \
     --fleurs --openslr108 --issai --max-issai-train 25000 \
     --khanacademy --generate-tts-phrases --max-phrases 200
   ```
2. **Eğitim, INMP441 cihaz ince ayarı ve `w8a16` `.espdl` dışa aktarma:**
   ```bash
   .venv/bin/python -u training/train_ctc.py --epochs 30 --batch-size 24 --num-workers 4 --max-issai 20000 --max-khanacademy 20000
   .venv/bin/python -u training/finetune_device.py --epochs 15 --lr 5e-4
   .venv/bin/python training/export_ctc_espdl.py
   ```
   Ayrıntılar için [Eğitim Boru Hattı Dokümanına](../../docs/TRAINING_PIPELINE.md) bakın.
3. **Derleyip ESP32-S3'e yükleyin:**
   ```bash
   cd sample/dynamic_commands_demo
   ../../.venv/bin/pio run -t upload
   ../../.venv/bin/pio device monitor -b 115200
   ```
