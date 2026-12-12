# Eğitim Boru Hattı, Veri Setleri ve Cihaz Kayıt Rehberi

Bu belge dinamik Türkçe `CTC` modelinin ortam kurulumunu, veri seti kaynaklarını, veri çoğaltma stratejilerini, INMP441 cihaz kaydı/ince ayar akışını ve `esp-ppq` ile `.espdl` dışa aktarım adımlarını kapsar.

## 1. Ortam Kurulumu

- **Python:** `3.12` (`.venv` içinde kurulu). macOS'ta sistemdeki global `pio` Python `3.15` kullanıyorsa daima `.venv/bin/python` ve `.venv/bin/pio` kullanın.
- **Sistem Bağımlılığı:** MP3/FLAC/AAC dosyalarını `16 kHz mono PCM_16` WAV'a dönüştürmek için `ffmpeg` gerekir (`brew install ffmpeg`).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r training/requirements.txt
```

> **macOS Çoklu İşlem Notu:** `train_ctc.py` ve `finetune_device.py` içindeki `CtcAudioDataset` sınıfında `num_workers > 0` kullanırken macOS `spawn` mekanizması nedeniyle script'ler mutlaka dosya olarak (`if __name__ == "__main__":` koruması altında) çalıştırılmalıdır; satır içi heredoc (`python -c`) ile `num_workers > 0` hata verir.

---

## 2. Dinamik Türkçe CTC Veri Setleri

[training/prepare_ctc_data.py](../training/prepare_ctc_data.py) betiği aşağıdaki açık Türkçe konuşma derlemlerini birleştirip `0.4s <= süre <= 16.0s` ve token hız sınırına göre filtreleyerek `16 kHz mono PCM_16` WAV formatında indeksler:

| Kaynak | Erişim Yöntemi | Doğrulanan Örnek Sayısı | Notlar |
| :--- | :--- | :--- | :--- |
| **`google/fleurs` (`tr_tr`)** | Otomatik (`curl`) | `2.172` train / `295` dev (val+test ayrımı) | Çok konuşmacılı Türkçe okuma verisi |
| **OpenSLR 108 (`MediaSpeech TR`)** | Otomatik (`curl`) | `2.513` toplam (`90/5/5` bölünmüş) | `16 kHz mono .flac` yayın sesleri |
| **`issai/Turkish_Speech_Corpus`** | Akışla tar.gz çıkarma (`curl \| tarfile`) | `87.602` Train / `798` Dev / `2.545` Test | 21.4 GB arşivi diske kaydetmeden doğrudan alt küme çıkarır |
| **`ysdede/khanacademy-turkish`** | Parquet indirme + `pyarrow` | `20.783` train / `1.099` test | Doğal Türkçe anlatım verisi; çıkarma sonrası `.parquet` silinir |
| **Edge-TTS Bootstrap İfadeleri** | Otomatik (`edge-tts` + `ffmpeg`) | `1.366` kısa akıllı ev komutu | `tr-TR-AhmetNeural` & `tr-TR-EmelNeural`, hız/perde çeşitlemeli |
| **Ek kısa komut kayıtları** | Yayınlanan modelde kullanıldı, repoda yer almaz | `470` TTS / `10` gerçek (4× ağırlıklı) | Kısa tek-kelime komut dengesi sağlar |
| **INMP441 Cihaz Kayıtları (`dataset/device`)** | `mic_recorder` + USB seri | `51` komut (`41` train ×20 + `10` held-out) + `2` oda gürültüsü | Gerçek ESP32-S3 INMP441 akustik profili |
| **Mozilla Data Collective (`cmfh0j9o10006ns07jq45h7xk`)** | Manuel indirme + `--commonvoice-dir` | İsteğe bağlı | Site hesap girişi ve lisans onayı gerektirdiği için indirilen klasör/tar.gz `--commonvoice-dir` ile verilir |

### Birleşik Manifest Oluşturma Komutu

```bash
.venv/bin/python training/prepare_ctc_data.py \
  --fleurs \
  --openslr108 \
  --issai --max-issai-train 25000 \
  --khanacademy \
  --generate-tts-phrases --max-phrases 200
# Eğer Mozilla Common Voice arşivi indirdiyseniz ekleyin:
# --commonvoice-dir /yol/commonvoice_tr
```

Son üretilen birleşik manifest boyutları: **`115.197` train**, **`1.759` val**, **`3.557` test**.

---

## 3. CTC Eğitimi ([train_ctc.py](../training/train_ctc.py))

```bash
.venv/bin/python -u training/train_ctc.py \
  --epochs 30 \
  --batch-size 24 \
  --lr 2.5e-3 \
  --num-workers 4 \
  --max-issai 20000 \
  --max-khanacademy 20000
```

- **Dengeli Epoch Örneklemesi:** Her eğitimde en fazla `20.000` ISSAI ve `20.000` KhanAcademy örneği seçilerek (`toplam ~46.852` örnek/epoch) kısa komutların büyük derlemler altında ezilmesi engellenir.
- **Sabit Kova Paketleme (`BucketBatchSampler` + `CTC_LENGTH_BUCKETS`):** Apple MPS derleme yavaşlamasını önlemek için yığınlar 6 sabit uzunluk kovasına `(240, 480, 720, 960, 1280, 1600)` hizalanır.
- **Dalga Biçimi ve Spektrum Veri Çoğaltma:**
  - Hız bozulumu: `0.82x – 1.18x` (`p=0.60`, CTC token uzunluk kontrolüyle)
  - 2 dokunuşlu erken yansıma oda yankısı (`p=0.40`)
  - 1. derece mikrofon EQ eğimi (`alpha ∈ [-0.30, 0.30]`, `p=0.50`)
  - Pencere içi konum kaydırma: kısa komutlarda rastgele `0..14.400` örnek başlangıç boşluğu
  - Gerçek oda gürültüsü karıştırma (`dataset/device/_noise/*.wav`, `2–24 dB SNR`, `p=0.70` gerçek oda gürültüsü)
  - Seyrek yumuşak `tanh` kırpma (`p=0.15`) ve `SpecAugment` zaman/frekans maskeleme

---

## 4. INMP441 Cihaz Kaydı ve İnce Ayar

### A. Gerçek Cihazdan Ses Toplama
1. [sample/mic_recorder](../sample/mic_recorder/README.md) yazılımını karta yükleyin:
   ```bash
   cd sample/mic_recorder
   ../../.venv/bin/pio run -t upload
   ```
2. Kök dizinden interaktif kayıt aracını çalıştırın (hem komut seslerini hem `dataset/device/_noise/*.wav` sessiz oda gürültüsünü kaydeder; `rep % 5 == 4` olan her 5. tekrar otomatik held-out test için ayrılır):
   ```bash
   .venv/bin/python training/record_device_samples.py
   ```

### B. Cihaz İnce Ayarı ([finetune_device.py](../training/finetune_device.py))

```bash
.venv/bin/python -u training/finetune_device.py --epochs 15 --lr 5e-4
```

- Katastrofik unutmayı önlemek için `41` cihaz eğitim kaydı (yaklaşık `%25` ağırlıkta tekrarlanır), `3.000` ISSAI, `3.000` KhanAcademy ve tüm FLEURS/OpenSLR 108/TTS/gerçek kayıtlarla karıştırılarak düşük öğrenme hızıyla (`OneCycleLR`) ince ayarlanır.
- Önceki modeli `models/turkish_ctc_base.pt` olarak yedekler ve yalnızca held-out cihaz doğrulaması iyileşirse [models/turkish_ctc.pt](../models/turkish_ctc.pt) ve kalibrasyon tensorünü (`ctc_calib_features.npy`) günceller.

---

## 5. `w8a16` Kuantizasyon, `.espdl` Dışa Aktarma ve Doğrulama

```bash
.venv/bin/python training/export_ctc_espdl.py
.venv/bin/python tests/host/run_parity_test.py
```

- [export_ctc_espdl.py](../training/export_ctc_espdl.py), modeli `esp-ppq` (`target="esp32s3"`, `quant_type="w8a16"`) ile 32 kalibrasyon örneği üzerinden kuantize eder (`54/54` operatör kuantize, `502.4 KB`).
- Çıktıyı `sample/dynamic_commands_demo/main/models/turkish_ctc.espdl` hedefine kopyalar ve PlatformIO/ESP-IDF'in eski gömülü modeli kullanmaması için önbellek `.pio/build/esp32s3/esp-idf/main/turkish_ctc.espdl.S` dosyasını silip `CMakeLists.txt` zaman damgasını günceller.
