# INMP441 USB Seri PCM Kaydedici (`sample/mic_recorder`)

Bu yardımcı firmware, ESP32-S3 üzerindeki gerçek INMP441 mikrofonundan alınan sesi canlı tanıma motorunun (`tr_vr::I2sMic`) gördüğü birebir aynı DSP zinciriyle (`16 kHz`, 32-bit I2S -> `bit_shift = 13` -> DC-HPF -> `tanh` soft-limiter) bilgisayara aktarır. İnce ayar kayıtları ve gerçek oda gürültüsü örnekleri [training/record_device_samples.py](../../training/record_device_samples.py) ile `dataset/device/` altına kaydedilir.

## Çerçeve Protokolü ([main/main.cpp](main/main.cpp))

- **Seri Port Hızı:** `921600 baud` (`UART_NUM_0`)
- **I2S Kazancı:** `kBitShift = 13` (ana [demo](../dynamic_commands_demo/README.md) uygulamasıyla eşleşir)
- **İlk 300 ms:** DC-blok yüksek geçiren filtrenin oturması için atılır
- **Paket Biçimi (Little-Endian, her 20 ms'de bir `646 byte`):**
  ```text
  [0xA5 0x5A (2B)] | [uint16 seq (2B)] | [uint16 n_samples=320 (2B)] | [int16 pcm[320] (640B)]
  ```

## Kullanım

1. **Kaydedici firmware'i ESP32-S3'e yükleyin:**
   ```bash
   cd sample/mic_recorder
   ../../.venv/bin/pio run -t upload
   ```
   *(Not: Firmware açıldıktan 200 ms sonra logları kapatıp binary PCM akışına geçer; bu moddayken `pio device monitor` açmayın.)*
2. **Proje kök dizininden etkileşimli kayıt betiğini başlatın:**
   ```bash
   .venv/bin/python training/record_device_samples.py
   ```
3. **Kayıt sonrası ince ayar ve yükleme:**
   ```bash
   .venv/bin/python -u training/finetune_device.py --epochs 15 --lr 5e-4
   .venv/bin/python training/export_ctc_espdl.py
   cd sample/dynamic_commands_demo
   ../../.venv/bin/pio run -t upload
   ```
