# ESP32 Turkish Speech Commands

**English** | [Türkçe](README.tr.md)

Offline Turkish voice command recognition for the **ESP32-S3**. No cloud, no Wi-Fi, no ESP-SR.
Add a new command by typing its text; you do not need to retrain the model.

```cpp
esp_tr_vr_add_command(vr, 1, "kırmızı");         // "red"
esp_tr_vr_add_command(vr, 2, "ışıkları aç");     // "turn on the lights"
esp_tr_vr_add_command(vr, 3, "sola dön");        // "turn left"
```

![ESP32-S3, INMP441 microphone and four LEDs on a breadboard](docs/images/breadboard.jpg)

▶️ **[Watch the demo on YouTube](https://youtube.com/shorts/Ige_jD_4JKA)**

## Features

- **Fully offline:** audio never leaves the chip.
- **Commands from text:** add, remove or alias Turkish phrases at runtime.
- **Small and fast:** 502 KB model, about 115 ms inference on an ESP32-S3 at 240 MHz.
- **Open end to end:** firmware, models and training scripts are all here.
- **Built on** [ESP-DL](https://github.com/espressif/esp-dl) and [ESP-DSP](https://github.com/espressif/esp-dsp).

## Quick start

### 1. Parts

- An ESP32-S3 board with 16 MB flash and 8 MB octal PSRAM (N16R8). The samples are configured for this variant;
  for other boards edit `sdkconfig.defaults`, `partitions.csv` and `platformio.ini`.
- An INMP441 I2S microphone
- 4 LEDs (red, green, blue, yellow) and 4 resistors, 220–330 Ω
- A breadboard and jumper wires

### 2. Wiring

| INMP441 | ESP32-S3 | | LED (through a resistor) | ESP32-S3 |
| :--- | :--- | :--- | :--- | :--- |
| `VDD` | `3V3` (not 5 V) | | Red | `GPIO 4` |
| `GND` | `GND` | | Green | `GPIO 5` |
| `L/R` | `GND` | | Blue | `GPIO 6` |
| `SCK` | `GPIO 15` | | Yellow | `GPIO 7` |
| `WS` | `GPIO 16` | | | |
| `SD` | `GPIO 17` | | | |

Connect each GPIO to a resistor, the resistor to the LED's long leg (anode), and the short leg to `GND`.

### 3. Build and flash

The trained models are included, so no training is needed. With [PlatformIO](https://platformio.org/):

```bash
git clone https://github.com/ademkivanc/esp32-turkish-speech-commands.git
cd esp32-turkish-speech-commands/sample/dynamic_commands_demo
pio run -t upload
pio device monitor
```

### 4. Speak

| Say | Meaning | Result |
| :--- | :--- | :--- |
| "kırmızı", "yeşil", "mavi", "sarı" | red, green, blue, yellow | Toggles that LED |
| "ışığı aç", "ışıkları aç", "lambayı aç" | turn on the light(s) / lamp | All LEDs on |
| "ışığı kapat", "ışıkları kapat", "lambayı kapat" | turn off the light(s) / lamp | All LEDs off |
| "sola dön" | turn left | Red LED blinks |
| "sağa dön" | turn right | Yellow LED blinks |
| "klimayı 24 derece yap", "perdeyi aç", "müziği durdur" | set the AC to 24 degrees, open the curtain, stop the music | Printed to the log |

When a command is missed, the serial log shows what the model heard (`transcript`) and the closest command (`best`).

## Use it in your project

Copy [components/esp_tr_vr](components/esp_tr_vr) into your ESP-IDF project's `components/` folder and embed
`turkish_ctc.espdl` as the demo's [CMakeLists.txt](sample/dynamic_commands_demo/main/CMakeLists.txt) does.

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
    esp_tr_vr_config_t cfg = ESP_TR_VR_CONFIG_DEFAULT();   // I2S pins: 15 / 16 / 17
    cfg.model_data = model;
    cfg.event_cb = on_event;

    esp_tr_vr_handle_t vr;
    ESP_ERROR_CHECK(esp_tr_vr_init(&cfg, &vr));
    ESP_ERROR_CHECK(esp_tr_vr_add_command(vr, 1, "kapıyı aç"));   // "open the door"
    ESP_ERROR_CHECK(esp_tr_vr_start(vr));
}
```

The callback runs on the recognition task. Keep it short and move slow work to another task, or audio will be dropped.

**Arduino IDE** is not supported, because the component depends on ESP-DL through the ESP-IDF component manager.

## How it works

```mermaid
flowchart LR
    A[INMP441<br/>16 kHz audio] --> B[Voice activity<br/>detection]
    B --> C[Log-mel features<br/>240 × 40]
    C --> D[TurkishCtcNet<br/>ESP-DL, int8/int16]
    D --> E[Letter probabilities<br/>60 steps × 31 symbols]
    E --> F[Match against<br/>your commands]
    F --> G[Callback]
```

1. **Listen.** A voice activity detector follows the room noise and marks where speech starts and ends. 300 ms of audio
   before the start is kept so the first sound is not cut off.
2. **Extract features.** Each 10 ms step becomes 40 log-mel energies. Up to 2.4 s of speech forms a `240 × 40` image.
3. **Run the model.** `TurkishCtcNet` is a small convolutional network (440,703 parameters). Every 40 ms it outputs
   probabilities for 29 Turkish letters, a space and the CTC "blank".
4. **Match commands.** Each registered phrase is converted to letters and aligned with those probabilities (Viterbi). Its
   score is compared with the best unconstrained reading and with the runner-up command. Weak or ambiguous matches are
   rejected.

Because the model predicts letters and not whole commands, a new command only needs its text.

## How it was trained

| Step | What happens | Script |
| :--- | :--- | :--- |
| 1. Data | Public Turkish speech corpora plus synthetic command phrases, about 115,000 training clips | [prepare_ctc_data.py](training/prepare_ctc_data.py) |
| 2. Training | CTC loss, 30 epochs, with speed, echo, microphone EQ, noise and SpecAugment augmentation | [train_ctc.py](training/train_ctc.py) |
| 3. Fine-tuning | A few recordings made with the real INMP441 microphone | [finetune_device.py](training/finetune_device.py) |
| 4. Quantization | 8-bit weights and 16-bit activations with ESP-PPQ, exported to `.espdl` | [export_ctc_espdl.py](training/export_ctc_espdl.py) |

Sources are FLEURS, OpenSLR 108, the ISSAI Turkish Speech Corpus and Khan Academy Turkish. Datasets and voice recordings
are not part of this repository; the scripts download the public ones.

### Accuracy

| Measurement | Result |
| :--- | :--- |
| Character error rate, 3,547 test utterances | 24.3% |
| Character error rate, FLEURS only | 22.6% |
| False triggers on non-command speech | 2 of 3,369 utterances |

These numbers come from the float model on a PC. A 24% character error rate is too high for dictation, but matching
against a short command list tolerates many letter errors. On real hardware the system has been tested with **one speaker**,
so expect results to vary with other voices. Details are in the [model card](models/README.md).

### Train or adapt it yourself

Requires Python 3.11 or 3.12 and `ffmpeg`. Run from the repository root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt

python training/prepare_ctc_data.py --fleurs --openslr108 --issai --max-issai-train 25000 \
    --khanacademy --generate-tts-phrases --max-phrases 200
python -u training/train_ctc.py --epochs 30 --batch-size 24 --num-workers 4
python training/export_ctc_espdl.py
```

To adapt it to your voice and microphone, flash [mic_recorder](sample/mic_recorder), then:

```bash
python training/record_device_samples.py      # record commands through the ESP32
python -u training/finetune_device.py      # also needs the prepared dataset above
python training/export_ctc_espdl.py
```

`python training/live_test.py` runs the recognizer on your PC with the live ESP32 microphone, which helps with debugging.

## Repository layout

| Path | Contents |
| :--- | :--- |
| [components/esp_tr_vr](components/esp_tr_vr) | The ESP-IDF component (C API) |
| [models](models) | Trained models and model card |
| [sample/dynamic_commands_demo](sample/dynamic_commands_demo) | Demo: commands from text |
| [sample/mic_recorder](sample/mic_recorder) | Streams microphone audio to the PC |
| [training](training) | Data preparation, training, fine-tuning and export |
| [tests/host](tests/host) | C++ and Python parity tests: `python tests/host/run_parity_test.py` |

In-depth documents, in Turkish: [architecture and API](docs/ARCHITECTURE.md),
[training pipeline](docs/TRAINING_PIPELINE.md), [changelog and lessons learned](docs/CHANGELOG_AND_LESSONS.md).

## License and attribution

You may use, change and redistribute this project, including the code commercially, but **you must give credit**:

- **Code:** [Apache License 2.0](LICENSE). If you distribute the code or a product built on it, include the attribution in
  the [NOTICE](NOTICE) file, for example in your documentation, your source or an "about" screen.
- **Model weights:** [CC BY-NC-SA 4.0](models/LICENSE), **non-commercial**, because part of the training data is
  non-commercial. This license also requires attribution. See the [model card](models/README.md) for sources.

Suggested credit:

> Uses [ESP32 Turkish Speech Commands](https://github.com/ademkivanc/esp32-turkish-speech-commands) by ademkivanc.

This is an independent project and is not affiliated with Espressif.
