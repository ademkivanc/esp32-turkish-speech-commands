# Model card

| Model | Files | Input → output | Parameters | Size on device |
| :--- | :--- | :--- | :--- | :--- |
| **TurkishCtcNet** | `turkish_ctc.{espdl,onnx,pt}` | `240×40` log-mel → `60×31` CTC logits | 440,703 | 502 KB (`w8a16`) |

`.espdl` runs on the ESP32-S3, `.onnx` is the float export and `.pt` is the PyTorch checkpoint used for fine-tuning.

## Intended use

Offline recognition of short Turkish voice commands on ESP32-S3. It is an acoustic model for command
matching; it is not accurate enough for free dictation. Do not use it for safety-critical control.

## Evaluation (float model, on PC)

| Test set | Utterances | Character error rate |
| :--- | ---: | ---: |
| ISSAI | 2,545 | 27.5% |
| Khan Academy Turkish | 550 | 15.7% |
| FLEURS `tr_tr` | 148 | 22.6% |
| OpenSLR 108 (MediaSpeech) | 126 | 27.0% |
| Synthetic commands (TTS) | 178 | not comparable |
| **All** | **3,547** | **24.3%** |

- **False accepts:** 2 of 3,369 non-command utterances (first 2.4 s of each) triggered one of the demo commands.
- **Commands:** 43 of 43 synthetic test clips matched. They use the same two TTS voices as the training set, so this
  says little about new speakers.
- **Real microphone:** tested with one speaker only. Accuracy for other voices, rooms and distances is unknown.

## Training data

No audio is distributed with this repository.

| Source | Published license |
| :--- | :--- |
| [FLEURS `tr_tr`](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0 |
| [OpenSLR 108 (MediaSpeech)](https://www.openslr.org/108/) | CC BY 4.0 |
| [ISSAI Turkish Speech Corpus](https://huggingface.co/datasets/issai/Turkish_Speech_Corpus) | MIT |
| [khanacademy-turkish](https://huggingface.co/datasets/ysdede/khanacademy-turkish) | Tagged CC BY-SA 3.0; its card states Khan Academy content is CC BY-NC-SA 3.0 |
| Synthetic phrases | Generated with `edge-tts` |
| INMP441 recordings | Private, one speaker |

## License

Weights: [CC BY-NC-SA 4.0](LICENSE), chosen because part of the training data is non-commercial. For commercial use,
retrain without that source and check the terms of every remaining source yourself.
