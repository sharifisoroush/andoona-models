# Andoona AI models

Model files that the Andoona AI app downloads when a user asks for them. They are published here
because they are not available elsewhere in the format the app needs. The files themselves are
attached to this repository's [releases](../../releases).

## Pashto speech: `ggml-small-pashto-q8_0.bin`

Pashto speech recognition for on-device dictation with [whisper.cpp](https://github.com/ggml-org/whisper.cpp).

| | |
|---|---|
| Source model | [mibarhim/whisper-small-pashto](https://huggingface.co/mibarhim/whisper-small-pashto) by mibarhim |
| Base model | [openai/whisper-small](https://huggingface.co/openai/whisper-small) (MIT licence) |
| Licence | Apache License 2.0, as the source model (see [LICENSE](LICENSE)) |
| Format | whisper.cpp ggml, 8-bit quantised (Q8_0) |
| Size | 264,464,607 bytes |
| SHA-256 | `9f8318449db99ec9f4b58dd5db4b40ff9b7ded1a832cb22d3b0f2c23be032a79` |

### Changes from the source model

The weights were converted from the source model's `model.safetensors` to whisper.cpp's ggml
format with [`convert_whisper_hf_to_ggml.py`](convert_whisper_hf_to_ggml.py), and the
two-dimensional weight matrices were quantised to 8 bits (Q8_0). No training or other changes
were made. The source model's reported word error rate on Common Voice is about 28–33%; the
quantised file performs about the same.

To reproduce it:

```
python convert_whisper_hf_to_ggml.py <folder with the source model files> mel_filters.npz ggml-small-pashto-q8_0.bin
```

where `mel_filters.npz` comes from [openai/whisper](https://github.com/openai/whisper/tree/main/whisper/assets).
