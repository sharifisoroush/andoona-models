"""
Converts a Hugging Face Whisper fine-tune (safetensors) into the ggml file the phone's
whisper.cpp reads, quantized to Q8_0, with numpy alone: no PyTorch or transformers.

It writes the same file as whisper.cpp's models/convert-h5-to-ggml.py followed by
`quantize ... q8_0`: the same header, mel filters, vocabulary, tensor names, and the same
rule for which tensors are quantized (2-D tensors, except the conv biases and the
positional embeddings).

Usage:
    python convert_whisper_hf_to_ggml.py MODEL_DIR MEL_FILTERS_NPZ OUTPUT_FILE

MODEL_DIR holds config.json, tokenizer.json and model.safetensors.
MEL_FILTERS_NPZ is whisper/assets/mel_filters.npz from github.com/openai/whisper.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

GGML_MAGIC = 0x67676D6C
GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q8_0 = 0, 1, 8
# The header's ftype after quantizing: GGML_QNT_VERSION (2) * 1000 + GGML_FTYPE_MOSTLY_Q8_0 (7).
FTYPE_Q8_0 = 2 * 1000 + 7
QK8_0 = 32

CONV_MAP = {
    "self_attn.k_proj": "attn.key",
    "self_attn.q_proj": "attn.query",
    "self_attn.v_proj": "attn.value",
    "self_attn.out_proj": "attn.out",
    "self_attn_layer_norm": "attn_ln",
    "encoder_attn.q_proj": "cross_attn.query",
    "encoder_attn.v_proj": "cross_attn.value",
    "encoder_attn.out_proj": "cross_attn.out",
    "encoder_attn_layer_norm": "cross_attn_ln",
    "fc1": "mlp.0",
    "fc2": "mlp.2",
    "final_layer_norm": "mlp_ln",
    "encoder.layer_norm.bias": "encoder.ln_post.bias",
    "encoder.layer_norm.weight": "encoder.ln_post.weight",
    "encoder.embed_positions.weight": "encoder.positional_embedding",
    "decoder.layer_norm.bias": "decoder.ln.bias",
    "decoder.layer_norm.weight": "decoder.ln.weight",
    "decoder.embed_positions.weight": "decoder.positional_embedding",
    "decoder.embed_tokens.weight": "decoder.token_embedding.weight",
}

NOT_QUANTIZED = {
    "encoder.conv1.bias",
    "encoder.conv2.bias",
    "encoder.positional_embedding",
    "decoder.positional_embedding",
}

SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": None}


def bytes_to_unicode():
    """GPT-2's byte-to-character table, used to turn vocabulary entries back into bytes."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def read_safetensors(path):
    """Yields (name, float32 array) for every tensor in a safetensors file."""
    with open(path, "rb") as f:
        header_length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_length))
        base = 8 + header_length
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, end = info["data_offsets"]
            f.seek(base + start)
            raw = f.read(end - start)
            dtype = info["dtype"]
            if dtype == "BF16":
                values = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                array = values.view(np.float32)
            elif dtype in SAFETENSORS_DTYPES:
                array = np.frombuffer(raw, dtype=SAFETENSORS_DTYPES[dtype]).astype(np.float32)
            else:
                raise ValueError(f"{name}: unsupported dtype {dtype}")
            yield name, array.reshape(info["shape"])


def ggml_name(hf_name):
    """model.encoder.layers.0.self_attn.k_proj.weight -> encoder.blocks.0.attn.key.weight"""
    parts = hf_name.split(".")[1:]  # drop "model."
    if len(parts) > 1 and parts[1] == "layers":
        parts[1] = "blocks"
        inner = ".".join(parts[3:-1])
        if inner == "encoder_attn.k_proj":
            mapped = "attn.key" if parts[0] == "encoder" else "cross_attn.key"
        else:
            mapped = CONV_MAP[inner]
        return ".".join(parts[:3] + [mapped] + parts[-1:])
    joined = ".".join(parts)
    return CONV_MAP.get(joined, joined)


def quantize_q8_0(data):
    """ggml's reference Q8_0: blocks of 32 values, one fp16 scale then 32 int8 values."""
    blocks = data.astype(np.float32).reshape(-1, QK8_0)
    amax = np.abs(blocks).max(axis=1)
    d = amax / 127.0
    inverse = np.where(d != 0, 1.0 / np.where(d != 0, d, 1), 0.0)
    scaled = blocks * inverse[:, None]
    q = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int8)  # C roundf
    out = np.empty(len(blocks), dtype=[("d", "<f2"), ("qs", "i1", (QK8_0,))])
    out["d"] = d.astype(np.float16)
    out["qs"] = q
    return out.tobytes()


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    model_dir, mel_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

    hparams = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    max_length = hparams.get("max_length") or hparams.get("max_target_positions", 448)
    n_mels = hparams["num_mel_bins"]
    with np.load(mel_path) as f:
        filters = f[f"mel_{n_mels}"].astype(np.float32)

    tokenizer = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    # Only the plain word pieces: whisper.cpp adds the special tokens (<|endoftext|> and the
    # rest) itself, as the official files expect.
    special = {t["content"] for t in tokenizer.get("added_tokens", [])}
    vocab = {k: v for k, v in tokenizer["model"]["vocab"].items() if k not in special}
    byte_decoder = {v: k for k, v in bytes_to_unicode().items()}

    with open(out_path, "wb") as out:
        out.write(struct.pack(
            "<13i", GGML_MAGIC, hparams["vocab_size"], hparams["max_source_positions"], hparams["d_model"],
            hparams["encoder_attention_heads"], hparams["encoder_layers"], int(max_length), hparams["d_model"],
            hparams["decoder_attention_heads"], hparams["decoder_layers"], n_mels, FTYPE_Q8_0, filters.shape[0],
        ))
        out.write(struct.pack("<i", filters.shape[1]))
        out.write(filters.tobytes())

        out.write(struct.pack("<i", len(vocab)))
        for token, _ in sorted(vocab.items(), key=lambda item: item[1]):
            text = bytes(byte_decoder[c] for c in token)
            out.write(struct.pack("<i", len(text)))
            out.write(text)

        written = 0
        for hf_name, data in read_safetensors(model_dir / "model.safetensors"):
            if hf_name == "proj_out.weight":
                continue  # tied to the token embedding
            name = ggml_name(hf_name)
            data = np.squeeze(data)
            if name in ("encoder.conv1.bias", "encoder.conv2.bias"):
                data = data.reshape(data.shape[0], 1)
            n_dims = data.ndim

            if n_dims == 2 and name not in NOT_QUANTIZED and data.shape[-1] % QK8_0 == 0:
                ttype, payload = GGML_TYPE_Q8_0, quantize_q8_0(data)
            elif n_dims < 2 or name in NOT_QUANTIZED:
                ttype, payload = GGML_TYPE_F32, data.astype(np.float32).tobytes()
            else:
                ttype, payload = GGML_TYPE_F16, data.astype(np.float16).tobytes()

            encoded = name.encode("utf-8")
            out.write(struct.pack("<3i", n_dims, len(encoded), ttype))
            for i in range(n_dims):
                out.write(struct.pack("<i", data.shape[n_dims - 1 - i]))
            out.write(encoded)
            out.write(payload)
            written += 1

    print(f"Wrote {written} tensors to {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
