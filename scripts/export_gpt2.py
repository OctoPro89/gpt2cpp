#!/usr/bin/env python3
"""Export OpenAI's GPT-2 weights and tokenizer into the formats the C++ engine reads.

    pip install torch transformers numpy
    python scripts/export_gpt2.py --model gpt2 --out-dir models
      -> models/gpt2_124M.bin        (llm.c fp32 checkpoint, version 3)
      -> models/gpt2_tokenizer.bin   (byte-level BPE vocab + merges)

--model accepts any HuggingFace GPT-2 id: gpt2 (124M), gpt2-medium, gpt2-large, gpt2-xl.

If you only want the weights you can instead download the ready-made llm.c checkpoint
(gpt2_124M.bin from huggingface.co/datasets/karpathy/llmc-starter-pack): the C++ loader reads it as-is.
You still need the tokenizer file from this script, because llm.c's own tokenizer file is decode-only.

The core functions (write_checkpoint / write_tokenizer) only need numpy, so they can be tested without
torch; see tests/test_export.py.
"""
import argparse
import json
import os
import struct

import numpy as np

CKPT_MAGIC = 20240326
CKPT_VERSION_FP32 = 3
TOK_MAGIC = 0x47505432  # 'GPT2'


def pad_vocab(v: int, multiple: int = 128) -> int:
    return (v + multiple - 1) // multiple * multiple


def write_checkpoint(path: str, cfg: dict, sd: dict) -> None:
    """sd uses HuggingFace GPT2LMHeadModel names (transformer.wte.weight, ...) as numpy arrays.

    HF stores attention/MLP weights as Conv1D with shape (in, out); the C++ engine (like llm.c) stores
    linear weights as (out, in), so those matrices are transposed here.
    """
    L, C, V, maxT = cfg["n_layer"], cfg["n_embd"], cfg["vocab_size"], cfg["n_positions"]
    Vp = pad_vocab(V)

    def get(name):
        return np.asarray(sd[name], dtype=np.float32)

    def stack(fmt, transpose=False):
        mats = [get(fmt.format(i)) for i in range(L)]
        if transpose:
            mats = [m.T for m in mats]
        return np.stack(mats)

    wte = np.zeros((Vp, C), dtype=np.float32)
    wte[:V] = get("transformer.wte.weight")
    tensors = [
        wte,
        get("transformer.wpe.weight"),
        stack("transformer.h.{}.ln_1.weight"),
        stack("transformer.h.{}.ln_1.bias"),
        stack("transformer.h.{}.attn.c_attn.weight", transpose=True),   # (L, 3C, C)
        stack("transformer.h.{}.attn.c_attn.bias"),                     # (L, 3C)
        stack("transformer.h.{}.attn.c_proj.weight", transpose=True),   # (L, C, C)
        stack("transformer.h.{}.attn.c_proj.bias"),
        stack("transformer.h.{}.ln_2.weight"),
        stack("transformer.h.{}.ln_2.bias"),
        stack("transformer.h.{}.mlp.c_fc.weight", transpose=True),      # (L, 4C, C)
        stack("transformer.h.{}.mlp.c_fc.bias"),                        # (L, 4C)
        stack("transformer.h.{}.mlp.c_proj.weight", transpose=True),    # (L, C, 4C)
        stack("transformer.h.{}.mlp.c_proj.bias"),
        get("transformer.ln_f.weight"),
        get("transformer.ln_f.bias"),
    ]
    header = np.zeros(256, dtype="<i4")
    header[0] = CKPT_MAGIC
    header[1] = CKPT_VERSION_FP32
    header[2] = maxT
    header[3] = V
    header[4] = L
    header[5] = cfg["n_head"]
    header[6] = C
    header[7] = Vp
    with open(path, "wb") as f:
        f.write(header.tobytes())
        for t in tensors:
            f.write(np.ascontiguousarray(t, dtype="<f4").tobytes())


def bytes_to_unicode() -> dict:
    """GPT-2's reversible byte <-> printable-unicode map (from OpenAI's encoder.py)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def write_tokenizer(path: str, vocab: dict, merges: list, eot_token: int) -> None:
    """vocab: token string (GPT-2 unicode form) -> id.  merges: [(left_str, right_str), ...] in priority order."""
    u2b = {u: b for b, u in bytes_to_unicode().items()}
    n_vocab = len(vocab)
    tokens = [None] * n_vocab
    for tok, idx in vocab.items():
        tokens[idx] = bytes(u2b[ch] for ch in tok) if tok != "<|endoftext|>" else b"<|endoftext|>"
    assert all(t is not None for t in tokens), "vocabulary ids must be contiguous"
    with open(path, "wb") as f:
        f.write(struct.pack("<5I", TOK_MAGIC, 1, n_vocab, len(merges), eot_token))
        for t in tokens:
            f.write(struct.pack("<H", len(t)) + t)
        for left, right in merges:
            f.write(struct.pack("<3I", vocab[left], vocab[right], vocab[left + right]))


def load_merges(merges_txt: str) -> list:
    merges = []
    with open(merges_txt, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or line.startswith("#version"):
                continue
            left, right = line.split(" ")
            merges.append((left, right))
    return merges


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2", help="HuggingFace model id (gpt2, gpt2-medium, gpt2-large, gpt2-xl)")
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from transformers import GPT2LMHeadModel

    os.makedirs(args.out_dir, exist_ok=True)
    model = GPT2LMHeadModel.from_pretrained(args.model)
    cfg = {k: getattr(model.config, k) for k in ("n_layer", "n_head", "n_embd", "n_positions", "vocab_size")}
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    approx_m = round(sum(v.size for v in sd.values()) / 1e6)
    ckpt = os.path.join(args.out_dir, f"gpt2_{'124M' if args.model == 'gpt2' else args.model.replace('gpt2-', '')}.bin")
    write_checkpoint(ckpt, cfg, sd)
    print(f"wrote {ckpt}  ({cfg}, ~{approx_m}M params)")

    with open(hf_hub_download(args.model, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    merges = load_merges(hf_hub_download(args.model, "merges.txt"))
    tok_path = os.path.join(args.out_dir, "gpt2_tokenizer.bin")
    write_tokenizer(tok_path, vocab, merges, eot_token=vocab["<|endoftext|>"])
    print(f"wrote {tok_path}  ({len(vocab)} tokens, {len(merges)} merges)")


if __name__ == "__main__":
    main()
