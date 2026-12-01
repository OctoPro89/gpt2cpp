#!/usr/bin/env python3
"""Compare the C++ engine against HuggingFace transformers on a real GPT-2 checkpoint.

    python scripts/verify_against_hf.py --model gpt2 --engine build/gpt2 --weights models/gpt2_124M.bin \
        --tokenizer-bin models/gpt2_tokenizer.bin

Checks (1) next-token logits for a prompt and (2) that the C++ BPE tokenizer produces the same ids as
HuggingFace's GPT2Tokenizer (via `gpt2 tokenize`).
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! I'm testing   spacing, numbers like 12345, and unicode: café, 你好.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokenizer-bin", required=True)
    args = ap.parse_args()

    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(args.model)
    model = GPT2LMHeadModel.from_pretrained(args.model).eval()
    ok = True
    for text in PROMPTS:
        ids = tok.encode(text)
        # -- tokenizer check
        with tempfile.TemporaryDirectory() as d:
            txt, out = os.path.join(d, "in.txt"), os.path.join(d, "out.bin")
            with open(txt, "w", encoding="utf-8") as f:
                f.write(text)
            subprocess.run([args.engine, "tokenize", "--tokenizer", args.tokenizer_bin, "--input", txt, "--output", out],
                           check=True, capture_output=True)
            raw = open(out, "rb").read()
            n = struct.unpack("<i", raw[8:12])[0]
            cpp_ids = list(np.frombuffer(raw[1024:1024 + 2 * n], dtype="<u2").astype(int))[1:]  # drop leading <|endoftext|>
        tok_ok = cpp_ids == ids
        # -- logits check
        with torch.no_grad():
            ref = model(torch.tensor([ids])).logits[0, -1].numpy()
        res = subprocess.run([args.engine, "logits", "--model", args.weights, "--tokens", ",".join(map(str, ids)), "--top", "5"],
                             check=True, capture_output=True, text=True).stdout.split("\n")
        top = [(int(a), float(b)) for a, b in (r.split() for r in res if r.strip())]
        ref_top = np.argsort(-ref)[:5]
        logit_err = max(abs(l - ref[i]) for i, l in top)
        logits_ok = [t for t, _ in top] == list(ref_top) and logit_err < 1e-2
        print(f"{'OK ' if tok_ok and logits_ok else 'BAD'} tokenizer_match={tok_ok} top5_match={logits_ok} "
              f"max_logit_err={logit_err:.2e}  {text[:40]!r}")
        ok &= tok_ok and logits_ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
