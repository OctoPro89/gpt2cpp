#!/usr/bin/env python3
"""Offline end-to-end test of the weight/tokenizer export (numpy only, no torch, no network).

Builds a random model in HuggingFace GPT-2 layout, exports it, then checks that the C++ engine's logits match
an independent numpy implementation of HuggingFace's GPT-2 forward pass. This validates the weight
transposes, the qkv/head layout, vocab padding and the checkpoint header.

    python tests/test_export.py build/gpt2
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import export_gpt2 as ex  # noqa: E402


def ln(x, w, b, eps=1e-5):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_new(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def hf_forward(sd, cfg, ids):
    """Reference GPT-2 forward in HF conventions (Conv1D: y = x @ W + b with W of shape (in, out))."""
    C, H, L = cfg["n_embd"], cfg["n_head"], cfg["n_layer"]
    T = len(ids)
    x = sd["transformer.wte.weight"][ids] + sd["transformer.wpe.weight"][:T]
    mask = np.tril(np.ones((T, T), dtype=bool))
    for i in range(L):
        p = f"transformer.h.{i}."
        h = ln(x, sd[p + "ln_1.weight"], sd[p + "ln_1.bias"])
        qkv = h @ sd[p + "attn.c_attn.weight"] + sd[p + "attn.c_attn.bias"]
        q, k, v = np.split(qkv, 3, axis=-1)
        sp = lambda t: t.reshape(T, H, C // H).transpose(1, 0, 2)
        q, k, v = sp(q), sp(k), sp(v)
        att = q @ k.transpose(0, 2, 1) / np.sqrt(C // H)
        att = np.where(mask, att, -np.inf)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        a = (att @ v).transpose(1, 0, 2).reshape(T, C)
        x = x + a @ sd[p + "attn.c_proj.weight"] + sd[p + "attn.c_proj.bias"]
        h = ln(x, sd[p + "ln_2.weight"], sd[p + "ln_2.bias"])
        m = gelu_new(h @ sd[p + "mlp.c_fc.weight"] + sd[p + "mlp.c_fc.bias"])
        x = x + m @ sd[p + "mlp.c_proj.weight"] + sd[p + "mlp.c_proj.bias"]
    x = ln(x, sd["transformer.ln_f.weight"], sd["transformer.ln_f.bias"])
    return x[-1] @ sd["transformer.wte.weight"].T


def fake_hf_state_dict(cfg, rng):
    C, L, V, P = cfg["n_embd"], cfg["n_layer"], cfg["vocab_size"], cfg["n_positions"]
    r = lambda *s: rng.normal(0, 0.15, s).astype(np.float32)
    sd = {"transformer.wte.weight": r(V, C), "transformer.wpe.weight": r(P, C),
          "transformer.ln_f.weight": 1 + r(C), "transformer.ln_f.bias": r(C)}
    for i in range(L):
        p = f"transformer.h.{i}."
        sd.update({p + "ln_1.weight": 1 + r(C), p + "ln_1.bias": r(C), p + "ln_2.weight": 1 + r(C), p + "ln_2.bias": r(C),
                   p + "attn.c_attn.weight": r(C, 3 * C), p + "attn.c_attn.bias": r(3 * C),
                   p + "attn.c_proj.weight": r(C, C), p + "attn.c_proj.bias": r(C),
                   p + "mlp.c_fc.weight": r(C, 4 * C), p + "mlp.c_fc.bias": r(4 * C),
                   p + "mlp.c_proj.weight": r(4 * C, C), p + "mlp.c_proj.bias": r(C)})
    return sd


def test_weights(engine, d):
    rng = np.random.default_rng(0)
    cfg = dict(n_layer=3, n_head=4, n_embd=32, n_positions=24, vocab_size=300)  # 300 -> padded to 384
    sd = fake_hf_state_dict(cfg, rng)
    ckpt = os.path.join(d, "m.bin")
    ex.write_checkpoint(ckpt, cfg, sd)
    info = subprocess.run([engine, "info", "--model", ckpt], capture_output=True, text=True, check=True).stdout
    assert "padded_vocab_size  384" in info and "layers             3" in info, info
    worst = 0.0
    for n in (1, 2, 7, 20):
        ids = rng.integers(0, cfg["vocab_size"], n).tolist()
        ref = hf_forward(sd, cfg, ids)
        out = subprocess.run([engine, "logits", "--model", ckpt, "--tokens", ",".join(map(str, ids)), "--top", "5"],
                             capture_output=True, text=True, check=True).stdout.split("\n")
        top = [(int(a), float(b)) for a, b in (r.split() for r in out if r.strip())]
        assert [t for t, _ in top] == list(np.argsort(-ref)[:5]), (n, top, np.argsort(-ref)[:5])
        worst = max(worst, max(abs(l - ref[i]) for i, l in top))
    print(f"  weights: C++ logits match numpy HF-reference, worst abs error {worst:.2e}")
    assert worst < 1e-3


def test_tokenizer(engine, d):
    """Build a tiny GPT-2-style vocab.json/merges.txt (byte-level unicode form) and check the C++ BPE matches a
    straightforward Python BPE implementation."""
    b2u = ex.bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}  # ids 0..255 in byte order
    merge_pairs = [("t", "h"), ("th", "e"), ("Ġ", "t"), ("Ġt", "h"), ("Ġth", "e"), ("i", "n"), ("in", "g"), ("Ġ", "a"), ("e", "r")]
    merges = []
    for a, b in merge_pairs:
        merges.append((a, b))
        vocab[a + b] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    eot = vocab["<|endoftext|>"]
    tok_path = os.path.join(d, "tok.bin")
    ex.write_tokenizer(tok_path, vocab, merges, eot)

    def py_bpe(word_bytes):
        parts = [b2u[b] for b in word_bytes]
        ranks = {m: i for i, m in enumerate(merges)}
        while len(parts) > 1:
            cand = [(ranks[(parts[i], parts[i + 1])], i) for i in range(len(parts) - 1) if (parts[i], parts[i + 1]) in ranks]
            if not cand:
                break
            _, i = min(cand)
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return [vocab[p] for p in parts]

    import re
    pat = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")
    text = "the thing is singing in the other area, and there's 42 of them!\n  Another   line"
    expect = []
    for piece in pat.findall(text):
        expect += py_bpe(piece.encode())
    inp, out = os.path.join(d, "in.txt"), os.path.join(d, "out.bin")
    open(inp, "w").write(text)
    subprocess.run([engine, "tokenize", "--tokenizer", tok_path, "--input", inp, "--output", out], check=True, capture_output=True)
    raw = open(out, "rb").read()
    n = int(np.frombuffer(raw[8:12], dtype="<i4")[0])
    got = np.frombuffer(raw[1024:1024 + 2 * n], dtype="<u2").astype(int).tolist()
    assert got[0] == eot and got[1:] == expect, (got[1:20], expect[:20])
    print(f"  tokenizer: C++ BPE == Python reference on {len(expect)} tokens (merges applied: {len(set(expect) - set(range(256)))} distinct)")


if __name__ == "__main__":
    engine = sys.argv[1] if len(sys.argv) > 1 else "build/gpt2"
    with tempfile.TemporaryDirectory() as d:
        test_weights(engine, d)
        test_tokenizer(engine, d)
    print("export tests passed")
