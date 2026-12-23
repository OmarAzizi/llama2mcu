"""Read a model and its tokenizer.

Accepts a llama2.c checkpoint (.bin) with its tokenizer (.bin), or a Hugging
Face LlamaForCausalLM directory with its BPE tokenizer.json. Either way the
result is a config dict and float32 tensors in llama2.c's layout.

The llama2.c file formats are from https://github.com/karpathy/llama2.c (MIT).
"""
import json
import os
import struct

import numpy as np

BANNER = "// Generated file. Do not edit.\n"


def read_checkpoint(path):
    """llama2.c checkpoint -> (config, float32 tensors)."""
    data = open(path, "rb").read()
    names = ("dim", "hidden_dim", "n_layers", "n_heads", "n_kv_heads", "vocab_size", "seq_len")
    cfg = dict(zip(names, struct.unpack("<7i", data[:28])))
    shared_classifier = cfg["vocab_size"] > 0  # negative vocab_size means unshared
    cfg["vocab_size"] = abs(cfg["vocab_size"])
    flat = np.frombuffer(data, dtype="<f4", offset=28)

    d, h, L = cfg["dim"], cfg["hidden_dim"], cfg["n_layers"]
    V, S = cfg["vocab_size"], cfg["seq_len"]
    head = d // cfg["n_heads"]
    kv = cfg["n_kv_heads"] * head
    cfg["head_size"], cfg["kv_dim"] = head, kv

    # same order as memory_map_weights() in llama2.c
    layout = [
        ("tok_emb", (V, d)),
        ("rms_att", (L, d)),
        ("wq", (L, d, d)),
        ("wk", (L, kv, d)),
        ("wv", (L, kv, d)),
        ("wo", (L, d, d)),
        ("rms_ffn", (L, d)),
        ("w1", (L, h, d)),
        ("w2", (L, d, h)),
        ("w3", (L, h, d)),
        ("rms_final", (d,)),
        ("rope_cos", (S, head // 2)),
        ("rope_sin", (S, head // 2)),
    ]
    if not shared_classifier:
        layout.append(("wcls", (V, d)))

    tensors, pos = {}, 0
    for name, shape in layout:
        n = int(np.prod(shape))
        tensors[name] = flat[pos:pos + n].reshape(shape)
        pos += n
    if pos != flat.size:
        raise SystemExit(f"{path}: layout uses {pos} floats but file has {flat.size}")
    cfg["shared_classifier"] = shared_classifier
    return cfg, tensors


def read_tokenizer(path, vocab_size):
    """llama2.c tokenizer -> (max piece length, pieces, scores)."""
    data = open(path, "rb").read()
    (max_len,) = struct.unpack_from("<i", data, 0)
    pos, pieces, scores = 4, [], []
    for _ in range(vocab_size):
        score, n = struct.unpack_from("<fi", data, pos)
        pos += 8
        pieces.append(data[pos:pos + n])
        scores.append(score)
        pos += n
    if pos != len(data):
        raise SystemExit(f"{path}: {len(data) - pos} unread bytes; wrong vocab size?")
    return max_len, pieces, scores


def read_safetensors(path):
    """Minimal safetensors reader (BF16, F16, F32); no torch needed."""
    data = open(path, "rb").read()
    (n,) = struct.unpack_from("<Q", data, 0)
    meta = json.loads(data[8:8 + n])
    out = {}
    for name, info in meta.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        raw = data[8 + n + a:8 + n + b]
        if info["dtype"] == "BF16":
            arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif info["dtype"] == "F16":
            arr = np.frombuffer(raw, "<f2").astype(np.float32)
        elif info["dtype"] == "F32":
            arr = np.frombuffer(raw, "<f4").copy()
        else:
            raise SystemExit(f"{name}: unsupported dtype {info['dtype']}")
        out[name] = arr.reshape(info["shape"])
    return out


def read_hf(directory):
    """Hugging Face LlamaForCausalLM directory -> (config, float32 tensors)."""
    c = json.load(open(os.path.join(directory, "config.json")))
    if c.get("model_type") != "llama":
        raise SystemExit(f"{directory}: model_type {c.get('model_type')}, only llama is supported")
    if c.get("rope_scaling") or c.get("attention_bias") or c.get("mlp_bias") or c.get("hidden_act") != "silu":
        raise SystemExit(f"{directory}: unsupported option in config.json")
    cfg = {"dim": c["hidden_size"], "hidden_dim": c["intermediate_size"],
           "n_layers": c["num_hidden_layers"], "n_heads": c["num_attention_heads"],
           "n_kv_heads": c.get("num_key_value_heads", c["num_attention_heads"]),
           "vocab_size": c["vocab_size"], "seq_len": c["max_position_embeddings"],
           "rms_eps": c["rms_norm_eps"], "rope_theta": c.get("rope_theta", 10000.0),
           "shared_classifier": bool(c.get("tie_word_embeddings"))}
    d, L, H, KV = cfg["dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"]
    head = d // H
    cfg["head_size"], cfg["kv_dim"] = head, KV * head
    w = read_safetensors(os.path.join(directory, "model.safetensors"))

    def unpermute(m, heads):
        # HF rotates pairs (i, i + head/2); llama2.c rotates (2i, 2i + 1)
        rows, cols = m.shape
        return m.reshape(heads, 2, rows // heads // 2, cols).transpose(0, 2, 1, 3).reshape(rows, cols)

    def layers(fmt, fn=lambda m: m):
        return np.stack([fn(w[fmt.format(i)]) for i in range(L)])

    t = {
        "tok_emb": w["model.embed_tokens.weight"],
        "rms_att": layers("model.layers.{}.input_layernorm.weight"),
        "wq": layers("model.layers.{}.self_attn.q_proj.weight", lambda m: unpermute(m, H)),
        "wk": layers("model.layers.{}.self_attn.k_proj.weight", lambda m: unpermute(m, KV)),
        "wv": layers("model.layers.{}.self_attn.v_proj.weight"),
        "wo": layers("model.layers.{}.self_attn.o_proj.weight"),
        "rms_ffn": layers("model.layers.{}.post_attention_layernorm.weight"),
        "w1": layers("model.layers.{}.mlp.gate_proj.weight"),
        "w2": layers("model.layers.{}.mlp.down_proj.weight"),
        "w3": layers("model.layers.{}.mlp.up_proj.weight"),
        "rms_final": w["model.norm.weight"],
    }
    if not cfg["shared_classifier"]:
        t["wcls"] = w["lm_head.weight"]
    return cfg, t


def read_hf_tokenizer(path, vocab_size):
    """BPE tokenizer.json -> (max piece length, pieces, scores, unk id).

    A token's score is minus the rank of the merge that creates it, so merging
    the best-scoring adjacent pair reproduces BPE's merge order.
    """
    t = json.load(open(path))
    m = t["model"]
    if m["type"] != "BPE":
        raise SystemExit(f"{path}: {m['type']} tokenizer, only BPE is supported")
    norm = json.dumps(t.get("normalizer"))
    if "Prepend" not in norm or "Replace" not in norm or t.get("pre_tokenizer"):
        raise SystemExit(f"{path}: expected a sentencepiece-style BPE (prepend and replace \u2581)")
    vocab = m["vocab"]
    if len(vocab) != vocab_size:
        raise SystemExit(f"{path}: {len(vocab)} tokens, model expects {vocab_size}")
    pieces = [None] * vocab_size
    for tok, i in vocab.items():
        pieces[i] = tok.replace("\u2581", " ").encode()
    scores = [-1e30] * vocab_size
    for rank, merge in enumerate(m["merges"]):
        a, b = merge.split(" ") if isinstance(merge, str) else merge
        i = vocab[a + b]
        scores[i] = max(scores[i], -float(rank))
    unk = vocab.get(m.get("unk_token") or "<unk>", 0)
    return max(len(p) for p in pieces), pieces, scores, unk


def load_model(path):
    """(config, tensors) from a llama2.c .bin or a Hugging Face Llama directory."""
    if os.path.isdir(path):
        cfg, t = read_hf(path)
        cfg["has_rope_tables"] = False
    else:
        cfg, t = read_checkpoint(path)
        cfg.update(rms_eps=1e-5, rope_theta=10000.0, has_rope_tables=True)
    return cfg, t


def load_tokenizer(path, model_path, vocab_size):
    """-> (max piece length, pieces, scores, unk id, end-of-story id)"""
    if path.endswith(".json"):
        max_len, pieces, scores, unk = read_hf_tokenizer(path, vocab_size)
        eos = json.load(open(os.path.join(model_path, "config.json")))["eos_token_id"]
        return max_len, pieces, scores, unk, eos
    max_len, pieces, scores = read_tokenizer(path, vocab_size)
    return max_len, pieces, scores, 0, 1  # llama2.c models end a story with BOS (1)


def f32_literals(a):
    """C99 hex-float literals: exact, no decimal rounding."""
    return [float(v).hex() + "f" for v in np.asarray(a, dtype=np.float32).ravel()]


def write_array(f, ctype, name, literals, per_line=8):
    f.write(f"const {ctype} {name}[{len(literals)}] = {{\n")
    for i in range(0, len(literals), per_line):
        f.write(",".join(literals[i:i + per_line]) + ",\n")
    f.write("};\n\n")


def export_vocab(max_len, pieces, scores, out_dir, unk=0, eos=1):
    # sentencepiece vocabularies keep the raw bytes at ids 3..258 as "<0xHH>"
    byte_tokens = len(pieces) > 258 and all(pieces[b + 3] == b"<0x%02X>" % b for b in range(256))
    for i, p in enumerate(pieces):
        if b"\0" in p:
            raise SystemExit(f"token {i} contains a NUL byte")

    blob, offsets = bytearray(), []
    for p in pieces:
        offsets.append(len(blob))
        blob += p + b"\0"
    if len(blob) > 65535:
        raise SystemExit("vocabulary strings exceed 64 KB; widen vocab_offset")
    if len(pieces) > 65535:
        raise SystemExit("more than 65535 tokens; widen vocab_sorted")
    # strcmp() order: bytes as unsigned char
    order = sorted(range(len(pieces)), key=lambda i: pieces[i])

    with open(os.path.join(out_dir, "vocab.h"), "w") as f:
        f.write(BANNER)
        f.write("#pragma once\n#include <stdint.h>\n\n")
        f.write(f"#define VOCAB_SIZE {len(pieces)}\n")
        f.write(f"#define VOCAB_MAX_TOKEN_LEN {max_len}\n")
        f.write(f"#define VOCAB_EOS {eos}             // the token that ends a story\n")
        if byte_tokens:
            f.write("#define VOCAB_BYTE_TOKENS 1\n")
            f.write("#define VOCAB_BYTE_FIRST 3     // ids 3..258 are the raw bytes 0..255\n")
            f.write("#define VOCAB_BYTE_LAST 258\n\n")
        else:
            f.write("#define VOCAB_BYTE_TOKENS 0     // unknown characters become <unk>\n")
            f.write(f"#define VOCAB_UNK {unk}\n\n")
        f.write("#ifdef __cplusplus\nextern \"C\" {\n#endif\n")
        f.write(f"extern const char vocab_data[{len(blob)}];      // pieces, each NUL-terminated\n")
        f.write("extern const uint16_t vocab_offset[VOCAB_SIZE]; // start of each piece in vocab_data\n")
        f.write("extern const float vocab_score[VOCAB_SIZE];     // merge scores\n")
        f.write("extern const uint16_t vocab_sorted[VOCAB_SIZE]; // token ids in strcmp order\n")
        f.write("#ifdef __cplusplus\n}\n#endif\n")

    with open(os.path.join(out_dir, "vocab.c"), "w") as f:
        f.write(BANNER)
        f.write('#include "vocab.h"\n\n')
        f.write(f"const char vocab_data[{len(blob)}] = {{\n")
        for i in range(0, len(blob), 24):
            f.write(",".join(map(str, blob[i:i + 24])) + ",\n")
        f.write("};\n\n")
        write_array(f, "uint16_t", "vocab_offset", [str(o) for o in offsets], 16)
        write_array(f, "float", "vocab_score", f32_literals(scores))
        write_array(f, "uint16_t", "vocab_sorted", [str(i) for i in order], 16)
    return len(blob) + 8 * len(pieces)
