#!/usr/bin/env python3
"""Export a llama2.c checkpoint to C arrays for the hand-written engine.

Formats: f32 (laptop only, 1 MB), fp16 (uint16 bit patterns), q8 (int8 with one
float scale per row).

usage: export.py --model stories260K.bin --tokenizer tok512.bin --format q8 --out DIR
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from compiler.frontend import (BANNER, export_vocab, f32_literals, read_checkpoint,  # noqa: E402
                               read_tokenizer, write_array)

MATRICES = ("tok_emb", "wq", "wk", "wv", "wo", "w1", "w2", "w3")
FLOAT_TABLES = ("rms_att", "rms_ffn", "rms_final")


def export_weights(cfg, t, fmt, ctx, out_dir):
    if ctx > cfg["seq_len"]:
        raise SystemExit(f"--ctx {ctx} exceeds the trained context {cfg['seq_len']}")
    matrices = list(MATRICES) + ([] if cfg["shared_classifier"] else ["wcls"])
    for name in list(t):
        if not np.all(np.isfinite(t[name])):
            raise SystemExit(f"{name} has non-finite values")

    report = []
    if fmt == "f32":
        wtype, encode = "float", f32_literals
    elif fmt == "fp16":
        wtype = "uint16_t"

        def encode(a):
            a = np.asarray(a, dtype=np.float32).ravel()
            half = a.astype("<f2")  # round to nearest even
            if not np.all(np.isfinite(half)):
                raise SystemExit("a weight overflows half precision")
            return [f"0x{v:04x}" for v in half.view("<u2")]

        for name in matrices:
            a = t[name].ravel()
            err = np.abs(a.astype("<f2").astype(np.float32) - a)
            report.append(f"//   {name:8s} max |w| {np.abs(a).max():.4f}, "
                          f"max rounding error {err.max():.3e}")
    elif fmt == "q8":
        wtype, scales = "int8_t", {}
        for name in matrices:  # symmetric, one scale per output row
            a = t[name].reshape(-1, t[name].shape[-1]).astype(np.float64)
            peak = np.abs(a).max(axis=1, keepdims=True)
            scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
            q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
            scales[name] = scale.ravel()
            t[name] = q
            err = np.abs(q * scale.astype(np.float64) - a)
            report.append(f"//   {name:8s} max |w| {peak.max():.4f}, "
                          f"max rounding error {err.max():.3e}")

        def encode(a):
            return [str(v) for v in a.ravel()]
    else:
        raise SystemExit(f"unknown format {fmt}")

    with open(os.path.join(out_dir, "weights.h"), "w") as f:
        f.write(BANNER)
        f.write("#pragma once\n#include <stdint.h>\n\n")
        for key, macro in (("dim", "DIM"), ("hidden_dim", "HIDDEN_DIM"), ("n_layers", "N_LAYERS"),
                           ("n_heads", "N_HEADS"), ("n_kv_heads", "N_KV_HEADS"),
                           ("vocab_size", "VOCAB_SIZE"), ("seq_len", "SEQ_LEN"),
                           ("head_size", "HEAD_SIZE"), ("kv_dim", "KV_DIM")):
            f.write(f"#define MODEL_{macro} {cfg[key]}\n")
        f.write(f"#define MODEL_ROPE_LEN {ctx}  // positions in the RoPE tables\n")
        f.write(f"#define MODEL_SHARED_CLASSIFIER {int(cfg['shared_classifier'])}\n")
        f.write(f"#define MODEL_WEIGHT_{fmt.upper()} 1\n")
        f.write(f"#define MODEL_WEIGHT_FORMAT \"{fmt}\"\n\n")
        f.write(f"typedef {wtype} model_w_t;  // storage type of the weight matrices\n\n")
        f.write("#ifdef __cplusplus\nextern \"C\" {\n#endif\n")
        for name in matrices:
            f.write(f"extern const model_w_t w_{name}[{t[name].size}];\n")
            if fmt == "q8":
                f.write(f"extern const float s_{name}[{scales[name].size}];  // scale per row\n")
        for name in FLOAT_TABLES:
            f.write(f"extern const float w_{name}[{t[name].size}];\n")
        n_rope = ctx * (cfg["head_size"] // 2)
        f.write(f"extern const float w_rope_cos[{n_rope}];\n")
        f.write(f"extern const float w_rope_sin[{n_rope}];\n")
        f.write("#ifdef __cplusplus\n}\n#endif\n")

    total_bytes = 0
    with open(os.path.join(out_dir, "weights.c"), "w") as f:
        f.write(BANNER)
        if report:
            f.write("// Rounding per tensor:\n" + "\n".join(report) + "\n")
        f.write('#include "weights.h"\n\n')
        if fmt == "q8":
            f.write("#if LLAMA_WRAM  // .data: copied from flash to RAM before main()\n"
                    "#define HOT_WEIGHTS __attribute__((aligned(4), section(\".data.weights\")))\n"
                    "#else\n#define HOT_WEIGHTS __attribute__((aligned(4)))\n#endif\n\n")
        for name in matrices:
            lits = encode(t[name])
            if fmt == "q8":  # word-aligned for the SMLAD kernel; tok_emb stays in flash (RAM is 256 KB)
                f.write("__attribute__((aligned(4)))\n" if name == "tok_emb" else "HOT_WEIGHTS\n")
            write_array(f, "model_w_t", f"w_{name}", lits, 32 if fmt == "q8" else 8)
            total_bytes += len(lits) * {"f32": 4, "fp16": 2, "q8": 1}[fmt]
            if fmt == "q8":
                write_array(f, "float", f"s_{name}", f32_literals(scales[name]))
                total_bytes += scales[name].size * 4
        for name in FLOAT_TABLES:
            lits = f32_literals(t[name])
            write_array(f, "float", f"w_{name}", lits)
            total_bytes += len(lits) * 4
        for name in ("rope_cos", "rope_sin"):
            lits = f32_literals(t[name][:ctx])
            write_array(f, "float", f"w_{name}", lits)
            total_bytes += len(lits) * 4
    return total_bytes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--format", choices=("f32", "fp16", "q8"), required=True)
    ap.add_argument("--ctx", type=int, default=256, help="positions to keep in the RoPE tables")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg, tensors = read_checkpoint(args.model)
    max_len, pieces, scores = read_tokenizer(args.tokenizer, cfg["vocab_size"])
    os.makedirs(args.out, exist_ok=True)
    wbytes = export_weights(cfg, tensors, args.format, args.ctx, args.out)
    export_vocab(max_len, pieces, scores, args.out)
    print(f"{args.out}: {args.format}, {wbytes} bytes of weights")


if __name__ == "__main__":
    main()
