"""Compile a Llama-family language model to C for the STM32U585.

MODEL is a llama2.c checkpoint (.bin) with its tokenizer (.bin), or a Hugging
Face Llama directory with its tokenizer.json."""
import argparse
import collections

from . import codegen, passes
from .frontend import export_vocab, load_model, load_tokenizer
from .ir import build_llama


def main():
    ap = argparse.ArgumentParser(prog="python3 -m compiler", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=256, help="context length")
    ap.add_argument("--kernel", choices=("plain", "smlad", "cmsis"), default="smlad")
    ap.add_argument("--calib", help="cmsis: file of 'CALIB <tensor> <max accumulator>' lines")
    ap.add_argument("--rows", type=int, default=2, help="smlad: rows per pass")
    ap.add_argument("--unroll", type=int, default=4, help="smlad: weight words per loop iteration")
    ap.add_argument("--no-cse", action="store_true", help="keep repeated quantization")
    ap.add_argument("--generic-kernel", action="store_true",
                    help="smlad: one kernel for all matrix widths, instead of one per width")
    ap.add_argument("--kv", choices=("f32", "fp16", "int8"), default="f32", help="number format of the KV cache")
    ap.add_argument("--weight-bits", type=int, choices=(8, 4), default=8, help="bits per weight in the matrices")
    ap.add_argument("--block", type=int, default=32, help="4-bit weights: how many weights of a row share a scale")
    ap.add_argument("--ram-weights-kb", type=float, default=0, help="KB of weights to copy to RAM")
    ap.add_argument("--spare", action="store_true", help="put weights that do not stay in RAM into spare flash")
    ap.add_argument("--dump-ir", action="store_true")
    a = ap.parse_args()

    cfg, t = load_model(a.model)
    if a.weight_bits == 4 and (a.kernel == "cmsis" or a.generic_kernel):
        ap.error("--weight-bits 4 works with --kernel smlad or plain")
    if a.kv == "int8" and cfg["head_size"] % 4:
        ap.error(f"--kv int8 needs a head size that is a multiple of 4, not {cfg['head_size']}")
    g = build_llama(cfg, t)
    report = [f"model {a.model}: " + ", ".join(f"{k}={cfg[k]}" for k in ("dim", "hidden_dim", "n_layers",
              "n_heads", "n_kv_heads", "vocab_size")), f"graph: {len(g.ops)} operations"]

    passes.quantize(g, a.weight_bits, a.block)
    n_q = sum(op.kind == "quantize" for op in g.ops)
    removed = 0 if a.no_cse else passes.cse(g)
    weights = "int8 weights" if a.weight_bits == 8 else f"4-bit weights with a scale per {a.block}"
    report.append(f"quantize: {weights}, int16 activations; {n_q} vector quantizations, "
                  f"{removed} removed as repeats" + (" (cse off)" if a.no_cse else ""))
    calib = None
    if a.kernel == "cmsis":
        if not a.calib:
            ap.error("--kernel cmsis needs --calib")
        calib = {l.split()[1]: int(l.split()[2]) for l in open(a.calib) if l.startswith("CALIB ")}
    passes.select_kernels(g, a.kernel, a.rows, a.unroll, calib=calib, generic=a.generic_kernel)
    kinds = collections.Counter((op.attrs["W"].cols, op.attrs["kernel"]) for op in g.ops if op.kind == "qmatvec")
    report.append("kernels: " + ", ".join(f"{codegen.kernel_name(c, k)} x{n}" for (c, k), n in kinds.items()))
    if calib:
        shifts = collections.Counter(op.attrs["shift"] for op in g.ops if op.kind == "qmatvec")
        report.append("cmsis right shifts (bits: matrices): " + ", ".join(f"{k}: {v}" for k, v in sorted(shifts.items())))
    placed = passes.place_weights(g, int(a.ram_weights_kb * 1024))
    spare = passes.place_spare(g) if a.spare else []
    plan = passes.plan_memory(g, a.kv)
    plan["ctx"] = a.ctx
    if a.kv == "int8":  # with a float scale per key/value head
        kv = 2 * cfg["n_layers"] * a.ctx * (cfg["kv_dim"] + 4 * cfg["n_kv_heads"])
    else:
        kv = 2 * cfg["n_layers"] * a.ctx * cfg["kv_dim"] * (4 if a.kv == "f32" else 2)
    flash = sum(x.flash_bytes() for x in g.tensors.values())
    kv_type = {"f32": "float32", "fp16": "float16", "int8": "int8"}[a.kv]
    report.append(f"RAM plan: {plan['f32_floats']} floats + {plan['q16_ints']} int16 = {plan['bytes']} bytes "
                  f"of buffers; KV cache {kv} bytes ({kv_type}, context {a.ctx}); "
                  f"weights in RAM {placed} bytes")
    report.append(f"flash: {flash} bytes of weights and scales, "
                  f"{sum(x.data.size for x in g.tensors.values())} parameters in matrices")
    if a.spare:
        left = sum(x.flash_bytes() for x in g.tensors.values() if not x.spare and not x.in_ram)
        report.append(f"spare flash: {sum(spare)} bytes ({', '.join(str(n) for n in spare)} per region); "
                      f"{left} bytes of weights stay in the sketch next to those copied to RAM")
    if a.dump_ir:
        print(g.dump())
    codegen.emit(g, t, plan, a.out, report, a.kernel)
    max_len, pieces, scores, unk, eos = load_tokenizer(a.tokenizer, a.model, cfg["vocab_size"])
    export_vocab(max_len, pieces, scores, a.out, unk, eos)
    print(f"{a.out}:")
    for line in report:
        print("  " + line)


if __name__ == "__main__":
    main()
