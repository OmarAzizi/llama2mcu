"""Emit C: weights.h, weights.c and forward.c, which implements runtime/llama.h
with one kernel per (columns, variant) and llama_forward() as straight-line code."""
import os

import numpy as np

from .frontend import BANNER, f32_literals, write_array
from .passes import SPARE_REGIONS

HERE = os.path.dirname(os.path.abspath(__file__))


def kernel_name(cols, kernel):
    family, r, u = kernel
    if family == "cmsis":
        return "arm_nn_vec_mat_mult_t_s16"
    if family == "smlad-any":
        return f"mv_smlad_r{r}u{u}_any"
    if family == "plain4":
        return f"mv_plain4_b{u}_c{cols}"
    if family == "smlad4":
        return f"mv_smlad4_r{r}b{u}_c{cols}"
    return f"mv_plain_c{cols}" if family == "plain" else f"mv_smlad_r{r}u{u}_c{cols}"


def emit_kernel4(cols, kernel):
    """4-bit weights: an integer dot product per block of weights, then the block
    sums are scaled and added as floats."""
    family, R, B = kernel
    sig = (f"__attribute__((noinline)) static void {kernel_name(cols, kernel)}(float *restrict out, "
           "const uint8_t *restrict w,\n        const uint16_t *restrict scale, "
           "const int16_t *restrict vq, float from_int, int rows)")
    blocks, stride = cols // B, cols // 2  # per row: scales, bytes of weights
    if family == "plain4":
        return "\n".join([
            f"{sig} {{",
            f"    for (int r = 0; r < rows; r++, w += {stride}, scale += {blocks}) {{",
            "        float sum = 0.0f;",
            f"        for (int b = 0; b < {blocks}; b++) {{",
            "            int32_t acc = 0;",
            f"            for (int j = b * {B}; j < (b + 1) * {B}; j += 8)",
            "                for (int i = 0; i < 4; i++)",
            "                    acc += (int8_t)(w[j / 2 + i] << 4) * vq[j + i] "
            "+ (int8_t)(w[j / 2 + i] & 0xF0) * vq[j + 4 + i];",
            "            sum += (float)acc * (float)((const scale_t *)scale)[b];",
            "        }",
            "        SUM_DONE(out[r], sum, from_int);",
            "    }", "}", ""])
    rows = range(R)
    step = ("uint32_t v02 = *vp++, v13 = *vp++, v46 = *vp++, v57 = *vp++"
            + "".join(f", x{i} = *w{i}++" for i in rows) + "; "
            + " ".join(f"c{i} = dot4(x{i}, v02, v13, v46, v57, c{i});" for i in rows))
    c = [f"{sig} {{", f"    for (int r = 0; r < rows; r += {R}, w += {R * stride}, scale += {R * blocks}) {{",
         "        const word_t *vp = (const word_t *)vq" +
         "".join(f", *w{i} = (const word_t *)(w + {i * stride})" for i in rows) + ";",
         "        const scale_t *s = (const scale_t *)scale;",
         "        float " + ", ".join(f"a{i} = 0.0f" for i in rows) + ";",
         f"        for (int b = 0; b < {blocks}; b++) {{",
         "            int32_t " + ", ".join(f"c{i} = 0" for i in rows) + ";"]
    c += [f"            {{ {step} }}"] * (B // 8)
    c += [f"            a{i} += (float)c{i} * (float)s[{i * blocks} + b];" for i in rows]
    c.append("        }")
    c += [f"        SUM_DONE(out[r + {i}], a{i}, from_int);" for i in rows]
    return "\n".join(c + ["    }", "}", ""])


def emit_kernel(cols, kernel):
    family, R, U = kernel
    if family.endswith("4"):
        return emit_kernel4(cols, kernel)
    sig = (f"__attribute__((noinline)) static void {kernel_name(cols, kernel)}(float *restrict out, "
           "const int8_t *restrict w,\n        const float *restrict scale, "
           "const int16_t *restrict vq, float from_int, int rows)")
    if family == "plain":
        return (f"{sig} {{\n    for (int r = 0; r < rows; r++, w += {cols}) {{\n        int32_t acc = 0;\n"
                f"        for (int j = 0; j < {cols}; j++) acc += w[j] * vq[j];\n"
                "        ACC_DONE(out[r], acc, scale[r] * from_int);\n    }\n}\n")
    rows = range(R)
    if family == "smlad-any":  # noclone, or GCC makes a copy per call site with the width folded in
        step = ("uint32_t v02 = *vp++, v13 = *vp++" + "".join(f", x{i} = *w{i}++" for i in rows) + "; "
                + " ".join(f"a{i} = SMLAD(SXTB16(x{i}), v02, a{i});" for i in rows) + " "
                + " ".join(f"a{i} = SMLAD(SXTB16_ROR8(x{i}), v13, a{i});" for i in rows))
        c = [sig.replace("noinline", "noinline, noclone").replace("int rows)", "int rows, int cols)") + " {",
             "    const int words = cols / 4;",
             f"    for (int r = 0; r < rows; r += {R}, w += {R} * cols) {{",
             "        const word_t *vp = (const word_t *)vq" +
             "".join(f", *w{i} = (const word_t *)(w + {i} * cols)" for i in rows) + ";",
             "        int32_t " + ", ".join(f"a{i} = 0" for i in rows) + ";",
             f"        for (int j = 0; j < words / {U}; j++) {{"]
        c += [f"            {{ {step} }}"] * U
        c += ["        }", f"        for (int j = 0; j < words % {U}; j++) {{ {step} }}"]
        c += [f"        ACC_DONE(out[r + {i}], a{i}, scale[r + {i}] * from_int);" for i in rows]
        return "\n".join(c + ["    }", "}", ""])
    assert cols % 4 == 0
    words = cols // 4
    step = ("uint32_t v02 = *vp++, v13 = *vp++" + "".join(f", x{i} = *w{i}++" for i in rows) + "; "
            + " ".join(f"a{i} = SMLAD(SXTB16(x{i}), v02, a{i});" for i in rows) + " "
            + " ".join(f"a{i} = SMLAD(SXTB16_ROR8(x{i}), v13, a{i});" for i in rows))
    c = [f"{sig} {{", f"    for (int r = 0; r < rows; r += {R}, w += {R * cols}) {{",
         "        const word_t *vp = (const word_t *)vq" +
         "".join(f", *w{i} = (const word_t *)(w + {i * cols})" for i in rows) + ";",
         "        int32_t " + ", ".join(f"a{i} = 0" for i in rows) + ";"]
    if words // U:
        c.append(f"        for (int j = 0; j < {words // U}; j++) {{")
        c += [f"            {{ {step} }}"] * U
        c.append("        }")
    c += [f"        {{ {step} }}"] * (words % U)
    c += [f"        ACC_DONE(out[r + {i}], a{i}, scale[r + {i}] * from_int);" for i in rows]
    c += ["    }", "}", ""]
    return "\n".join(c)


def emit_forward(g, kv):
    L, c, scale_of = g.cfg["n_layers"], [], {}
    c.append("float *llama_forward(int token, int pos) {")
    if g.cfg["has_rope_tables"]:
        c.append("    const float *rc = w_rope_cos + pos * (HEAD / 2), *rs = w_rope_sin + pos * (HEAD / 2);")
    else:  # no tables in the model file: compute this position's angles
        c.append("    float rc[HEAD / 2], rs[HEAD / 2];")
        c.append("    for (int i = 0; i < HEAD / 2; i++) { float angle = (float)pos * w_rope_freq[i]; "
                 "rc[i] = cosf(angle); rs[i] = sinf(angle); }")
    for l in range(L):
        ctype = "float" if kv == "f32" else "kv_t"
        c.append(f"    {ctype} *krow{l} = key_cache + ((size_t){l} * LLAMA_CTX + pos) * KV_DIM, "
                 f"*vrow{l} = value_cache + ((size_t){l} * LLAMA_CTX + pos) * KV_DIM;")
        if kv == "int8":
            at = f"((size_t){l} * LLAMA_CTX + pos) * MODEL_N_KV_HEADS"
            c.append(f"    float *kscale{l} = key_scale + {at}, *vscale{l} = value_scale + {at};")
    c.append("    PROF_START();")
    for op in g.ops:
        o = op.outs[0] if op.outs else None
        i0 = op.ins[0] if op.ins else None
        k = op.kind
        if k == "embed":
            t = op.attrs["table"]
            if t.bits == 4:
                c.append(f"    embed4({o.buffer}, w_{t.cname} + (size_t)token * {o.n // 2}, "
                         f"s_{t.cname} + (size_t)token * {o.n // t.block}, {o.n}, {t.block});")
            else:
                c.append(f"    {{ const int8_t *e = w_{t.cname} + (size_t)token * {o.n}; float s = s_{t.cname}[token];")
                c.append(f"      for (int i = 0; i < {o.n}; i++) ({o.buffer})[i] = (float)e[i] * s; }}")
        elif k == "rmsnorm":
            name, off = op.attrs["gain"]
            c.append(f"    rmsnorm({o.buffer}, {i0.buffer}, {name} + {off}, {o.n});")
        elif k == "quantize":
            scale_of[o] = f"sc_{o.name}"
            c.append(f"    const float sc_{o.name} = quantize({o.buffer}, {i0.buffer}, {o.n});")
        elif k == "qmatvec":
            w = op.attrs["W"]
            if op.attrs["kernel"][0] == "cmsis":
                sh = op.attrs["shift"]
                c.append(f"    PROF_SKIP(); arm_nn_vec_mat_mult_t_s16({i0.buffer}, w_{w.cname}, 0, T16, 0x4000, "
                         f"{1 - sh}, {w.cols}, {w.rows}, -32768, 32767);")
                c.append(f"    {{ const float f = {scale_of[i0]} * {float(1 << sh)!r}f; for (int r = 0; r < {w.rows}; r++) "
                         f"({o.buffer})[r] = (float)T16[r] * (s_{w.cname}[r] * f); }} PROF(0);")
            else:
                c.append(f"    CAL_SITE({list(g.tensors).index(w.name)}); PROF_SKIP(); "
                         f"{kernel_name(w.cols, op.attrs['kernel'])}({o.buffer}, w_{w.cname}, "
                         f"s_{w.cname}, {i0.buffer}, {scale_of[i0]}, {w.rows}"
                         f"{', ' + str(w.cols) if op.attrs['kernel'][0] == 'smlad-any' else ''}); PROF(0);")
        elif k == "rope":
            if o.buffer != i0.buffer:
                c.append(f"    memcpy({o.buffer}, {i0.buffer}, {o.n} * sizeof(float));")
            c.append(f"    rope({o.buffer}, {o.n}, rc, rs);")
        elif k == "kv_store":
            l = op.attrs["layer"]
            for v, row, scale in zip(op.ins, (f"krow{l}", f"vrow{l}"), (f"kscale{l}", f"vscale{l}")):
                if kv == "int8":
                    c.append(f"    kv_pack({row}, {scale}, {v.buffer}, {v.n});")
                elif kv == "fp16":
                    c.append(f"    kv_narrow({row}, {v.buffer}, {v.n});")
                elif v.buffer != row:
                    c.append(f"    memcpy({row}, {v.buffer}, {v.n} * sizeof(float));")
        elif k == "attention":
            l = op.attrs["layer"]
            keys, values = (f"{m} + (size_t){l} * LLAMA_CTX * KV_DIM" for m in ("key_cache", "value_cache"))
            if kv == "int8":  # each cache is followed by its scales
                keys, values = (f"{rows}, {m} + (size_t){l} * LLAMA_CTX * MODEL_N_KV_HEADS"
                                for rows, m in ((keys, "key_scale"), (values, "value_scale")))
            c.append(f"    attention({o.buffer}, {i0.buffer}, {keys}, {values}, pos);")
            c.append("    PROF_SKIP();")
        elif k == "add":
            a, b = op.ins
            lhs = f"({o.buffer})[i] +=" if o.buffer == a.buffer else f"({o.buffer})[i] = ({a.buffer})[i] +"
            c.append(f"    for (int i = 0; i < {o.n}; i++) {lhs} ({b.buffer})[i];")
        elif k == "swiglu":
            a, b = op.ins
            c.append(f"    for (int i = 0; i < {o.n}; i++) ({o.buffer})[i] = ({a.buffer})[i] * "
                     f"(1.0f / (1.0f + exp_f(-({a.buffer})[i]))) * ({b.buffer})[i];")
        elif k == "output":
            c.append(f"    return {i0.buffer};")
        else:
            raise ValueError(f"no code generator for {k}")
    c.append("}")
    return "\n".join(c) + "\n"


def write_spare(tensors, out_dir):
    """One binary per spare-flash region in use, plus spare.txt ("file address ...")
    for flashing. Returns [(path, address, bytes, sum of the 32-bit words)]."""
    blobs = []
    for r, (start, _) in enumerate(SPARE_REGIONS):
        data = bytearray()
        for x in sorted((x for x in tensors if x.spare and x.spare[0] == r), key=lambda x: x.spare[1]):
            assert len(data) == x.spare[1]
            scale = x.scale.astype("<f2" if x.bits == 4 else "<f4").tobytes()
            data += x.q.tobytes() + scale + bytes(-len(scale) % 4)
        if not data:
            continue
        # the loader plays a boot animation from 0x080D0000 if the word there is 0xBA
        at = 0x080D0000 - start
        assert not (0 <= at < len(data) and data[at:at + 4] == bytes((0xBA, 0, 0, 0)))
        path = os.path.abspath(os.path.join(out_dir, f"spare{r}.bin"))
        with open(path, "wb") as f:
            f.write(data)
        total = int(np.frombuffer(bytes(data), "<u4").sum(dtype=np.uint64)) & 0xFFFFFFFF
        blobs.append((path, start, len(data), total))
    with open(os.path.join(out_dir, "spare.txt"), "w") as f:
        f.write(" ".join(f"{path} 0x{start:08X}" for path, start, _, _ in blobs) + "\n")
    return blobs


# The laptop has no flash at those addresses, so it maps the files there instead.
MAP_SPARE = """#if !defined(__arm__)
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>
__attribute__((constructor)) static void map_spare_flash(void) {
    static const struct { const char *file; uintptr_t addr; size_t size; } blob[] = {
%s    };
    for (unsigned i = 0; i < sizeof blob / sizeof blob[0]; i++) {
        int fd = open(blob[i].file, O_RDONLY);
        if (fd < 0 || mmap((void *)blob[i].addr, blob[i].size, PROT_READ, MAP_PRIVATE | MAP_FIXED_NOREPLACE,
                           fd, 0) != (void *)blob[i].addr) {
            perror(blob[i].file);
            exit(2);
        }
        close(fd);
    }
}
#endif
"""


def emit(g, t, plan, out_dir, report, family):
    cfg = g.cfg
    tensors = list(g.tensors.values())
    os.makedirs(out_dir, exist_ok=True)
    notes = "".join(f"//   {line}\n" for line in report)
    blobs = write_spare(tensors, out_dir) if any(x.spare for x in tensors) else []

    with open(os.path.join(out_dir, "weights.h"), "w") as f:
        f.write(BANNER + "#pragma once\n#include <stdint.h>\n\n")
        for key, macro in (("dim", "DIM"), ("hidden_dim", "HIDDEN_DIM"), ("n_layers", "N_LAYERS"),
                           ("n_heads", "N_HEADS"), ("n_kv_heads", "N_KV_HEADS"),
                           ("vocab_size", "VOCAB_SIZE"), ("seq_len", "SEQ_LEN"),
                           ("head_size", "HEAD_SIZE"), ("kv_dim", "KV_DIM")):
            f.write(f"#define MODEL_{macro} {cfg[key]}\n")
        f.write(f"#define MODEL_ROPE_LEN {plan['ctx'] if cfg['has_rope_tables'] else cfg['seq_len']}\n")
        bits = tensors[0].bits
        f.write(f"#define MODEL_RMS_EPS {cfg['rms_eps']!r}f\n#define MODEL_WEIGHT_Q{bits} 1\n")
        if plan["kv"] == "fp16":
            f.write("#define MODEL_KV_FP16 1\n")
        elif plan["kv"] == "int8":
            f.write("#define MODEL_KV_INT8 1\n")
        f.write(f'#define MODEL_WEIGHT_FORMAT "q{bits}/compiled-{family}"\n#define MODEL_COMPILED 1\n')
        f.write(f"#define MODEL_N_TENSORS {len(tensors)}\n\n")
        f.write("#ifdef __cplusplus\nextern \"C\" {\n#endif\n")
        for x in tensors:
            wtype, stype = ("uint8_t", "uint16_t") if x.bits == 4 else ("int8_t", "float")
            if x.spare:
                at = SPARE_REGIONS[x.spare[0]][0] + x.spare[1]
                f.write(f"#define w_{x.cname} ((const {wtype} *)0x{at:08X}u)\n"
                        f"#define s_{x.cname} ((const {stype} *)0x{at + x.q.size:08X}u)\n")
            else:
                f.write(f"extern const {wtype} w_{x.cname}[{x.q.size}];\n"
                        f"extern const {stype} s_{x.cname}[{x.scale.size}];\n")
        for name in ("rms_att", "rms_ffn", "rms_final"):
            f.write(f"extern const float w_{name}[{t[name].size}];\n")
        if cfg["has_rope_tables"]:
            n_rope = plan["ctx"] * (cfg["head_size"] // 2)
            f.write(f"extern const float w_rope_cos[{n_rope}];\nextern const float w_rope_sin[{n_rope}];\n")
        else:
            f.write(f"extern const float w_rope_freq[{cfg['head_size'] // 2}];\n")
        f.write("extern const char *const model_tensor_names[MODEL_N_TENSORS];\n")
        if blobs:  # what the sketch expects to find there: address, words, sum of the words
            f.write(f"#define MODEL_SPARE_COUNT {len(blobs)}\n#define MODEL_SPARE_TABLE "
                    + ", ".join(f"{{0x{a:08X}u, {n // 4}u, 0x{s:08X}u}}" for _, a, n, s in blobs) + "\n")
        f.write("#ifdef __cplusplus\n}\n#endif\n")

    with open(os.path.join(out_dir, "weights.c"), "w") as f:
        f.write(BANNER + ("#define _GNU_SOURCE\n" if blobs else "") + '#include "weights.h"\n\n')
        if blobs:
            rows = "".join(f'        {{"{path}", 0x{a:08X}u, {n}u}},\n' for path, a, n, _ in blobs)
            f.write(MAP_SPARE % rows + "\n")
        f.write("#define IN_FLASH __attribute__((aligned(4)))\n"
                "#define IN_RAM __attribute__((aligned(4), section(\".data.weights\")))\n\n")
        for x in tensors:
            if x.spare:
                continue
            f.write("IN_RAM\n" if x.in_ram else "IN_FLASH\n")
            write_array(f, "uint8_t" if x.bits == 4 else "int8_t", f"w_{x.cname}", [str(v) for v in x.q.ravel()], 32)
            if x.bits == 4:  # float16 bit patterns
                write_array(f, "uint16_t", f"s_{x.cname}", [str(v) for v in x.scale.view(np.uint16).ravel()], 16)
            else:
                write_array(f, "float", f"s_{x.cname}", f32_literals(x.scale))
        for name in ("rms_att", "rms_ffn", "rms_final"):
            write_array(f, "float", f"w_{name}", f32_literals(t[name]))
        if cfg["has_rope_tables"]:
            for name in ("rope_cos", "rope_sin"):
                write_array(f, "float", f"w_{name}", f32_literals(t[name][:plan["ctx"]]))
        else:  # float32 arithmetic, as in llama2.c and Hugging Face
            hs = cfg["head_size"]
            freq = (1.0 / (np.float32(cfg["rope_theta"]) **
                           (np.arange(0, hs, 2, dtype=np.float32) / np.float32(hs)))).astype(np.float32)
            write_array(f, "float", "w_rope_freq", f32_literals(freq))
        f.write("const char *const model_tensor_names[MODEL_N_TENSORS] = {"
                + ", ".join(f'"{x.name}"' for x in tensors) + "};\n")

    kernels = {}
    for op in g.ops:
        if op.kind == "qmatvec" and op.attrs["kernel"][0] != "cmsis":
            kernel = op.attrs["kernel"]
            kernels[(0 if kernel[0] == "smlad-any" else op.attrs["W"].cols, kernel)] = None
    max_rows = max(op.attrs["W"].rows for op in g.ops if op.kind == "qmatvec")
    with open(os.path.join(out_dir, "forward.c"), "w") as f:
        f.write(BANNER + "//\n" + notes + "\n")
        f.write(f'#include "llama.h"\n#define QORDER_SMLAD {int(family == "smlad")}\n')
        if family == "cmsis":
            f.write('#include "arm_nnsupportfunctions.h"\n')
        f.write("\n")
        f.write(open(os.path.join(HERE, "runtime.inc.c")).read())
        f.write("\n")
        for cols, kernel in kernels:
            f.write(emit_kernel(cols, kernel) + "\n")
        f.write(f"static float F[{plan['f32_floats']}];\n")
        f.write(f"static int16_t Q[{plan['q16_ints']}] __attribute__((aligned(4)));\n")
        if family == "cmsis":
            f.write(f"static int16_t T16[{max_rows}];\n")
        f.write("\n")
        f.write(emit_forward(g, plan["kv"]))
