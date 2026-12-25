"""Passes over the graph. Each changes it in place."""
import numpy as np

from .ir import Op

PURE = {"quantize"}
INPLACE = {"rope", "add", "swiglu", "rmsnorm"}  # output may take over the buffer of input 0

# Flash of the UNO Q's STM32U585 outside Arduino's loader and sketch slot
SPARE_REGIONS = ((0x08042000, 0x08100000), (0x081C0000, 0x08200000))


def quantize_tensor(t):
    """int8 weights with one float scale per row."""
    a = t.data.astype(np.float64)
    peak = np.abs(a).max(axis=1, keepdims=True)
    scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    t.q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
    t.scale = scale.ravel()


def quantize4_tensor(t, block):
    """4-bit weights with one float16 scale per `block` weights of a row. Eight
    weights take four bytes: byte i holds weight i in its low half and weight
    i + 4 in its high half."""
    rows, cols = t.data.shape
    if cols % block or block % 8:
        raise SystemExit(f"{t.name}: {cols} columns do not split into blocks of {block} (a multiple of 8)")
    a = t.data.astype(np.float64).reshape(rows, cols // block, block)
    peak = np.abs(a).max(axis=2)
    # the kernels read each weight as 16 times its 4-bit value, so a scale is a 16th of the step
    scale = np.where(peak > 0, peak / (7 * 16), 1.0).astype(np.float16)
    q = np.clip(np.rint(a / (16 * scale.astype(np.float64))[..., None]), -7, 7).astype(np.int8)
    half = q.reshape(rows, cols // 8, 8).astype(np.uint8) & 15
    t.q = (half[..., :4] | half[..., 4:] << 4).reshape(rows, cols // 2)
    t.scale = scale
    t.bits, t.block = 4, block


def quantize(g, bits=8, block=32):
    """Lower each matvec to quantize (int16 activations) + qmatvec (int8 or
    4-bit weights)."""
    def weights(t):
        if t.q is not None:
            return
        if bits == 4:
            quantize4_tensor(t, block)
        else:
            quantize_tensor(t)

    ops = []
    for op in g.ops:
        if op.kind == "embed":
            weights(op.attrs["table"])
        if op.kind != "matvec":
            ops.append(op)
            continue
        w = op.attrs["W"]
        weights(w)
        xq = g.value("z", "q16", op.ins[0].n)
        qz = Op("quantize", [op.ins[0]], [xq])
        xq.producer = qz
        mv = Op("qmatvec", [xq], op.outs, {"W": w})
        op.outs[0].producer = mv
        ops += [qz, mv]
    g.ops = ops


def cse(g):
    """Remove repeated quantization of the same vector (q, k and v share an
    input, as do w1 and w3). Returns the number of ops removed."""
    seen, replace, ops = {}, {}, []
    for op in g.ops:
        op.ins = [replace.get(v, v) for v in op.ins]
        if op.kind in PURE:
            key = (op.kind, tuple(id(v) for v in op.ins))
            if key in seen:
                for mine, first in zip(op.outs, seen[key].outs):
                    replace[mine] = first
                continue
            seen[key] = op
        ops.append(op)
    removed = len(g.ops) - len(ops)
    g.ops = ops
    return removed


def plan_memory(g, kv="f32"):
    """Assign a buffer to every value. Float and int16 values share two static
    arenas by lifetime. Keys and values go straight into the KV cache row when the
    cache is float32; a float16 cache is written by converting them."""
    last = {}
    for i, op in enumerate(g.ops):
        for v in op.ins:
            last[v] = i
    for op in g.ops:
        if op.kind == "output":
            last[op.ins[0]] = len(g.ops)  # the caller reads the logits

    for op in g.ops:
        if op.kind == "kv_store" and kv == "f32":
            for v, which in zip(op.ins, ("k", "v")):
                row = f"{which}row{op.attrs['layer']}"
                while True:  # follow in-place producers back to the matvec
                    v.buffer = row
                    p = v.producer
                    if p.kind in INPLACE and last.get(p.ins[0]) == g.ops.index(p):
                        v = p.ins[0]
                    else:
                        break

    arenas = {"f32": {"free": [], "size": 0, "name": "F"}, "q16": {"free": [], "size": 0, "name": "Q"}}

    def alloc(kind, n):
        a = arenas[kind]
        n = (n + 3) & ~3  # kernels read four elements at a time
        for i, (off, size) in enumerate(a["free"]):
            if size == n:
                a["free"].pop(i)
                return off
        off = a["size"]
        a["size"] += n
        return off

    live = {}  # value -> (kind, offset, size)
    for i, op in enumerate(g.ops):
        for v in op.outs:
            if v.buffer:
                continue
            src = op.ins[0] if op.kind in INPLACE else None
            if (src in live and src.n == v.n and last.get(src) == i
                    and not any(o is not src and o.buffer == src.buffer for o in op.ins)):
                v.buffer = src.buffer
                live[v] = live.pop(src)
                continue
            off = alloc(v.kind, v.n)
            v.buffer = f"{arenas[v.kind]['name']} + {off}"
            live[v] = (v.kind, off, (v.n + 3) & ~3)
        for v in [v for v in live if last.get(v, i) <= i]:
            kind, off, size = live.pop(v)
            arenas[kind]["free"].append((off, size))
    return {"f32_floats": arenas["f32"]["size"], "q16_ints": arenas["q16"]["size"],
            "bytes": arenas["f32"]["size"] * 4 + arenas["q16"]["size"] * 2, "kv": kv}


def place_weights(g, ram_bytes):
    """Mark the largest tensors that fit in ram_bytes for copying to RAM at boot;
    RAM reads measured about 14% faster than flash. Returns the bytes placed."""
    used = 0
    for t in sorted(g.tensors.values(), key=lambda t: -t.q.size):
        if used + t.q.size <= ram_bytes:
            t.in_ram = True
            used += t.q.size
    return used


def place_spare(g, regions=SPARE_REGIONS):
    """Give weight tensors that are not copied to RAM a place in the spare flash,
    largest first; what does not fit stays in the sketch. Returns the bytes used
    in each region."""
    used = [0] * len(regions)
    for t in sorted(g.tensors.values(), key=lambda t: -t.q.size):
        if t.in_ram:
            continue
        need = t.flash_bytes()  # q.size is a multiple of 4
        for r, (start, end) in enumerate(regions):
            if used[r] + need <= end - start:
                t.spare = (r, used[r])
                used[r] += need
                break
    return used


def select_kernels(g, family, rows, unroll, calib=None, generic=False):
    """Pick a kernel for each qmatvec: "plain" C, generated "smlad", or "cmsis"
    (CMSIS-NN's arm_nn_vec_mat_mult_t_s16). CMSIS-NN returns int16, so each
    matrix gets a right shift that keeps twice its largest calibrated
    accumulator (calib: tensor name -> value) in range."""
    for op in g.ops:
        if op.kind != "qmatvec":
            continue
        w = op.attrs["W"]
        if w.bits == 4:  # the third field is the block size
            op.attrs["kernel"] = (("plain4", 1, w.block) if family == "plain"
                                  else ("smlad4", rows if w.rows % rows == 0 else 1, w.block))
        elif family == "cmsis":
            shift = 0
            while (2 * calib[w.name] >> shift) > 32767:
                shift += 1
            op.attrs["kernel"] = ("cmsis", 2, 1)
            op.attrs["shift"] = shift
        elif family == "smlad":
            # "smlad-any" is one kernel for every matrix width, with the width passed at run time
            op.attrs["kernel"] = ("smlad-any" if generic else "smlad", rows if w.rows % rows == 0 else 1, unroll)
        else:
            op.attrs["kernel"] = ("plain", 1, 1)
