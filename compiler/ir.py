"""One decode step (token in, logits out) as a list of operations on vectors.

Values are in SSA form. Kind "f32" is a float vector; "q16" is the same vector
quantized to int16 with one float scale.

    embed()              -> f32   row of the embedding table
    rmsnorm(x)           -> f32
    matvec(x; W)         -> f32   lowered to quantize + qmatvec
    quantize(x)          -> q16
    qmatvec(xq; W)       -> f32   integer dot products, rescaled per row
    rope(x)              -> f32
    kv_store(k, v)                this position's key and value
    attention(q)         -> f32   over positions 0..pos
    add(a, b)            -> f32
    swiglu(a, b)         -> f32   silu(a) * b
    output(x)
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(eq=False)
class Tensor:
    name: str
    data: np.ndarray           # float32 [rows, cols]
    q: np.ndarray = None       # int8 [rows, cols]; 4-bit: uint8 [rows, cols / 2]
    scale: np.ndarray = None   # float32 [rows]; 4-bit: float16 [rows, cols / block]
    bits: int = 8              # bits per weight
    block: int = 0             # 4-bit: how many weights share a scale
    in_ram: bool = False
    spare: tuple = None        # (region, offset) when the weights live in spare flash

    @property
    def rows(self):
        return self.data.shape[0]

    @property
    def cols(self):
        return self.data.shape[1]

    @property
    def cname(self):
        return self.name.replace(".", "_")

    def flash_bytes(self):
        return self.q.size + (self.scale.nbytes + 3 & ~3)


@dataclass(eq=False)
class Value:
    name: str
    kind: str
    n: int
    producer: "Op" = None
    buffer: str = None         # C expression, set by plan_memory

    def __repr__(self):
        return f"%{self.name}:{self.kind}[{self.n}]"


@dataclass(eq=False)
class Op:
    kind: str
    ins: list
    outs: list
    attrs: dict = field(default_factory=dict)

    def __repr__(self):
        a = ", ".join(f"{k}={getattr(v, 'name', v)}" for k, v in self.attrs.items())
        outs = ", ".join(map(repr, self.outs))
        return f"{outs + ' = ' if outs else ''}{self.kind}({', '.join(map(repr, self.ins))}{'; ' + a if a else ''})"


class Graph:
    def __init__(self, cfg):
        self.cfg = cfg
        self.ops = []
        self.tensors = {}
        self._n = 0

    def tensor(self, name, data):
        if name not in self.tensors:
            self.tensors[name] = Tensor(name, np.ascontiguousarray(data, dtype=np.float32))
        return self.tensors[name]

    def value(self, hint, kind, n):
        self._n += 1
        return Value(f"{hint}{self._n}", kind, n)

    def emit(self, kind, ins, outs=(), **attrs):
        op = Op(kind, list(ins), list(outs), attrs)
        for v in op.outs:
            v.producer = op
        self.ops.append(op)
        return op.outs[0] if len(op.outs) == 1 else op.outs

    def dump(self):
        return "\n".join(map(repr, self.ops))


def build_llama(cfg, t):
    """The Llama 2 decode step, from a config dict and tensors in llama2.c's layout."""
    g = Graph(cfg)
    d, h, L = cfg["dim"], cfg["hidden_dim"], cfg["n_layers"]
    kv = cfg["kv_dim"]
    f32 = lambda hint, n: g.value(hint, "f32", n)  # noqa: E731

    emb = g.tensor("tok_emb", t["tok_emb"])
    x = g.emit("embed", [], [f32("x", d)], table=emb)
    for l in range(L):
        xb = g.emit("rmsnorm", [x], [f32("n", d)], gain=("w_rms_att", l * d))
        q = g.emit("matvec", [xb], [f32("q", d)], W=g.tensor(f"wq.{l}", t["wq"][l]))
        k = g.emit("matvec", [xb], [f32("k", kv)], W=g.tensor(f"wk.{l}", t["wk"][l]))
        v = g.emit("matvec", [xb], [f32("v", kv)], W=g.tensor(f"wv.{l}", t["wv"][l]))
        q = g.emit("rope", [q], [f32("q", d)])
        k = g.emit("rope", [k], [f32("k", kv)])
        g.emit("kv_store", [k, v], layer=l)
        a = g.emit("attention", [q], [f32("a", d)], layer=l)
        o = g.emit("matvec", [a], [f32("o", d)], W=g.tensor(f"wo.{l}", t["wo"][l]))
        x = g.emit("add", [x, o], [f32("x", d)])
        xb = g.emit("rmsnorm", [x], [f32("n", d)], gain=("w_rms_ffn", l * d))
        h1 = g.emit("matvec", [xb], [f32("h", h)], W=g.tensor(f"w1.{l}", t["w1"][l]))
        h3 = g.emit("matvec", [xb], [f32("h", h)], W=g.tensor(f"w3.{l}", t["w3"][l]))
        hh = g.emit("swiglu", [h1, h3], [f32("h", h)])
        f = g.emit("matvec", [hh], [f32("f", d)], W=g.tensor(f"w2.{l}", t["w2"][l]))
        x = g.emit("add", [x, f], [f32("x", d)])
    xn = g.emit("rmsnorm", [x], [f32("n", d)], gain=("w_rms_final", 0))
    cls = emb if cfg["shared_classifier"] else g.tensor("wcls", t["wcls"])
    logits = g.emit("matvec", [xn], [f32("logits", cfg["vocab_size"])], W=cls)
    g.emit("output", [logits])
    return g
