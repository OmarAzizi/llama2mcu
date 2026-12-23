#!/usr/bin/env python3
"""Greedy reference outputs from Hugging Face transformers, in the format of
tools/ref_dump.c.

usage: ref_hf.py <model_dir> <out_prefix> <steps> <prompt>
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STOP = (1, 2)  # start and end of story


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    model_dir, prefix, steps, prompt = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
    prompt_ids = tok(prompt).input_ids
    ids = list(prompt_ids)
    with torch.no_grad():
        # no cache: the whole sequence is recomputed at every step
        while len(ids) < steps:
            logits = model(torch.tensor([ids])).logits[0, -1]
            nxt = int(torch.argmax(logits))
            ids.append(nxt)
            if nxt in STOP:
                break
        logits = model(torch.tensor([ids])).logits[0].numpy().astype(np.float32)

    n = min(len(ids) - 1, steps)
    fed, chosen = ids[:n], ids[1:n + 1]
    for i in range(len(prompt_ids) - 1, n):  # the full-sequence pass must agree with the steps
        if int(np.argmax(logits[i])) != chosen[i]:
            sys.exit(f"position {i}: full-sequence argmax differs from step-by-step greedy")
    logits[:n].tofile(f"{prefix}.logits.bin")
    with open(f"{prefix}.tokens.txt", "w") as f:
        f.write(f"{len(prompt_ids)} {n}\n")
        for i in range(n):
            f.write(f"{i} {fed[i]} {chosen[i]}\n")
    text = tok.decode(ids, skip_special_tokens=True)
    open(f"{prefix}.txt", "w").write(text + "\n")
    print(f"{prefix}: prompt tokens {len(prompt_ids)} {prompt_ids[:12]}, steps {n}")
    print("   " + text[:160].replace("\n", " "))


if __name__ == "__main__":
    main()
