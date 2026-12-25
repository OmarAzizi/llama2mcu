# Running a 1.1 million parameter model

[Back to the README](README.md)

We trained a model of the Llama architecture with 1.1 million parameters on
TinyStories and run it on the STM32U585, with no external memory. It writes
better stories than the two smaller models, at 31 tokens per second. The
[2.8M model](MODEL_3M.md) goes further.

The model is part of this repository:
[models/stories1M.bin](models/stories1M.bin) (4.4 MB) with its tokenizer,
[models/tok2048.bin](models/tok2048.bin).
[MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) describes its layers and sizes.

## How it was trained

- **Data:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  by Ronen Eldan and Yuanzhi Li
  ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759)), short children's
  stories written by GPT-3.5 and GPT-4 (CDLA-Sharing-1.0). About 1.06 billion
  tokens with this vocabulary. One of its 50 parts was held out and never trained
  on.
- **Code:** llama2.c's training script.
- **Run:** 60,000 steps of 256 sequences of 256 tokens, 3.9 billion tokens in
  all, in about 2.5 hours on a laptop RTX 3050 with 6 GB.
- **Result:** validation loss 1.453, training loss 1.453.

## Why it did not fit

| | The model needs | The board has |
|---|---|---|
| KV cache, float32 | 688 KB of RAM | about 434 KB in one block |
| Weights, int8 | 1,134 KB of flash | a 786 KB program slot |

The compiler has one option for each problem.

## 1. A KV cache half the size

For every token, each layer keeps a key and a value so that they are never
computed again. With `--kv fp16` each of those numbers takes 2 bytes instead of
4, so the cache is 344 KB.

The key and value are computed as before and then converted into the cache. In
the generated code for one layer:

```c
mv_smlad_r2u4_c112(F + 224, w_wk_0, s_wk_0, Q + 0, sc_z94, 56);  // the key, in a scratch buffer
rope(F + 224, 56, rc, rs);
kv_narrow(krow0, F + 224, 56);                                   // stored in 2-byte form
```

Attention reads two cached numbers with one load and converts them back with the
`VCVTB` and `VCVTT` instructions.

On the two smaller models this gives the same tokens as the float32 cache and is
slightly faster (82.6 to 83.5 and 63.0 to 63.4 tokens per second).

## 2. Weights in unused flash

Arduino uses only part of the chip's 2 MB of flash. With `--spare` the compiler
puts the weight tables that do not stay in RAM into the two unused areas.

<img src="assets/img/flash.gif" width="720" alt="All the weights are 1,134 KB, and a program gets 786 KB. Placed after the program they stick out by 485 KB. So the compiler splits them: 774 KB go to the space reserved for the loader, 123 KB to the space reserved for storage, and 237 KB stay with the program.">

- The generated code holds the address of each of those tables:
  `#define w_wq_0 ((const int8_t *)0x080E3E80u)`
- The compiler writes one file per area, and `make flash-weights` writes them to
  the chip with the programmer on the board's Linux side.
- When the sketch starts it adds up both areas. If the sums are wrong it shows
  `NO WEIGHTS` instead of writing nonsense.
- On the laptop the files are mapped at the same addresses, so `make check` runs
  the same code.

The benchmark keeps the token table in RAM, since turning the result into a
score for every token is the largest multiplication. The demo needs 16 KB more
for its sampler, so it is built with `RAMKB=200`, which keeps other tables in
RAM instead.

## Run it

With the tools described in the [README](README.md), and llama2.c in
`third_party/llama2.c` for the reference outputs:

```sh
make flash-demo ENGINE=gen MODEL=1M RAMKB=200    # stories on the LED matrix
make ref ENGINE=gen MODEL=1M                     # llama2.c's outputs to compare with
make check ENGINE=gen MODEL=1M                   # on the laptop
make flash-bench ENGINE=gen MODEL=1M             # benchmark on the board
```

## Results

All speeds are measured on the board, with the same three prompts as in the
README.

| Engine | Tokens per second |
|---|---|
| Plain loop (untuned) | 12.7 |
| Arm CMSIS-NN (third party) | 22.7 |
| **llama2mcu** | **31.0** |

The hand-written engine supports neither option, so it cannot run this model.

Each token takes longer than the one before, because attention reads one more
entry of the cache:

| Token number in the story | 1 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| Tokens per second | 39.8 | 36.2 | 33.0 | 28.2 | 21.8 |

| Memory | |
|---|---|
| Program slot used | 374 KB |
| Weights in spare flash | 897 KB |
| Peak RAM | 600 KB |

**Quality.** Loss per character on 300 stories from the held-out part of
TinyStories, the first 400 characters of each, measured with
`tools/eval_loss.c`. Lower is better.

| Model | Loss per character |
|---|---|
| stories260K | 0.570 |
| TinyStories-656K | 0.666 |
| 1.1M | 0.367 |

**Correctness.**

- The board's tokens are identical to the laptop's.
- The compiled engine and llama2.c pick the same next token in 479 of 485 cases.
- int8 costs almost nothing: 1.3114 loss per token against 1.3106 with float32.

## Going bigger

A model with 2 million parameters only fits with 4-bit weights. Rounding this
model's trained weights to 4 bits, tested on the laptop, costs too much:

| Weights in 4 bits | Loss per character | Weight size |
|---|---|---|
| none (int8) | 0.367 | 1,100 KB |
| feed-forward tables | 0.407 | 778 KB |
| all but the token table | 0.449 | 665 KB |
| all | 0.476 | 550 KB |

Both finer scales and training with the rounding included went into the
[2.8M model](MODEL_3M.md).
