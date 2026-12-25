# Running a 2.8 million parameter model

[Back to the README](README.md)

We trained a model of the Llama architecture with 2.8 million parameters on
TinyStories and run it on the STM32U585, with no external memory. It writes
better stories than the [1.1M model](MODEL_1M.md), at 11.9 tokens per second.

The model is part of this repository:
[models/stories3M.bin](models/stories3M.bin) (11 MB) with its tokenizer,
[models/tok2048.bin](models/tok2048.bin).
[MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) describes its layers and sizes.

## How it was trained

- **Data:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
  by Ronen Eldan and Yuanzhi Li
  ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759)), short children's
  stories written by GPT-3.5 and GPT-4 (CDLA-Sharing-1.0). One of its 50 parts
  was held out and never trained on.
- **Code:** llama2.c's training script.
- **Run:** 60,000 steps of 256 sequences of 256 tokens, 3.9 billion tokens in
  all, in about 4 hours on a laptop RTX 3050 with 6 GB. The validation loss was
  1.240.
- **For 4 bits:** 14,000 more steps, about an hour, with the weights rounded to
  4 bits every time the model runs, so that it learns to work with them.

The file holds the weights already rounded to what the chip uses, so llama2.c
can produce the reference outputs from it directly.

## Why it did not fit

| | The model needs | The board has |
|---|---|---|
| Weights, int8 | 2,877 KB of flash | 2 MB of flash in all |
| KV cache, float16 | 590 KB of RAM | about 434 KB in one block |

The compiler has an option for each problem.

## 1. Weights in 4 bits

With `--weight-bits 4` each weight is a number from -7 to 7, two to a byte, and
every 32 weights of a row share a scale. Weights and scales take 1,590 KB.

The scales matter more than anything else:

| Weights | Loss per character (lower is better) |
|---|---|
| float32 | 0.315 |
| 4-bit, one scale per row | 0.375 |
| 4-bit, one scale per 32 weights | 0.345 |
| **4-bit, one scale per 32, trained with the rounding** | **0.336** |

The kernel loads 8 weights at once. A shift and two masks turn the word into
bytes holding 16 times each weight, which the same instructions as for int8
weights unpack and multiply:

```c
const uint32_t lo = x << 4 & 0xF0F0F0F0u, hi = x & 0xF0F0F0F0u;
acc = SMLAD(SXTB16(lo), v02, acc);
acc = SMLAD(SXTB16_ROR8(lo), v13, acc);
acc = SMLAD(SXTB16(hi), v46, acc);
return SMLAD(SXTB16_ROR8(hi), v57, acc);
```

The sum for each 32 weights is then multiplied by their scale and added up as a
decimal number.

## 2. A KV cache a quarter the size

With `--kv int8` each cached number takes 1 byte, and each head of each key and
value has its own scale: 344 KB, against 1,180 KB with float32. Attention turns
the query into 2-byte numbers and computes the scores with SMLAD. It costs
nothing measurable: the loss is 0.336 with this cache and with a float32 one.

## 3. Weights in unused flash

As for the 1.1M model, `--spare` puts tables into the two areas of flash that
Arduino leaves unused. 1,026 KB go there and 563 KB stay with the program,
including the token table, which is copied to RAM when the board starts.

## Run it

With the tools described in the [README](README.md), and llama2.c in
`third_party/llama2.c` for the reference outputs:

```sh
make flash-demo ENGINE=gen MODEL=3M              # stories on the LED matrix
make ref ENGINE=gen MODEL=3M                     # llama2.c's outputs to compare with
make check ENGINE=gen MODEL=3M                   # on the laptop
make flash-bench ENGINE=gen MODEL=3M             # benchmark on the board
```

## Results

All speeds are measured on the board, with the same three prompts as in the
README.

| Engine | Tokens per second |
|---|---|
| Plain loop (untuned) | 6.3 |
| Arm CMSIS-NN (third party) | cannot run these weights |
| **llama2mcu** | **11.9** |

Each token takes longer than the one before, because attention reads one more
entry of the cache:

| Token number in the story | 1 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|
| Tokens per second | 14.5 | 13.5 | 12.5 | 10.9 | 8.8 |

A token takes about 13.4 million cycles on average: 75% in the matrix
multiplications, 19% in attention and 6% in the rest.

| Memory | |
|---|---|
| Program slot used | 718 KB |
| Weights in spare flash | 1,026 KB |
| Peak RAM | 572 KB |

**Quality.** Loss per character on 300 stories from the held-out part of
TinyStories, the first 400 characters of each. Lower is better.

| Model | Loss per character |
|---|---|
| stories260K | 0.570 |
| TinyStories-656K | 0.666 |
| 1.1M | 0.367 |
| 2.8M | 0.336 |

**Correctness.**

- The board's tokens are identical to the laptop's.
- The compiled engine and llama2.c pick the same next token in 516 of 519 cases.
- The plain C and SMLAD kernels for 4-bit weights give identical results.

## Against CMSIS-NN

CMSIS-NN's kernel for 4-bit weights, `arm_nn_vec_mat_mult_t_s4`, takes 8-bit
inputs and one scale for a whole matrix, so it cannot run these weights. To
compare the speed anyway, we timed it on the board with builds made only for
this, which are not part of the repository:

| | llama2mcu | Arm CMSIS-NN |
|---|---|---|
| Matrix multiplications per token, million cycles | 9.2 | 16.1 |
| Tokens per second, whole model | 10.9 | 7.2 |

For the first row both kernels read the same weights from flash, and their
results were checked on the chip. For the second, CMSIS-NN's kernel does every
multiplication and the rest of the engine is unchanged; the figure is the average
over all 256 positions. Its text is meaningless there, since the weights are not
in its format, so only the speed counts.
