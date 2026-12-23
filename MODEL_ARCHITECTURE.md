# The 1.1M model's architecture

[Back to the README](README.md)

A small transformer of the Llama architecture, the design llama2.c uses:
RMSNorm, rotary position embeddings, attention with shared key and value heads,
and a SwiGLU feed-forward block. The weights are in
[models/stories1M.bin](models/stories1M.bin) and the tokenizer in
[models/tok2048.bin](models/tok2048.bin).

## At a glance

| | |
|---|---|
| Parameters | 1,101,744 |
| Layers | 6 |
| Numbers per token (dim) | 112 |
| Attention heads | 8 query heads and 4 key/value heads, 14 numbers each |
| Feed-forward width | 320 |
| Vocabulary | 2,048 word pieces (SentencePiece, with byte fallback) |
| Context | 256 tokens |
| RMSNorm epsilon | 0.00001 |
| RoPE base | 10,000 |
| Output layer | the token table, used a second time |

## From one token to the next

<img src="assets/img/model-1m.svg" width="720" alt="A token goes into the token table (2,048 by 112) and becomes x, 112 numbers. Each of 6 layers runs attention (norm; Wq 112 by 112, Wk and Wv 56 by 112; attention with 8 heads of 14; Wo 112 by 112; add to x) and then feed-forward (norm; W1 and W3 320 by 112; multiplied together; W2 112 by 320; add to x). After a last norm the token table, used again, gives 2,048 scores.">

1. The token table turns the token into 112 numbers, called x.
2. Each of the 6 layers does two things with x:
   - **Attention** normalises x and makes a query, a key and a value from it. It
     scores the query against the keys of all tokens so far, mixes their values
     by those scores, and adds the result to x.
   - **Feed-forward** normalises x and multiplies it by W1 and by W3. It puts the
     W1 result through the SiLU function, multiplies the two together, multiplies
     by W2 and adds the result to x.
3. A last normalisation and the token table give a score to each of the 2,048
   tokens.

## Where the weights are

| Table (rows × columns) | Per layer | All 6 layers |
|---|---|---|
| Token table, 2,048 × 112 | | 229,376 |
| Wq, 112 × 112 | 12,544 | 75,264 |
| Wk, 56 × 112 | 6,272 | 37,632 |
| Wv, 56 × 112 | 6,272 | 37,632 |
| Wo, 112 × 112 | 12,544 | 75,264 |
| W1, 320 × 112 | 35,840 | 215,040 |
| W2, 112 × 320 | 35,840 | 215,040 |
| W3, 320 × 112 | 35,840 | 215,040 |
| Normalisation gains, 112 each (2 per layer, 1 at the end) | 224 | 1,456 |
| **Total** | **145,376** | **1,101,744** |

The feed-forward tables hold 59% of the weights, the token table 21% and the
attention tables 20%.

## Size

| | |
|---|---|
| File, float32 | 4.42 MB |
| On the chip, int8 weights and their scales | 1.13 MB |
| of which in RAM (the token table) | 229 KB |
| of which in spare flash | 897 KB |
| KV cache, float16 | 344 KB |
| Working buffers | 13 KB |

[MODEL_1M.md](MODEL_1M.md) explains how it fits.

## Work per token

- About 1.1 million multiply-adds in the tables: each weight is used once.
- Attention adds about 1,300 for every earlier token, which is why a story slows
  down as it grows: 39.8 tokens per second at the first token, 21.8 at the 256th.

## Training data

The weights and the tokenizer were trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen
Eldan and Yuanzhi Li ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759)):
short children's stories written by GPT-3.5 and GPT-4, licensed
CDLA-Sharing-1.0.

## Next to the other two models

| | stories260K | TinyStories-656K | 1.1M |
|---|---|---|---|
| Parameters | 260K | 656K | 1.1M |
| Layers | 5 | 2 | 6 |
| Numbers per token (dim) | 64 | 128 | 112 |
| Query / key-value heads | 8 / 4 | 8 / 4 | 8 / 4 |
| Feed-forward width | 172 | 384 | 320 |
| Vocabulary | 512 | 2,048 | 2,048 |
| Loss per character (lower is better) | 0.570 | 0.666 | 0.367 |
| Tokens per second on the board | 82.6 | 63.0 | 31.0 |
