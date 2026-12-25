# The architecture of the models trained here

[Back to the README](README.md)

Two small transformers of the Llama architecture, the design llama2.c uses:
RMSNorm, rotary position embeddings, attention with shared key and value heads,
and a SwiGLU feed-forward block. The weights are in
[models/stories1M.bin](models/stories1M.bin) and
[models/stories3M.bin](models/stories3M.bin), and both use the tokenizer in
[models/tok2048.bin](models/tok2048.bin).

## At a glance

| | 1.1M | 2.8M |
|---|---|---|
| Parameters | 1,101,744 | 2,828,736 |
| Layers | 6 | 6 |
| Numbers per token (dim) | 112 | 192 |
| Attention heads, query / key-value | 8 / 4 | 8 / 4 |
| Numbers per head | 14 | 24 |
| Feed-forward width | 320 | 512 |
| Vocabulary, word pieces (SentencePiece, with byte fallback) | 2,048 | 2,048 |
| Context, tokens | 256 | 256 |
| RMSNorm epsilon | 0.00001 | 0.00001 |
| RoPE base | 10,000 | 10,000 |
| Output layer | the token table, used a second time | the same |

## From one token to the next

1. The token table turns the token into a list of numbers, called x: 112 of them
   in the 1.1M model, 192 in the 2.8M.
2. Each of the 6 layers does two things with x:
   - **Attention** normalises x and makes a query, a key and a value from it. It
     scores the query against the keys of all tokens so far, mixes their values
     by those scores, and adds the result to x.
   - **Feed-forward** normalises x and multiplies it by W1 and by W3. It puts the
     W1 result through the SiLU function, multiplies the two together, multiplies
     by W2 and adds the result to x.
3. A last normalisation and the token table give a score to each of the 2,048
   tokens.

This is one attention head of the 1.1M model, head 5 of layer 4 counting from 0,
with its real numbers. To continue the sentence, it puts 89% of its attention on
"ball". The model's best guess for the next word is then "ball", with 74%:

<img src="assets/img/guess.gif" width="720" alt="The sentence: Lily had a big red ball. One day, she lost her. An arc runs from her back to ball, labeled attention: 89% on ball. The best guesses for the next word are ball 74%, red 12% and yellow 2%, and ball is added to the sentence.">

## Where the weights are

All 6 layers together:

| Table (rows × columns) | 1.1M | 2.8M |
|---|---|---|
| Token table, 2,048 × dim | 229,376 | 393,216 |
| Wq, dim × dim | 75,264 | 221,184 |
| Wk, half of dim × dim | 37,632 | 110,592 |
| Wv, half of dim × dim | 37,632 | 110,592 |
| Wo, dim × dim | 75,264 | 221,184 |
| W1, width × dim | 215,040 | 589,824 |
| W2, dim × width | 215,040 | 589,824 |
| W3, width × dim | 215,040 | 589,824 |
| Normalisation gains, dim each (2 per layer, 1 at the end) | 1,456 | 2,496 |
| **Total** | **1,101,744** | **2,828,736** |

The feed-forward tables hold most of the weights: 59% in the 1.1M model and 63%
in the 2.8M. The token table holds 21% and 14%, the attention tables 20% and 23%.

## Size

| | 1.1M | 2.8M |
|---|---|---|
| File, float32 | 4.4 MB | 11.3 MB |
| On the chip, weights and their scales | 1.13 MB (int8) | 1.59 MB (4-bit) |
| of which in RAM (the token table) | 229 KB | 197 KB |
| of which in spare flash | 897 KB | 1,026 KB |
| KV cache | 344 KB (float16) | 344 KB (int8) |
| Working buffers | 13 KB | 17 KB |

[MODEL_1M.md](MODEL_1M.md) and [MODEL_3M.md](MODEL_3M.md) explain how each one
fits.

## Work per token

- Each weight in the tables is used once: about 1.1 million multiply-adds in the
  1.1M model and 2.8 million in the 2.8M.
- Attention adds about 1,300 (1.1M) or 2,300 (2.8M) for every earlier token,
  which is why a story slows down as it grows. The 1.1M model goes from 39.8
  tokens per second at the first token to 21.8 at the 256th, the 2.8M from 14.5
  to 8.8.

## Training data

The weights and the tokenizer were trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen
Eldan and Yuanzhi Li ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759)):
short children's stories written by GPT-3.5 and GPT-4, licensed
CDLA-Sharing-1.0.

## All four models

| | stories260K | TinyStories-656K | 1.1M | 2.8M |
|---|---|---|---|---|
| Parameters | 260K | 656K | 1.1M | 2.8M |
| Layers | 5 | 2 | 6 | 6 |
| Numbers per token (dim) | 64 | 128 | 112 | 192 |
| Query / key-value heads | 8 / 4 | 8 / 4 | 8 / 4 | 8 / 4 |
| Feed-forward width | 172 | 384 | 320 | 512 |
| Vocabulary | 512 | 2,048 | 2,048 | 2,048 |
| Loss per character (lower is better) | 0.570 | 0.666 | 0.367 | 0.336 |
| Tokens per second on the board | 82.6 | 63.0 | 31.0 | 11.9 |
