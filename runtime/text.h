// Tokenizer and sampler. Derived from llama2.c (Andrej Karpathy, MIT).
#pragma once
#include <stdint.h>
#include "vocab.h"

#define TOKEN_BOS 1
#define TOKEN_IS_END(t) ((t) == TOKEN_BOS || (t) == VOCAB_EOS)

#ifdef __cplusplus
extern "C" {
#endif
// Returns the token count (BOS first), or -1 if it does not fit.
int text_encode(const char *text, int *tokens, int max_tokens);
const char *text_decode(int prev, int token);

int sample_argmax(const float *logits, int n);
// Overwrites logits. *rng must be non-zero.
int sample_topp(float *logits, int n, float temperature, float topp, uint64_t *rng);
#ifdef __cplusplus
}
#endif
