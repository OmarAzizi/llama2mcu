// Llama 2 inference, one token at a time. Implemented by baseline/llama.c or by
// the compiler's generated forward.c. Derived from llama2.c (Andrej Karpathy, MIT);
// reading weights in place from flash follows EmbedLlama (Andreas Schuh, MIT).
#pragma once
#include <stddef.h>
#include "weights.h"

#ifndef LLAMA_CTX
#define LLAMA_CTX 256
#endif
#if LLAMA_CTX > MODEL_ROPE_LEN
#error "LLAMA_CTX is larger than the model's RoPE table"
#endif

#if MODEL_KV_INT8 // int8 cache, then one float scale per layer, position and key/value head
#define LLAMA_KV_BYTES (2u * MODEL_N_LAYERS * LLAMA_CTX * (MODEL_KV_DIM + 4u * MODEL_N_KV_HEADS))
#else
#if MODEL_KV_FP16
#define LLAMA_KV_ITEM 2u // half-precision cache (compiler option)
#else
#define LLAMA_KV_ITEM sizeof(float)
#endif
#define LLAMA_KV_BYTES (2u * MODEL_N_LAYERS * LLAMA_CTX * MODEL_KV_DIM * LLAMA_KV_ITEM)
#endif

#ifdef __cplusplus
extern "C" {
#endif
// kv: LLAMA_KV_BYTES, 4-byte aligned. It never needs clearing.
void llama_init(void *kv);

// Returns MODEL_VOCAB_SIZE logits, valid until the next call. pos < LLAMA_CTX.
float *llama_forward(int token, int pos);

#if LLAMA_PROFILE
extern uint32_t llama_prof[4]; // cycles: matmul, attention scores, softmax, attention output
#endif
#if LLAMA_CALIBRATE
extern int32_t llama_cal_max[]; // largest accumulator per weight matrix
#endif
#if LLAMA_ACC_HASH
extern uint32_t llama_acc_hash; // checksum of all integer accumulators
#endif
#ifdef __cplusplus
}
#endif
