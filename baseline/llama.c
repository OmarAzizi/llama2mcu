// Hand-written Llama 2 forward pass: the baseline the compiler is measured against.
#include "llama.h"
#include <math.h>
#include <string.h>

enum {
    DIM = MODEL_DIM, HIDDEN = MODEL_HIDDEN_DIM, LAYERS = MODEL_N_LAYERS,
    HEADS = MODEL_N_HEADS, KV_DIM = MODEL_KV_DIM, HEAD = MODEL_HEAD_SIZE,
    VOCAB = MODEL_VOCAB_SIZE, KV_MUL = MODEL_N_HEADS / MODEL_N_KV_HEADS
};

static float *key_cache, *value_cache; // [LAYERS][LLAMA_CTX][KV_DIM]
static float x[DIM], xb[DIM], xb2[DIM], q[DIM];
static float hb[HIDDEN], hb2[HIDDEN];
static float att[LLAMA_CTX];
static float logits[VOCAB];

#if defined(MODEL_WEIGHT_FP16)
#if defined(__ARM_FP16_FORMAT_IEEE)
typedef __fp16 half_t; // one VCVTB on the Cortex-M33
#else
typedef _Float16 half_t;
#endif
typedef half_t __attribute__((may_alias)) half_alias_t;
#define LOAD_W(p, i) ((float)((const half_alias_t *)(p))[i])
#elif defined(MODEL_WEIGHT_F32)
#define LOAD_W(p, i) ((p)[i])
#endif

#if LLAMA_PROFILE
uint32_t llama_prof[4]; // matmul, attention scores, softmax, attention output
#define DWT_CYCCNT (*(volatile uint32_t *)0xE0001004)
#define PROF_START() uint32_t prof_t = DWT_CYCCNT
#define PROF(bucket) do { uint32_t now = DWT_CYCCNT; llama_prof[bucket] += now - prof_t; prof_t = now; } while (0)
#define PROF_SKIP() (prof_t = DWT_CYCCNT)
#else
#define PROF_START()
#define PROF(bucket)
#define PROF_SKIP()
#endif

void llama_init(void *kv) {
#if LLAMA_PROFILE
    *(volatile uint32_t *)0xE000EDFC |= 1u << 24; // DEMCR.TRCENA
    *(volatile uint32_t *)0xE0001000 |= 1u;       // DWT_CTRL.CYCCNTENA
#endif
    key_cache = (float *)kv;
    value_cache = key_cache + (size_t)LAYERS * LLAMA_CTX * KV_DIM;
}

static void rmsnorm(float *o, const float *v, const float *weight) {
    float ss = 0.0f;
    for (int i = 0; i < DIM; i++) ss += v[i] * v[i];
    ss = 1.0f / sqrtf(ss / DIM + 1e-5f);
    for (int i = 0; i < DIM; i++) o[i] = weight[i] * (ss * v[i]);
}

#if LLAMA_FASTEXP
// range reduction + Cephes polynomial; much faster here than the library's expf
static inline float exp_f(float v) {
    if (v < -87.0f) return 0.0f;
    if (v > 88.0f) v = 88.0f;
    float z = v * 1.44269504f;
    int n = (int)(z + (z >= 0.0f ? 0.5f : -0.5f));
    float r = v - (float)n * 0.693359375f - (float)n * -2.12194440e-4f;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    union { float f; int32_t i; } u = { p * r * r + r + 1.0f };
    u.i += n * (1 << 23); // times 2^n
    return u.f;
}
#else
#define exp_f expf
#endif

static void softmax(float *v, int n) {
    float max = v[0];
    for (int i = 1; i < n; i++) if (v[i] > max) max = v[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { v[i] = exp_f(v[i] - max); sum += v[i]; }
#if LLAMA_FASTEXP
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) v[i] *= inv;
#else
    for (int i = 0; i < n; i++) v[i] /= sum;
#endif
}

// MATMUL(out, v, wq, l, n, d): out[d] = wq[l][d][n] * v[n]
#if defined(MODEL_WEIGHT_Q8)

// int8 weights (scale per row) x int16 activations (scale per vector), summed in int32
_Static_assert((long long)HIDDEN * 127 * 32767 < 2147483647LL, "accumulator can overflow");
_Static_assert(DIM <= HIDDEN && DIM % 4 == 0 && HIDDEN % 4 == 0, "kernel takes 4 weights at a time");

#ifndef LLAMA_SMLAD
#define LLAMA_SMLAD 0 // 0: plain C, 1: SMLAD, 2: SMLAD on two rows at a time
#endif
#if LLAMA_SMLAD == 2 && (MODEL_DIM % 2 || MODEL_HIDDEN_DIM % 2 || MODEL_KV_DIM % 2 || MODEL_VOCAB_SIZE % 2)
#error "the two-row kernel needs even row counts"
#endif

#if LLAMA_SMLAD
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
#include <arm_acle.h>
#define SXTB16(w) ((uint32_t)__sxtb16(w))
// GCC emits a separate ROR for __sxtb16(__ror(w, 8)); the instruction can rotate for free
static inline uint32_t SXTB16_ROR8(uint32_t w) {
    uint32_t r;
    __asm__("sxtb16 %0, %1, ror #8" : "=r"(r) : "r"(w));
    return r;
}
#define SMLAD(a, b, acc) __smlad((int16x2_t)(a), (int16x2_t)(b), acc)
#else // portable C, so the laptop runs the same kernel
static uint32_t SXTB16(uint32_t w) {
    return (uint16_t)(int8_t)w | (uint32_t)(uint16_t)(int8_t)(w >> 16) << 16;
}
static uint32_t SXTB16_ROR8(uint32_t w) { return SXTB16(w >> 8 | w << 24); }
static int32_t SMLAD(uint32_t a, uint32_t b, int32_t acc) {
    return acc + (int16_t)a * (int16_t)b + (int16_t)(a >> 16) * (int16_t)(b >> 16);
}
#endif
typedef uint32_t __attribute__((may_alias)) word_t;
#endif

#if LLAMA_ACC_HASH
uint32_t llama_acc_hash = 2166136261u;
#endif

#if LLAMA_SMLAD == 2
// noinline: with a constant n, GCC unrolls this completely and runs out of registers
__attribute__((noinline, noclone))
static void dot2_q8(const word_t *w0, const word_t *w1, const word_t *vp, int n4, int32_t *acc) {
    int32_t a0 = 0, a1 = 0;
#pragma GCC unroll 4
    for (int j = 0; j < n4; j++) {
        uint32_t v02 = *vp++, v13 = *vp++, r0 = *w0++, r1 = *w1++;
        a0 = SMLAD(SXTB16(r0), v02, a0);
        a1 = SMLAD(SXTB16(r1), v02, a1);
        a0 = SMLAD(SXTB16_ROR8(r0), v13, a0);
        a1 = SMLAD(SXTB16_ROR8(r1), v13, a1);
    }
    acc[0] = a0;
    acc[1] = a1;
}
#endif

static void acc_done(float *out, int32_t acc, float scale) {
#if LLAMA_ACC_HASH
    llama_acc_hash = (llama_acc_hash ^ (uint32_t)acc) * 16777619u;
#endif
    *out = (float)acc * scale;
}

static void matmul_q8(float *restrict out, const float *restrict v,
                      const int8_t *restrict w, const float *restrict scale, int n, int d) {
    static int16_t vq[HIDDEN] __attribute__((aligned(4)));
    float peak = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(v[i]); if (a > peak) peak = a; }
    const float to_int = peak > 0.0f ? 32767.0f / peak : 0.0f;
    const float from_int = peak / 32767.0f;
    for (int i = 0; i < n; i++) {
        float f = v[i] * to_int;
        int r = (int)(f + (f >= 0.0f ? 0.5f : -0.5f));
        r = r > 32767 ? 32767 : r < -32767 ? -32767 : r;
#if LLAMA_SMLAD
        // groups of four stored as 0 2 1 3, the order SXTB16 unpacks weights
        static const int8_t slot[4] = {0, 2, 1, 3};
        vq[(i & ~3) + slot[i & 3]] = (int16_t)r;
#else
        vq[i] = (int16_t)r;
#endif
    }
#if LLAMA_SMLAD == 2
    for (int row = 0; row < d; row += 2, w += 2 * n) {
        int32_t acc[2];
        dot2_q8((const word_t *)w, (const word_t *)(w + n), (const word_t *)vq, n / 4, acc);
        acc_done(&out[row], acc[0], scale[row] * from_int);
        acc_done(&out[row + 1], acc[1], scale[row + 1] * from_int);
    }
#else
    for (int row = 0; row < d; row++) {
        int32_t acc = 0;
#if LLAMA_SMLAD
        const word_t *wp = (const word_t *)w, *vp = (const word_t *)vq;
        for (int j = n / 4; j > 0; j--) {
            uint32_t w4 = *wp++;
            acc = SMLAD(SXTB16(w4), vp[0], acc);
            acc = SMLAD(SXTB16_ROR8(w4), vp[1], acc);
            vp += 2;
        }
#else
        for (int j = 0; j < n; j++) acc += w[j] * vq[j];
#endif
        w += n;
        acc_done(&out[row], acc, scale[row] * from_int);
    }
#endif
}
#define MATMUL(out, v, name, l, n, d) \
    matmul_q8(out, v, w_##name + (size_t)(l) * (n) * (d), s_##name + (l) * (d), n, d)

#else

static void matmul(float *restrict out, const float *restrict v,
                   const model_w_t *restrict w, int n, int d) {
    for (int i = 0; i < d; i++, w += n) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += LOAD_W(w, j) * v[j];
        out[i] = acc;
    }
}
#define MATMUL(out, v, name, l, n, d) matmul(out, v, w_##name + (size_t)(l) * (n) * (d), n, d)

#endif

float *llama_forward(int token, int pos) {
    const model_w_t *emb = w_tok_emb + (size_t)token * DIM;
#if defined(MODEL_WEIGHT_Q8)
    for (int i = 0; i < DIM; i++) x[i] = (float)emb[i] * s_tok_emb[token];
#else
    for (int i = 0; i < DIM; i++) x[i] = LOAD_W(emb, i);
#endif

    const float *rope_cos = w_rope_cos + pos * (HEAD / 2);
    const float *rope_sin = w_rope_sin + pos * (HEAD / 2);
    PROF_START();
    const float att_div = sqrtf((float)HEAD);

    for (int l = 0; l < LAYERS; l++) {
        float *keys = key_cache + (size_t)l * LLAMA_CTX * KV_DIM;
        float *values = value_cache + (size_t)l * LLAMA_CTX * KV_DIM;
        float *k = keys + pos * KV_DIM, *v = values + pos * KV_DIM;

        rmsnorm(xb, x, w_rms_att + l * DIM);
        PROF_SKIP();
        MATMUL(q, xb, wq, l, DIM, DIM);
        MATMUL(k, xb, wk, l, DIM, KV_DIM);
        MATMUL(v, xb, wv, l, DIM, KV_DIM);
        PROF(0);

        for (int i = 0; i < DIM; i += 2) {
            float c = rope_cos[(i % HEAD) / 2], s = rope_sin[(i % HEAD) / 2];
            float a = q[i], b = q[i + 1];
            q[i] = a * c - b * s;
            q[i + 1] = a * s + b * c;
            if (i < KV_DIM) {
                a = k[i]; b = k[i + 1];
                k[i] = a * c - b * s;
                k[i + 1] = a * s + b * c;
            }
        }

        // KV_MUL query heads share each key/value head
        PROF_SKIP();
        for (int h = 0; h < HEADS; h++) {
            const float *qh = q + h * HEAD;
            const int off = (h / KV_MUL) * HEAD;
            const float *kt = keys + off;
            for (int t = 0; t <= pos; t++, kt += KV_DIM) {
                float score = 0.0f;
                for (int i = 0; i < HEAD; i++) score += qh[i] * kt[i];
                att[t] = score / att_div;
            }
            PROF(1);
            softmax(att, pos + 1);
            PROF(2);

            float *out = xb + h * HEAD;
            memset(out, 0, HEAD * sizeof(float));
            const float *vt = values + off;
            for (int t = 0; t <= pos; t++, vt += KV_DIM) {
                float a = att[t];
                for (int i = 0; i < HEAD; i++) out[i] += a * vt[i];
            }
            PROF(3);
        }
        MATMUL(xb2, xb, wo, l, DIM, DIM);
        PROF(0);
        for (int i = 0; i < DIM; i++) x[i] += xb2[i];

        // w2(silu(w1(x)) * w3(x))
        rmsnorm(xb, x, w_rms_ffn + l * DIM);
        PROF_SKIP();
        MATMUL(hb, xb, w1, l, DIM, HIDDEN);
        MATMUL(hb2, xb, w3, l, DIM, HIDDEN);
        PROF(0);
        for (int i = 0; i < HIDDEN; i++)
            hb[i] = hb[i] * (1.0f / (1.0f + exp_f(-hb[i]))) * hb2[i];
        PROF_SKIP();
        MATMUL(xb, hb, w2, l, HIDDEN, DIM);
        PROF(0);
        for (int i = 0; i < DIM; i++) x[i] += xb[i];
    }

    rmsnorm(x, x, w_rms_final);
    PROF_SKIP();
#if MODEL_SHARED_CLASSIFIER
    MATMUL(logits, x, tok_emb, 0, DIM, VOCAB);
#else
    MATMUL(logits, x, wcls, 0, DIM, VOCAB);
#endif
    PROF(0);
    return logits;
}
