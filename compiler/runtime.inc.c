/* Helpers shared by every generated model. */
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { DIM = MODEL_DIM, HEADS = MODEL_N_HEADS, KV_DIM = MODEL_KV_DIM, HEAD = MODEL_HEAD_SIZE,
       KV_MUL = MODEL_N_HEADS / MODEL_N_KV_HEADS };

#if MODEL_KV_FP16 || MODEL_WEIGHT_Q4
#if defined(__ARM_FP16_FORMAT_IEEE)
typedef __fp16 half_t;
#else
typedef _Float16 half_t;
#endif
#endif
#if MODEL_KV_FP16
typedef half_t __attribute__((may_alias)) kv_t;
#elif MODEL_KV_INT8
typedef int8_t kv_t;
#else
typedef float kv_t;
#endif

static kv_t *key_cache, *value_cache; /* [layers][LLAMA_CTX][KV_DIM] */
static float att[LLAMA_CTX];
#if MODEL_KV_INT8
static float *key_scale, *value_scale; /* [layers][LLAMA_CTX][key/value heads] */
#endif

#if LLAMA_PROFILE /* cycle counter, board only */
uint32_t llama_prof[4]; /* matmul, attention scores, softmax, attention output */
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
    key_cache = (kv_t *)kv;
    value_cache = key_cache + (size_t)MODEL_N_LAYERS * LLAMA_CTX * KV_DIM;
#if MODEL_KV_INT8
    key_scale = (float *)(value_cache + (size_t)MODEL_N_LAYERS * LLAMA_CTX * KV_DIM);
    value_scale = key_scale + (size_t)MODEL_N_LAYERS * LLAMA_CTX * MODEL_N_KV_HEADS;
#endif
#if LLAMA_PROFILE
    *(volatile uint32_t *)0xE000EDFC |= 1u << 24; /* DEMCR.TRCENA */
    *(volatile uint32_t *)0xE0001000 |= 1u;       /* DWT_CTRL.CYCCNTENA */
#endif
}

#if LLAMA_FASTEXP
/* range reduction + Cephes polynomial; much faster here than the library's expf */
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
    u.i += n * (1 << 23); /* times 2^n */
    return u.f;
}
#else
#define exp_f expf
#endif

static void rmsnorm(float *o, const float *v, const float *weight, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += v[i] * v[i];
    ss = 1.0f / sqrtf(ss / n + MODEL_RMS_EPS);
    for (int i = 0; i < n; i++) o[i] = weight[i] * (ss * v[i]);
}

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

static void rope(float *v, int n, const float *c, const float *s) {
    for (int i = 0; i < n; i += 2) {
        float cs = c[(i % HEAD) / 2], sn = s[(i % HEAD) / 2];
        float a = v[i], b = v[i + 1];
        v[i] = a * cs - b * sn;
        v[i + 1] = a * sn + b * cs;
    }
}

#if MODEL_KV_FP16
static void kv_narrow(kv_t *row, const float *v, int n) {
    for (int i = 0; i < n; i++) row[i] = (half_t)v[i];
}

/* two neighbouring cache entries as floats; heads and rows have even sizes */
#if defined(__ARM_FP16_FORMAT_IEEE)
typedef float __attribute__((may_alias)) pair_t;
#endif
static inline void kv_pair(const kv_t *p, float *a, float *b) {
#if defined(__ARM_FP16_FORMAT_IEEE)
    const float w = *(const pair_t *)p; /* one load for both halves */
    __asm__("vcvtb.f32.f16 %0, %1" : "=t"(*a) : "t"(w));
    __asm__("vcvtt.f32.f16 %0, %1" : "=t"(*b) : "t"(w));
#else
    *a = (float)p[0];
    *b = (float)p[1];
#endif
}
#endif

/* KV_MUL query heads share each key/value head */
#if !MODEL_KV_INT8 /* the int8 version needs quantize() and is at the end */
static void attention(float *out, const float *q, const kv_t *keys, const kv_t *values, int pos) {
    const float att_div = sqrtf((float)HEAD);
    PROF_START();
    for (int h = 0; h < HEADS; h++) {
        const float *qh = q + h * HEAD;
        const int off = (h / KV_MUL) * HEAD;
        const kv_t *kt = keys + off;
        for (int t = 0; t <= pos; t++, kt += KV_DIM) {
            float score = 0.0f;
#if MODEL_KV_FP16
            for (int i = 0; i < HEAD; i += 2) {
                float k0, k1;
                kv_pair(kt + i, &k0, &k1);
                score += qh[i] * k0;
                score += qh[i + 1] * k1;
            }
#else
            for (int i = 0; i < HEAD; i++) score += qh[i] * kt[i];
#endif
            att[t] = score / att_div;
        }
        PROF(1);
        softmax(att, pos + 1);
        PROF(2);
        float *o = out + h * HEAD;
        memset(o, 0, HEAD * sizeof(float));
        const kv_t *vt = values + off;
        for (int t = 0; t <= pos; t++, vt += KV_DIM) {
            float a = att[t];
#if MODEL_KV_FP16
            for (int i = 0; i < HEAD; i += 2) {
                float v0, v1;
                kv_pair(vt + i, &v0, &v1);
                o[i] += a * v0;
                o[i + 1] += a * v1;
            }
#else
            for (int i = 0; i < HEAD; i++) o[i] += a * vt[i];
#endif
        }
        PROF(3);
    }
}
#endif

#if LLAMA_ACC_HASH /* lets two kernels be compared exactly */
uint32_t llama_acc_hash = 2166136261u;
#define ACC_HASH(acc) (llama_acc_hash = (llama_acc_hash ^ (uint32_t)(acc)) * 16777619u)
#else
#define ACC_HASH(acc)
#endif
#if LLAMA_CALIBRATE /* largest accumulator per matrix, for --kernel cmsis */
int32_t llama_cal_max[MODEL_N_TENSORS];
static int cal_site;
#define CAL_SITE(i) (cal_site = (i))
#define ACC_CAL(acc) do { int32_t m = (acc) < 0 ? -(acc) : (acc); \
                          if (m > llama_cal_max[cal_site]) llama_cal_max[cal_site] = m; } while (0)
#else
#define CAL_SITE(i)
#define ACC_CAL(acc)
#endif
#define ACC_DONE(dst, acc, s) do { ACC_HASH(acc); ACC_CAL(acc); (dst) = (float)(acc) * (s); } while (0)

#if QORDER_SMLAD
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
#include <arm_acle.h>
#define SXTB16(w) ((uint32_t)__sxtb16(w))
static inline uint32_t SXTB16_ROR8(uint32_t w) { /* SXTB16 rotates its operand for free */
    uint32_t r;
    __asm__("sxtb16 %0, %1, ror #8" : "=r"(r) : "r"(w));
    return r;
}
#define SMLAD(a, b, acc) __smlad((int16x2_t)(a), (int16x2_t)(b), acc)
#else /* portable C, so the laptop runs the same kernels */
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

#if MODEL_WEIGHT_Q4
typedef half_t __attribute__((may_alias)) scale_t; /* float16, stored as bit patterns */

#if LLAMA_ACC_HASH /* hashes each row's sum of scaled blocks */
#define SUM_DONE(dst, sum, s) do { union { float f; uint32_t u; } b_ = {(sum)}; ACC_HASH(b_.u); (dst) = (sum) * (s); } while (0)
#else
#define SUM_DONE(dst, sum, s) ((dst) = (sum) * (s))
#endif

#if QORDER_SMLAD
/* Eight 4-bit weights against eight activations. Masking gives the weights times
   16 as two sets of four bytes, which SXTB16 unpacks like int8 weights. */
__attribute__((always_inline)) static inline int32_t dot4(uint32_t x, uint32_t v02, uint32_t v13,
                                                          uint32_t v46, uint32_t v57, int32_t acc) {
    const uint32_t lo = x << 4 & 0xF0F0F0F0u, hi = x & 0xF0F0F0F0u;
    acc = SMLAD(SXTB16(lo), v02, acc);
    acc = SMLAD(SXTB16_ROR8(lo), v13, acc);
    acc = SMLAD(SXTB16(hi), v46, acc);
    return SMLAD(SXTB16_ROR8(hi), v57, acc);
}
#endif

/* one row of the token table, as floats */
static void embed4(float *x, const uint8_t *e, const uint16_t *scale, int n, int block) {
    const scale_t *s = (const scale_t *)scale;
    for (int i = 0; i < n; i += 8, e += 4) {
        const float step = (float)s[i / block];
        for (int k = 0; k < 4; k++) {
            x[i + k] = (float)(int8_t)(e[k] << 4) * step;
            x[i + 4 + k] = (float)(int8_t)(e[k] & 0xF0) * step;
        }
    }
}
#endif

/* int16 with one scale per vector; returns the value of one step. For the SMLAD
   kernels each group of four is stored as 0 2 1 3, the order SXTB16 unpacks weights. */
static float quantize(int16_t *restrict vq, const float *restrict v, int n) {
    float peak = 0.0f;
    for (int i = 0; i < n; i++) { float a = fabsf(v[i]); if (a > peak) peak = a; }
    const float to_int = peak > 0.0f ? 32767.0f / peak : 0.0f;
    for (int i = 0; i < n; i++) {
        float f = v[i] * to_int;
        int r = (int)(f + (f >= 0.0f ? 0.5f : -0.5f));
        r = r > 32767 ? 32767 : r < -32767 ? -32767 : r;
#if QORDER_SMLAD
        static const int8_t slot[4] = {0, 2, 1, 3};
        vq[(i & ~3) + slot[i & 3]] = (int16_t)r;
#else
        vq[i] = (int16_t)r;
#endif
    }
    return peak / 32767.0f;
}

#if MODEL_KV_INT8
/* int8 cache with one scale for each head of a stored key or value */
static void kv_pack(int8_t *row, float *scale, const float *v, int n) {
    for (int h = 0; h * HEAD < n; h++, v += HEAD, row += HEAD) {
        float peak = 0.0f;
        for (int i = 0; i < HEAD; i++) { float a = fabsf(v[i]); if (a > peak) peak = a; }
        const float to_int = peak > 0.0f ? 127.0f / peak : 0.0f;
        for (int i = 0; i < HEAD; i++) {
            float f = v[i] * to_int;
            int r = (int)(f + (f >= 0.0f ? 0.5f : -0.5f));
            row[i] = (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
        }
        scale[h] = peak / 127.0f;
    }
}

/* attention() for the int8 cache: the query is quantized to int16, so the scores
   are integer dot products; the values are summed as floats */
static void attention(float *out, const float *q, const int8_t *keys, const float *kscale,
                      const int8_t *values, const float *vscale, int pos) {
    static int16_t qq[DIM] __attribute__((aligned(4)));
    PROF_START();
    const float qstep = quantize(qq, q, DIM) / sqrtf((float)HEAD);
    for (int h = 0; h < HEADS; h++) {
        const int kh = h / KV_MUL;
        const int8_t *kt = keys + kh * HEAD;
        for (int t = 0; t <= pos; t++, kt += KV_DIM) {
            int32_t acc = 0;
#if QORDER_SMLAD
            const word_t *kw = (const word_t *)kt, *qw = (const word_t *)(qq + h * HEAD);
            for (int i = 0; i < HEAD / 4; i++, qw += 2) {
                const uint32_t x = *kw++;
                acc = SMLAD(SXTB16(x), qw[0], acc);
                acc = SMLAD(SXTB16_ROR8(x), qw[1], acc);
            }
#else
            for (int i = 0; i < HEAD; i++) acc += kt[i] * qq[h * HEAD + i];
#endif
            att[t] = (float)acc * (qstep * kscale[t * MODEL_N_KV_HEADS + kh]);
        }
        PROF(1);
        softmax(att, pos + 1);
        PROF(2);
        float *o = out + h * HEAD;
        memset(o, 0, HEAD * sizeof(float));
        const int8_t *vt = values + kh * HEAD;
        for (int t = 0; t <= pos; t++, vt += KV_DIM) {
            const float a = att[t] * vscale[t * MODEL_N_KV_HEADS + kh];
            for (int i = 0; i < HEAD; i++) o[i] += a * (float)vt[i];
        }
        PROF(3);
    }
}
#endif
