// Tokenizer and sampler. Derived from llama2.c (Andrej Karpathy, MIT).
#include "text.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char *piece(int id) { return vocab_data + vocab_offset[id]; }

static int lookup(const char *s) {
    int lo = 0, hi = VOCAB_SIZE - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, c = strcmp(s, piece(vocab_sorted[mid]));
        if (c == 0) return vocab_sorted[mid];
        if (c < 0) hi = mid - 1; else lo = mid + 1;
    }
    return -1;
}

int text_encode(const char *text, int *tokens, int max_tokens) {
    int n = 0;
    if (max_tokens < 1) return -1;
    tokens[n++] = TOKEN_BOS;
    if (text[0]) { // sentencepiece prepends a space
        if (n >= max_tokens) return -1;
        tokens[n++] = lookup(" ");
    }
    // one token per UTF-8 code point, falling back to bytes or <unk>
    for (const char *c = text; *c;) {
        char buf[5];
        int len = 0;
        do buf[len++] = *c++; while ((*c & 0xC0) == 0x80 && len < 4);
        buf[len] = '\0';
        int id = lookup(buf);
#if VOCAB_BYTE_TOKENS
        if (n + (id < 0 ? len : 1) > max_tokens) return -1;
        if (id >= 0) tokens[n++] = id;
        else for (int i = 0; i < len; i++) tokens[n++] = (unsigned char)buf[i] + VOCAB_BYTE_FIRST;
#else
        if (n + 1 > max_tokens) return -1;
        tokens[n++] = id >= 0 ? id : VOCAB_UNK;
#endif
    }
    // merge the best-scoring adjacent pair until none is left
    for (;;) {
        char buf[2 * VOCAB_MAX_TOKEN_LEN + 1];
        float best = -1e10f;
        int best_id = -1, best_i = -1;
        for (int i = 0; i < n - 1; i++) {
            const char *a = piece(tokens[i]), *b = piece(tokens[i + 1]);
            size_t la = strlen(a), lb = strlen(b);
            if (la + lb >= sizeof buf) continue; // longer than any piece
            memcpy(buf, a, la);
            memcpy(buf + la, b, lb + 1);
            int id = lookup(buf);
            if (id >= 0 && vocab_score[id] > best) { best = vocab_score[id]; best_id = id; best_i = i; }
        }
        if (best_i < 0) return n;
        tokens[best_i] = best_id;
        n--;
        for (int i = best_i + 1; i < n; i++) tokens[i] = tokens[i + 1];
    }
}

const char *text_decode(int prev, int token) {
#if VOCAB_BYTE_TOKENS
    static char byte[2];
    if (token >= VOCAB_BYTE_FIRST && token <= VOCAB_BYTE_LAST) {
        byte[0] = (char)(token - VOCAB_BYTE_FIRST);
        return byte;
    }
#endif
    const char *p = piece(token);
    return (prev == TOKEN_BOS && *p == ' ') ? p + 1 : p;
}

int sample_argmax(const float *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (v[i] > v[best]) best = i;
    return best;
}

typedef struct { float p; int id; } prob_t;

static int by_prob_desc(const void *a, const void *b) {
    float pa = ((const prob_t *)a)->p, pb = ((const prob_t *)b)->p;
    return (pa < pb) - (pa > pb);
}

static float random_f32(uint64_t *s) { // xorshift*, in [0, 1)
    *s ^= *s >> 12; *s ^= *s << 25; *s ^= *s >> 27;
    return (float)((uint32_t)((*s * 0x2545F4914F6CDD1Dull) >> 32) >> 8) / 16777216.0f;
}

int sample_topp(float *v, int n, float temperature, float topp, uint64_t *rng) {
    static prob_t cand[VOCAB_SIZE];
    if (n > VOCAB_SIZE) n = VOCAB_SIZE;
    float max = v[0], sum = 0.0f;
    for (int i = 1; i < n; i++) if (v[i] > max) max = v[i];
    for (int i = 0; i < n; i++) { v[i] = expf((v[i] - max) / temperature); sum += v[i]; }
    // tokens below this cutoff cannot be in the top-p set
    const float cutoff = (1.0f - topp) / (float)(n - 1);
    int m = 0;
    for (int i = 0; i < n; i++) {
        float p = v[i] / sum;
        if (p >= cutoff) { cand[m].p = p; cand[m++].id = i; }
    }
    qsort(cand, m, sizeof cand[0], by_prob_desc);
    float cum = 0.0f;
    int last = m - 1;
    for (int i = 0; i < m; i++) { cum += cand[i].p; if (cum > topp) { last = i; break; } }
    float r = random_f32(rng) * cum, cdf = 0.0f;
    for (int i = 0; i <= last; i++) { cdf += cand[i].p; if (r < cdf) return cand[i].id; }
    return cand[last].id;
}
