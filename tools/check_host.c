// Runs the engine on the laptop and compares it with saved reference outputs.
//
// usage: check_host <ref_prefix> <prompt> [max_abs_logit_diff]
//        check_host <ref_prefix> <prompt> top1 <min_fraction> <out_prefix>
// Float formats: greedy tokens must equal the reference.
// int8: the top prediction must agree on min_fraction of positions (logits are
// compared while feeding the reference tokens); the engine's own greedy tokens
// go to <out_prefix>.tokens.txt for tools/check_board.py.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#include "text.h"

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <ref_prefix> <prompt> [tol]\n", argv[0]); return 2; }
    char path[1024];
    int np, n;
    snprintf(path, sizeof path, "%s.tokens.txt", argv[1]);
    FILE *f = fopen(path, "r");
    if (!f || fscanf(f, "%d %d", &np, &n) != 2) { fprintf(stderr, "cannot read %s\n", path); return 2; }
    int *fed = malloc(n * sizeof *fed), *ref = malloc(n * sizeof *ref), p;
    for (int i = 0; i < n; i++)
        if (fscanf(f, "%d %d %d", &p, &fed[i], &ref[i]) != 3) { fprintf(stderr, "bad %s\n", path); return 2; }
    fclose(f);
    float *rl = malloc((size_t)n * MODEL_VOCAB_SIZE * sizeof *rl);
    snprintf(path, sizeof path, "%s.logits.bin", argv[1]);
    f = fopen(path, "rb");
    if (!f || fread(rl, sizeof(float) * MODEL_VOCAB_SIZE, n, f) != (size_t)n) { fprintf(stderr, "bad %s\n", path); return 2; }
    fclose(f);
    if (n > LLAMA_CTX) n = LLAMA_CTX;

    int fail = 0, prompt[LLAMA_CTX];
    int got_np = text_encode(argv[2], prompt, LLAMA_CTX);
    int enc_ok = got_np == np;
    for (int i = 0; enc_ok && i < np; i++) enc_ok = prompt[i] == fed[i];
    fail |= !enc_ok;

    llama_init(malloc(LLAMA_KV_BYTES));
    double worst = 0;
    int top1 = 0;
    for (int i = 0; i < n; i++) {
        const float *a = llama_forward(fed[i], i), *b = rl + (size_t)i * MODEL_VOCAB_SIZE;
        for (int j = 0; j < MODEL_VOCAB_SIZE; j++) { double d = fabs((double)a[j] - b[j]); if (!(d <= worst)) worst = d; }
        top1 += sample_argmax(a, MODEL_VOCAB_SIZE) == sample_argmax(b, MODEL_VOCAB_SIZE);
    }
    int lossy = argc == 6 && !strcmp(argv[3], "top1");
    if (lossy) fail |= top1 < atof(argv[4]) * n;
    else if (argc > 3 && !(worst <= atof(argv[3]))) fail = 1;

    int same = 0, tok = fed[0];
    for (; same < n; same++) {
        const float *a = llama_forward(tok, same);
        int next = same < np - 1 ? fed[same + 1] : sample_argmax(a, MODEL_VOCAB_SIZE);
        if (next != ref[same]) break;
        tok = next;
    }
    if (!lossy) fail |= same != n;
    if (lossy) {
        static int f2[LLAMA_CTX], c2[LLAMA_CTX];
        int m = 0;
        for (tok = fed[0]; m < LLAMA_CTX;) {
            const float *a = llama_forward(tok, m);
            int next = m < np - 1 ? fed[m + 1] : sample_argmax(a, MODEL_VOCAB_SIZE);
            f2[m] = tok; c2[m++] = next;
            if (TOKEN_IS_END(next)) break;
            tok = next;
        }
        snprintf(path, sizeof path, "%s.tokens.txt", argv[5]);
        f = fopen(path, "w");
        if (!f) { perror(path); return 2; }
        fprintf(f, "%d %d\n", np, m);
        for (int i = 0; i < m; i++) fprintf(f, "%d %d %d\n", i, f2[i], c2[i]);
        fclose(f);
    }
    printf("%-5s %s %s: encode %s, greedy tokens %d/%d, top-1 %d/%d, max |logit diff| %.3g\n",
           fail ? "FAIL" : "PASS", MODEL_WEIGHT_FORMAT, argv[1], enc_ok ? "ok" : "WRONG",
           same, n, top1, n, worst);
    return fail;
}
