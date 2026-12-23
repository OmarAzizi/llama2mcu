// Mean next-token loss (nats) per token and per character on TinyStories text.
// usage: eval_loss <stories.txt> <n_stories>   (stories end with <|endoftext|>)
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"
#include "text.h"
int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s <stories.txt> <n>\n", argv[0]); return 2; }
    static char buf[4 << 20];
    static int tok[8192];
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    buf[fread(buf, 1, sizeof buf - 1, f)] = '\0';
    fclose(f);
    llama_init(malloc(LLAMA_KV_BYTES));
    double loss = 0;
    long count = 0, chars = 0;
    int stories = 0, truncated = 0;
    for (char *s = buf, *e; stories < atoi(argv[2]) && (e = strstr(s, "<|endoftext|>")); s = e + 13) {
        *e = '\0';
        while (*s == '\n' || *s == ' ') s++;
        for (char *z = e; z > s && (z[-1] == '\n' || z[-1] == ' ');) *--z = '\0';
        int n = text_encode(s, tok, 8192);
        if (n < 2) continue;
        stories++;
        truncated += n - 1 > LLAMA_CTX; // tokens past the context are not scored
        for (int i = 0; i + 1 < n && i < LLAMA_CTX; i++) {
            const float *l = llama_forward(tok[i], i);
            double max = l[0], sum = 0;
            for (int j = 1; j < MODEL_VOCAB_SIZE; j++) if (l[j] > max) max = l[j];
            for (int j = 0; j < MODEL_VOCAB_SIZE; j++) sum += exp(l[j] - max);
            loss -= l[tok[i + 1]] - max - log(sum);
            chars += (long)strlen(text_decode(tok[i], tok[i + 1]));
            count++;
        }
    }
    printf("%s: %d stories, %ld tokens, loss %.4f, truncated %d, %ld chars, loss/char %.4f",
           MODEL_WEIGHT_FORMAT, stories, count, loss / count, truncated, chars, loss / chars);
#if LLAMA_ACC_HASH
    printf(", accumulator hash %08x", llama_acc_hash);
#endif
    putchar('\n');
#if LLAMA_CALIBRATE
    for (int i = 0; i < MODEL_N_TENSORS; i++) printf("CALIB %s %ld\n", model_tensor_names[i], (long)llama_cal_max[i]);
#endif
    return 0;
}
