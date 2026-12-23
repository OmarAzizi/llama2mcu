// Greedy reference outputs from llama2.c's unmodified run.c
// (Andrej Karpathy, MIT: https://github.com/karpathy/llama2.c).
//
// usage: ref_dump <checkpoint.bin> <tokenizer.bin> <out_prefix> <steps> <prompt>
// writes <out_prefix>.tokens.txt  line 1: n_prompt_tokens n_steps; then "pos token next"
//        <out_prefix>.logits.bin  float32, n_steps x vocab_size
//        <out_prefix>.txt         the decoded text

#define TESTING // leaves out run.c's own main()
#include "../third_party/llama2.c/run.c"

int main(int argc, char *argv[]) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s <checkpoint> <tokenizer> <out_prefix> <steps> <prompt>\n", argv[0]);
        return 1;
    }
    char *checkpoint = argv[1], *tok_path = argv[2], *prefix = argv[3], *prompt = argv[5];
    int steps = atoi(argv[4]);

    Transformer transformer;
    build_transformer(&transformer, checkpoint);
    Config *c = &transformer.config;
    if (steps <= 0 || steps > c->seq_len) steps = c->seq_len;
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tok_path, c->vocab_size);

    int num_prompt_tokens = 0;
    int *prompt_tokens = malloc((strlen(prompt) + 3) * sizeof(int));
    encode(&tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);

    char path[1024];
    snprintf(path, sizeof path, "%s.logits.bin", prefix);
    FILE *flog = fopen(path, "wb");
    snprintf(path, sizeof path, "%s.txt", prefix);
    FILE *ftxt = fopen(path, "w");
    if (!flog || !ftxt) { fprintf(stderr, "cannot open output files for %s\n", prefix); return 1; }

    int *fed = malloc(steps * sizeof(int)), *chosen = malloc(steps * sizeof(int));
    int token = prompt_tokens[0], pos = 0, n = 0;
    // generate() from run.c at temperature 0
    while (pos < steps) {
        float *logits = forward(&transformer, token, pos);
        fwrite(logits, sizeof(float), c->vocab_size, flog);
        int next = (pos < num_prompt_tokens - 1) ? prompt_tokens[pos + 1]
                                                 : sample_argmax(logits, c->vocab_size);
        fed[n] = token; chosen[n] = next; n++;
        pos++;
        if (next == 1) break; // BOS ends the story
        fputs(decode(&tokenizer, token, next), ftxt);
        token = next;
    }
    fputc('\n', ftxt);
    fclose(flog); fclose(ftxt);

    snprintf(path, sizeof path, "%s.tokens.txt", prefix);
    FILE *ftok = fopen(path, "w");
    fprintf(ftok, "%d %d\n", num_prompt_tokens, n);
    for (int i = 0; i < n; i++) fprintf(ftok, "%d %d %d\n", i, fed[i], chosen[i]);
    fclose(ftok);

    printf("%s: config dim=%d hidden=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d | prompt tokens=%d steps=%d\n",
           prefix, c->dim, c->hidden_dim, c->n_layers, c->n_heads, c->n_kv_heads,
           c->vocab_size, c->seq_len, num_prompt_tokens, n);
    return 0;
}
