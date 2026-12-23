// A small Llama 2 language model writing stories on the Arduino UNO Q's STM32U585.
// Each story is generated on the microcontroller, then scrolled on the LED matrix.
//
//   make demo    stories on the LEDs
//   make bench   fixed prompts, greedy; token ids and speed over Serial

#include <ArduinoGraphics.h>
#include <Arduino_LED_Matrix.h>
#include <zephyr/drivers/entropy.h>
#include "src/llama.h"
#include "src/text.h"

#ifndef STORY_BENCH
#define STORY_BENCH 0
#endif
#ifndef STORY_BUILD
#define STORY_BUILD unnamed
#endif
#ifndef STORY_TRACE
#define STORY_TRACE 0
#endif
#define STORY_STR2(x) #x
#define STORY_STR(x) STORY_STR2(x)

static const float TEMPERATURE = 1.0f, TOP_P = 0.9f;
static const int SOFT_TOKENS = 60; // then stop at the next sentence end
static const int HARD_TOKENS = 100;
static const int SCROLL_MS = 60;   // per LED column

Arduino_LED_Matrix matrix;
static uint64_t rng;

static void scrollText(const char *s) {
  matrix.beginText(13, 1, 0xFFFFFF); // start off the right edge
  matrix.print(s);
  matrix.endText(SCROLL_LEFT);       // blocks while scrolling
}

// Three dots moving around the edge of the matrix, one LED per step.
static void drawThinking(int step) {
  static uint8_t frame[8][13];
  const int perimeter = 2 * (13 + 8) - 4;
  memset(frame, 0, sizeof frame);
  for (int tail = 0; tail < 3; tail++) {
    int p = (step + perimeter - tail) % perimeter;
    if (p < 13) frame[0][p] = 1;
    else if (p < 20) frame[p - 12][12] = 1;
    else if (p < 32) frame[7][31 - p] = 1;
    else frame[38 - p][0] = 1;
  }
  matrix.renderBitmap(frame, 8, 13);
}

// Index just past the last sentence that ends after `from` and outside a
// quotation, or 0. Tokens can span a sentence boundary (". The ").
static size_t lastSentenceEnd(const char *s, size_t n, size_t from) {
  size_t quotes = 0, best = 0;
  for (size_t i = 0; i < n; i++) {
    if (s[i] == '"') quotes++;
    if (s[i] != '.' && s[i] != '!' && s[i] != '?') continue;
    size_t end = i + 1, q = quotes;
    if (end < n && s[end] == '"') { end++; q++; }
    if (q % 2 == 0 && end > from) best = end;
  }
  return best;
}

static void tellStory() {
  static char story[1024];
  size_t len = 0, softFrom = 0;
  int token = TOKEN_BOS, n = 0;
  uint32_t t0 = millis();
  while (n < HARD_TOKENS) {
    drawThinking(n);
    float *logits = llama_forward(token, n);
    int next = sample_topp(logits, MODEL_VOCAB_SIZE, TEMPERATURE, TOP_P, &rng);
    n++;
    if (TOKEN_IS_END(next)) break;
    if (n == SOFT_TOKENS) softFrom = len;
    for (const char *p = text_decode(token, next); *p && len < sizeof story - 1; p++) {
      char c = *p;
      if (c == '\n') c = ' ';
      if (c >= ' ' && c <= '~') story[len++] = c;
    }
    token = next;
    if (n >= SOFT_TOKENS) {
      size_t end = lastSentenceEnd(story, len, softFrom);
      if (end) { len = end; break; }
    }
  }
  uint32_t ms = millis() - t0;
  size_t quotes = 0; // close a quotation cut off by the token limit
  for (size_t i = 0; i < len; i++) quotes += story[i] == '"';
  if (quotes % 2 && len < sizeof story - 1) story[len++] = '"';
  story[len] = '\0';
  for (char *p = story; *p; p++) // capitals read better on the matrix
    if (*p >= 'a' && *p <= 'z') *p -= 'a' - 'A';
  Serial.print("[");
  Serial.print(n);
  Serial.print(" tokens, ");
  Serial.print(ms ? n * 1000.0f / ms : 0.0f);
  Serial.print(" tok/s] ");
  Serial.println(story);
  scrollText(story);
}

#if STORY_TRACE
// Stack high-water mark: fill the unused part of this thread's stack with a
// pattern, then look for the lowest word that was overwritten.
static const uint32_t STACK_FILL = 0x5AC3A55Au;
static uint32_t *stackBottom() {
  return (uint32_t *)k_sched_current_thread_query()->stack_info.start + 128; // stay clear of the kernel's stack guard
}
static void paintStack() {
  volatile uint32_t here;
  for (uint32_t *p = stackBottom(); p < (uint32_t *)((uintptr_t)&here - 256); p++) *p = STACK_FILL;
}
static size_t stackPeak() {
  uint32_t *p = stackBottom();
  while (*p == STACK_FILL) p++;
  return k_sched_current_thread_query()->stack_info.start + k_sched_current_thread_query()->stack_info.size - (uintptr_t)p;
}

// Greedy decoding from an empty prompt through every position, without stopping
// at the end of a story, timing each token. tools/check_trace.py reads it.
static void sweep() {
  static uint32_t us[LLAMA_CTX];
  static int out[LLAMA_CTX];
  int token = TOKEN_BOS;
  for (int n = 0; n < LLAMA_CTX; n++) {
    if (n % 8 == 0) drawThinking(n / 8);
    uint32_t t = micros();
    float *logits = llama_forward(token, n);
    us[n] = micros() - t;
    token = out[n] = sample_argmax(logits, MODEL_VOCAB_SIZE);
  }
  for (int i = 0; i < LLAMA_CTX; i++) {
    if (i % 16 == 0) { Serial.print("SWEEP tok "); Serial.print(i); Serial.print(":"); }
    Serial.print(" ");
    Serial.print(out[i]);
    if (i % 16 == 15 || i == LLAMA_CTX - 1) Serial.println();
  }
  for (int i = 0; i < LLAMA_CTX; i++) {
    if (i % 16 == 0) { Serial.print("SWEEP us "); Serial.print(i); Serial.print(":"); }
    Serial.print(" ");
    Serial.print(us[i]);
    if (i % 16 == 15 || i == LLAMA_CTX - 1) Serial.println();
  }
  Serial.print("MEM kv="); Serial.print((unsigned long)LLAMA_KV_BYTES);
  Serial.print(" stack_size="); Serial.print((unsigned long)k_sched_current_thread_query()->stack_info.size);
  Serial.print(" stack_peak="); Serial.println((unsigned long)stackPeak());
}
#endif

// Greedy decoding of fixed prompts; tools/check_board.py compares the tokens with the laptop's.
static void bench() {
  static const char *const prompts[] = {"", "One day, a little boy named Tim", "The big red ball"};
  static int prompt[64], out[LLAMA_CTX];
#if STORY_TRACE
  paintStack();
#endif
  Serial.print("BEGIN format=" MODEL_WEIGHT_FORMAT);
  if (LLAMA_SMLAD) Serial.print(LLAMA_SMLAD == 2 ? "+smlad2" : "+smlad");
  Serial.print(" build=" STORY_STR(STORY_BUILD)); // checked by tools/bench.sh
  Serial.print(" ctx=");
  Serial.println(LLAMA_CTX);
  for (int p = 0; p < 3; p++) {
    int np = text_encode(prompts[p], prompt, 64), n = 0, token = prompt[0];
    uint32_t us = 0;
    while (n < LLAMA_CTX) {
      if (n % 8 == 0) drawThinking(n / 8);
      uint32_t t = micros();
      float *logits = llama_forward(token, n);
      us += micros() - t;
      int next = n < np - 1 ? prompt[n + 1] : sample_argmax(logits, MODEL_VOCAB_SIZE);
      out[n++] = next;
      if (TOKEN_IS_END(next)) break;
      token = next;
    }
    for (int i = 0; i < n; i++) {
      if (i % 16 == 0) { Serial.print("TOK p"); Serial.print(p); Serial.print(" "); Serial.print(i); Serial.print(":"); }
      Serial.print(" ");
      Serial.print(out[i]);
      if (i % 16 == 15 || i == n - 1) Serial.println();
    }
    Serial.print("PERF p"); Serial.print(p);
    Serial.print(" tokens="); Serial.print(n);
    Serial.print(" us="); Serial.print(us);
    Serial.print(" tok/s="); Serial.println(n * 1e6f / us);
#if LLAMA_PROFILE
    static const char *const part[] = {"matmul", "att-scores", "softmax", "att-output"};
    float rest = us * 160.0f;              // 160 MHz
    Serial.print("PROF p"); Serial.print(p); Serial.print(" kcycles/token:");
    for (int i = 0; i < 4; i++) {
      rest -= llama_prof[i];
      Serial.print(" "); Serial.print(part[i]); Serial.print("="); Serial.print(llama_prof[i] / 1000.0f / n);
      llama_prof[i] = 0;
    }
    Serial.print(" other="); Serial.println(rest / 1000.0f / n);
#endif
  }
#if LLAMA_ACC_HASH
  Serial.print("HASH ");
  Serial.println(llama_acc_hash, HEX);
  llama_acc_hash = 2166136261u;
#endif
#if STORY_TRACE
  sweep();
#endif
  Serial.println("END");
}

void setup() {
  Serial.begin(115200);
  matrix.begin();
  matrix.textFont(Font_5x7);
  matrix.textScrollSpeed(SCROLL_MS);

  void *kv = malloc(LLAMA_KV_BYTES); // too big for the 256 KB static region
  while (!kv) {
    Serial.println("not enough memory for the KV cache");
    scrollText("NO MEMORY");
  }
  llama_init(kv);

#ifdef MODEL_SPARE_COUNT // weights outside the sketch: make sure they are the right ones
  static const uint32_t spare[MODEL_SPARE_COUNT][3] = {MODEL_SPARE_TABLE};
  for (int i = 0; i < MODEL_SPARE_COUNT; i++) {
    const uint32_t *word = (const uint32_t *)spare[i][0];
    uint32_t sum = 0;
    for (uint32_t j = 0; j < spare[i][1]; j++) sum += word[j];
    while (sum != spare[i][2]) {
      Serial.println("the model is not in the spare flash: run make flash-weights");
      scrollText("NO WEIGHTS");
    }
  }
#endif

  // seed from the hardware random number generator
  const struct device *trng = DEVICE_DT_GET(DT_CHOSEN(zephyr_entropy));
  if (!device_is_ready(trng) || entropy_get_entropy(trng, (uint8_t *)&rng, sizeof rng) != 0) {
    Serial.println("hardware RNG unavailable, seeding from the clock");
    rng = micros();
  }
  if (rng == 0) rng = 1;
}

void loop() {
  if (STORY_BENCH) {
    bench();
    delay(3000);
  } else {
    tellStory();
    delay(500);
  }
}
