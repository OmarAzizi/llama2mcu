# llama2mcu

A compiler for small language models on a microcontroller. It reads a model of
the Llama architecture and generates the code that runs it on a Cortex-M33. The
target is the STM32U585 on an Arduino UNO Q: 2 MB of flash, 786 KB of RAM, no
external memory.

```
model file  ->  compiler  ->  generated code and weights  ->  firmware
```

The demo firmware writes children's stories on the board's LED matrix. Its
output over Serial:

```
[62 tokens, 118.10 tok/s] ONE DAY, A BOY NAMED TIM WENT FOR A WALK IN THE PARK. HE HAD MANY THINGS, BUT IT WAS A GIFTED SPOT. TIM FELT BAD FOR BEING NAUGHTY.
```

## Benchmarks

All numbers are measured on the board: STM32U585 (Cortex-M33 at 160 MHz),
`arduino:zephyr` core 1.1.0, `-O3`. The benchmark decodes three fixed prompts
greedily with a context of 256 tokens. Every run compares the tokens the board
produces with the laptop's. They are identical in every run below except the
TensorFlow Lite Micro one, which is explained under the tables.

### Speed

Four of the engines run the same int8 weights and differ only in the kernel,
which is the code for the matrix-vector product:

- **Plain loop:** a simple loop with no tuning.
- **Arm CMSIS-NN:** Arm's library kernel, the third-party one.
- **Our hand-written engine:** tuned by hand before the compiler existed.
- **llama2mcu:** the kernels this compiler generates.

The fifth is a complete outside runtime:

- **TensorFlow Lite Micro:** Google's runtime for microcontrollers, with Arm's
  CMSIS-NN kernels, running the same model exported as a TensorFlow Lite graph.

<img src="assets/img/speed-chart.svg" width="840" alt="Bar chart of tokens per second on the STM32U585. stories260K: TensorFlow Lite Micro 13.2, plain loop 46.1, Arm CMSIS-NN 64.4, our hand-written engine 75.5, llama2mcu 82.6. TinyStories-656K: TensorFlow Lite Micro does not fit in flash, plain loop 23.3, Arm CMSIS-NN 44.1, llama2mcu 63.0.">

**stories260K** (dim 64, 5 layers, 8 heads, vocabulary 512), 657 tokens:

| Engine | Tokens per second | Relative |
|---|---|---|
| TensorFlow Lite Micro (third party) | 13.2 | 0.29x |
| Plain loop (untuned) | 46.1 | 1.00x |
| Arm CMSIS-NN (third party) | 64.4 | 1.40x |
| Our hand-written engine | 75.5 | 1.64x |
| **llama2mcu (this compiler)** | **82.6** | **1.79x** |

**TinyStories-656K** (dim 128, 2 layers, 8 heads, vocabulary 2048), 389 tokens:

| Engine | Tokens per second | Relative |
|---|---|---|
| TensorFlow Lite Micro (third party) | does not fit in flash | |
| Plain loop (untuned) | 23.3 | 1.00x |
| Arm CMSIS-NN (third party) | 44.1 | 1.89x |
| **llama2mcu (this compiler)** | **63.0** | **2.70x** |

llama2mcu is 28% faster than Arm's CMSIS-NN kernel on stories260K and 43% faster
on TinyStories-656K. It is 9% faster than our hand-written engine, and about six
times faster than TensorFlow Lite Micro.

**The TensorFlow Lite Micro row is not like-for-like.** Its fixed-shape graph
attends over all 256 positions every time and uses int8 where the others use
int16. Its output also goes wrong after a few tokens, because one operation
rounds differently from desktop TensorFlow Lite.

## How the compiler works

It turns a model file into code in eight steps: read the model, build the graph,
quantize, remove repeated work, pick kernels, place the weights, plan memory and
emit the code. [HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains each step with a
picture, and the KV cache.

## Try it yourself

You need `make`, `gcc` and Python 3 with numpy. For the board you also need an
Arduino UNO Q, arduino-cli 1.6.1, the `arduino:zephyr` core 1.1.0 and the
ArduinoGraphics library:

```sh
arduino-cli core update-index
arduino-cli core install arduino:zephyr@1.1.0
arduino-cli lib install ArduinoGraphics
```

**1. Get the model** (stories260K, 1 MB):

```sh
mkdir -p models
curl -L -o models/stories260K.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/stories260K.bin
curl -L -o models/tok512.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories260K/tok512.bin
```

**2. Run it on the laptop.** No board needed. The first two commands create the
reference outputs with llama2.c's own code. The third compiles the model, builds
the generated code for the laptop and compares its output with them:

```sh
git clone https://github.com/karpathy/llama2.c third_party/llama2.c
make ref
make check ENGINE=gen
```

**3. Run it on the board:**

```sh
make flash-demo ENGINE=gen     # stories on the LED matrix
make flash-bench ENGINE=gen    # the llama2mcu row of the first table
```

The flashing scripts in `tools/` are written for WSL2 on Windows and expect
Arduino's `adb.exe` and `remoteocd.exe` under `third_party/wintools/`. On other
setups, build with `make demo ENGINE=gen` and upload the folder it creates in
`build/` with `arduino-cli upload`; this has not been tested here.

**4. Try the other rows of the tables:**

```sh
make flash-bench ENGINE=gen KERNEL=plain    # plain loop
make flash-bench                            # our hand-written engine
```

The CMSIS-NN kernel needs the library, and a validation text to calibrate on:

```sh
git clone https://github.com/ARM-software/CMSIS-NN third_party/CMSIS-NN
curl -L -r 0-1048575 -o models/valid_excerpt.txt https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
make flash-bench ENGINE=gen KERNEL=cmsis
```

TinyStories-656K:

```sh
for f in config.json model.safetensors tokenizer.json; do
  curl -L --create-dirs -o models/656K/$f https://huggingface.co/raincandy-u/TinyStories-656K/resolve/main/$f
done
make ref ENGINE=gen MODEL=656K                  # needs PyTorch and transformers
make flash-bench ENGINE=gen MODEL=656K RAMKB=220
```

Replace `flash-bench` with `check` to run any of these on the laptop instead.

**5. Compile another model.** Any llama2.c checkpoint or Hugging Face Llama
model that fits the chip:

```sh
python3 -m compiler --model MODEL --tokenizer TOKENIZER --out DIR
```

## Credits

- [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy: the
  reference implementation, the file formats and the stories260K model.
- [EmbedLlama](https://github.com/schuhandreas/embedllama-stm32h7a3) by Andreas
  Schuh: the guide for reading weights in place from flash.
- [CMSIS-NN](https://github.com/ARM-software/CMSIS-NN) by Arm: the kernel used
  as a comparison.
- [TinyStories-656K](https://huggingface.co/raincandy-u/TinyStories-656K) by
  raincandy-u.
- The TinyStories dataset by Ronen Eldan and Yuanzhi Li
  ([arXiv:2305.07759](https://arxiv.org/abs/2305.07759)).
- The [Rubik](https://github.com/googlefonts/rubik) typeface by the Rubik
  Project Authors, used in the pictures.

Licences are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
