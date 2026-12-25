# Third-party notices

- **llama2.c** by Andrej Karpathy, MIT license, https://github.com/karpathy/llama2.c
  `baseline/llama.c`, `runtime/text.c` and `compiler/runtime.inc.c` are derived from its `run.c`;
  `tools/ref_dump.c` includes it. The two models in `models/` were trained with its training code.
- **EmbedLlama** by Andreas Schuh, MIT license, https://github.com/schuhandreas/embedllama-stm32h7a3
  Guide for the microcontroller port (weights read from flash, precomputed RoPE tables).
- **CMSIS-NN** by Arm, Apache-2.0 license, https://github.com/ARM-software/CMSIS-NN
  Not part of the engine. `make ... KERNEL=cmsis` builds one of its kernels
  (`arm_nn_vec_mat_mult_t_s16`) into the firmware as a speed comparison.
- **stories260K** model and tokenizer by Andrej Karpathy, MIT license, https://huggingface.co/karpathy/tinyllamas
- **TinyStories-656K** model by raincandy-u, Apache-2.0 license, https://huggingface.co/raincandy-u/TinyStories-656K
- **TinyStories** dataset by Ronen Eldan and Yuanzhi Li, CDLA-Sharing-1.0, https://huggingface.co/datasets/roneneldan/TinyStories
  Short stories written by GPT-3.5 and GPT-4. `models/stories1M.bin`, `models/stories3M.bin` and
  `models/tok2048.bin` were trained on it.
- **Rubik** typeface, Copyright 2015 The Rubik Project Authors, SIL Open Font License 1.1, https://github.com/googlefonts/rubik
- **JetBrains Mono** typeface, Copyright 2020 The JetBrains Mono Project Authors, SIL Open Font License 1.1, https://github.com/JetBrains/JetBrainsMono
- **Reenie Beanie** typeface, Copyright (c) 2010 Typeco, SIL Open Font License 1.1, https://fonts.google.com/specimen/Reenie+Beanie

  The pictures are set in these three typefaces. They contain letter shapes only, not the fonts.

The MIT license text for each project follows.

## llama2.c

MIT License

Copyright (c) 2023 Andrej

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## EmbedLlama

MIT License

Copyright (c) 2025 Andreas Schuh

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
