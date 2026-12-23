# How the compiler works

The compiler turns a model file into code in eight steps. The pictures use the
real numbers for stories260K.

[Back to the README](README.md)

1. **Read the model.** A trained model is tables of decimal numbers, called
   weights. The compiler opens the model file, either a llama2.c checkpoint or a
   Hugging Face Llama model, and takes the tables out. stories260K has 36:

   - 1 token table, which turns each word piece into numbers;
   - 20 attention tables (4 in each of the 5 layers), used to look back at
     earlier words;
   - 15 feed-forward tables (3 in each layer), used to work on the current word.

   After this step both file formats look the same to the compiler.

   <img src="assets/img/read-model.svg" width="720" alt="A model file, llama2.c or Hugging Face, is read into 36 tables of numbers: 1 token table, which turns each word piece into numbers; 20 attention tables, 4 in each of 5 layers, which look back at earlier words; and 15 feed-forward tables, 3 per layer, which work on the current word. Each table holds decimal numbers called weights, 259,328 in all.">

2. **Build the graph.** The compiler then writes down every operation the model
   performs to produce one token, in order. This list is the graph:

   - look the input token up in the token table (1 operation);
   - run 5 layers, each of which looks back at the earlier words (attention) and
     then works on the current word (feed-forward), 16 operations each;
   - give every possible next token a score (3 operations).

   That is 84 operations for stories260K. 36 of them multiply by one of the
   tables, which is the largest single cost at run time. The later steps work on
   this list.

   <img src="assets/img/build-graph.svg" width="720" alt="One token goes in. It is looked up (1 operation), passes through 5 layers of attention, which looks back at earlier words, and feed-forward, which works on the current word (16 operations per layer), and every possible next token is scored (3 operations). The next token comes out. 84 operations in all, always in the same order.">

3. **Quantize.** Decimal numbers take 4 bytes each, and the chip can multiply
   small whole numbers faster, two at a time. So the compiler turns them into
   small whole numbers.

   - Each weight becomes a 1-byte number (int8). Every row of a table has its
     own scale, and weight ≈ whole number × scale. The compiler does this
     once, ahead of time, so the chip only ever stores the small numbers.
   - The input of each multiplication is turned into 2-byte numbers (int16) on
     the chip, with one scale. Inputs get 2 bytes, not 1, to stay accurate: they
     are only held briefly, so the extra space costs little, and the chip's
     multiply instruction works on 2-byte numbers anyway.
   - The chip multiplies and adds whole numbers, then multiplies the result by
     the scales to get decimals back.

   The weights of stories260K shrink from 1,037 KB to 273 KB. Everything other
   than these multiplications stays in decimals.

   <img src="assets/img/quantize.svg" width="720" alt="Example: the weights -0.04, -0.08, 0.28 and 0.17, 4 bytes each, are divided by the row's scale, 0.0022, and rounded to -18, -36, 127 and 77, 1 byte each. At each multiplication the input is turned into whole numbers, the whole numbers are multiplied and added, and the result is multiplied by the scales to give a decimal number again. All the weights shrink from 1,037 KB to 273 KB.">

4. **Remove repeated work.** After step 3, every multiplication first converts
   its input to whole numbers. But some multiplications use the very same input:
   three in the attention part of each layer, and two in the feed-forward part.
   The compiler converts that input once and lets them share the result.

   This takes stories260K from 36 conversions to 21 and makes it about 2% faster,
   with the same output.

   <img src="assets/img/remove-repeats.svg" width="720" alt="Before: one input is converted three times, once before each of three multiplications. After: it is converted once and all three multiplications use that result. In the whole model, 36 conversions become 21.">

5. **Pick a kernel for each matrix.** A kernel is the small routine that does
   one of these multiplications. Almost all the arithmetic is "multiply two
   numbers and add the result to a total", so how the kernel does that matters
   a lot. The compiler can use three:

   - `smlad`, the default. It uses a chip instruction that does two of these
     multiply-and-adds in one step. It also works on two rows of the table
     together, so each input value is read once for both.
   - `plain`, a simple loop that does one at a time.
   - `cmsis`, the routine from Arm's library
     (`arm_nn_vec_mat_mult_t_s16`).

   <img src="assets/img/kernel-steps.svg" width="720" alt="To add up 2×5, 3×6, 1×7 and 4×8, the plain loop takes four steps, reaching 10, 28, 35 and 67. The smlad kernel takes two steps, reaching 28 and 67. Measured on the board on stories260K: plain 46.1 tokens per second, cmsis 64.4, smlad 82.6.">

6. **Place the weights.** The chip has two kinds of memory. Flash is large and
   holds the program, including all the tables. RAM is faster to read but
   smaller, and it is also needed for other things. So the compiler picks the
   biggest tables that fit a set amount of RAM, and they are copied there when
   the board starts.

   For stories260K that is 25 of the 36 tables (235 KB). The other 11, all small,
   are read from flash. This makes the model about 10% faster.

   A larger model may not fit in the program's flash at all. With `--spare` the
   compiler puts the tables that are not in RAM into flash that Arduino leaves
   unused, as the [1.1M model](MODEL_1M.md) does.

   <img src="assets/img/place-weights.svg" width="720" alt="The 25 biggest tables, 235 KB, are copied from flash to RAM when the board starts; 11 small tables, 25 KB, stay in flash. Measured on the board on stories260K: 75.1 tokens per second with all tables read from flash, 82.6 with the biggest ones in RAM.">

7. **Plan memory.** Each operation writes its result somewhere in RAM, and
   most results are only needed for a moment. So the compiler works out when
   each one is last used, and lets the next one reuse its space.

   For example, four results in each layer take turns in the same 256 bytes.
   All the working space of stories260K is 4,664 bytes.

   <img src="assets/img/plan-memory.svg" width="720" alt="Without planning, four results each get their own space, 1,024 bytes in all. With planning, they take turns in one space of 256 bytes, because each is finished with before the next one is written.">

8. **Emit the code.** Finally the compiler writes the program that runs on the
   chip. A general program would look up what to do next, and how big it is, as
   it goes. The generated code has all of that decided already: it lists the
   operations one after another, with a kernel made for each table width.

   <img src="assets/img/emit-code.svg" width="720" alt="A general program loops over the layers and operations, looking up what each one is and how big it is for every token. The compiler instead writes the operations out one after another: convert the input, multiply by table 1, table 2, table 3, and so on, so the chip only has to do the work.">

**KV cache.** A model writes one token at a time, and to choose each one it
looks back at all the tokens before it. What it needs from each of those is two
short lists of numbers, a key and a value. They never change once computed.

Without a cache, the model would run every earlier token through itself again
to get them, for every new token. With the cache, it computes them once, keeps
them, and runs only the newest token. Over a 256-token story that is 256 runs
in place of 32,896, which is what makes generating text on a chip this small
practical.

<img src="assets/img/kv-cache-blocks.svg" width="720" alt="Writing 'Once upon a time' token by token. Without a cache the model starts over each time and computes 1, then 2, then 3, then 4 tokens: 10 in all. With the KV cache the earlier ones are read back and only the newest is computed: 4 in all. For 256 tokens that is 32,896 without the cache and 256 with it.">

The idea is standard for language models. Here it is shared between the
compiler and the runtime, the fixed code that the compiler includes in every
program it generates:

- **The runtime** has the attention code, which reads the cached keys and values
  of all earlier positions.
- **The compiler** works out where each layer's entry for the current position
  goes, and makes the two multiplications that produce the key and value write
  straight there, so nothing is copied. It does this in step 7, while planning
  memory:

  ```
  krow0 = key_cache + position of this token in layer 0
  multiply by table Wk, writing into krow0
  attention, reading layer 0's cache up to this token
  ```

The cache is the largest user of RAM: 328 KB for stories260K with room for 256
tokens. Attention reads more of it as a story grows, so tokens come more slowly.

With `--kv fp16` the cache is stored in half precision, 164 KB. Each key and value
is then computed first and converted as it is stored, and attention converts
them back as it reads. On stories260K and TinyStories-656K the output is the
same. The [1.1M model](MODEL_1M.md) needs this to fit.
