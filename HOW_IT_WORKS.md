# How the compiler works

The compiler turns a model file into code in eight steps. The pictures use the
real numbers for stories260K, except where they show a small example.

[Back to the README](README.md)

1. **Read the model.** A trained model is tables of decimal numbers, called
   weights. The compiler opens the model file, either a llama2.c checkpoint or a
   Hugging Face Llama model, and takes the tables out. stories260K has 36:

   - 1 token table, which turns each word piece into numbers;
   - 20 attention tables (4 in each of the 5 layers), used to look back at
     earlier words;
   - 15 feed-forward tables (3 in each layer), used to work on the current word.

   After this step both file formats look the same to the compiler.

2. **Build the graph.** The compiler then writes down every operation the model
   performs to produce one token, in order. This list is the graph:

   - look the input token up in the token table (1 operation);
   - run 5 layers, each of which looks back at the earlier words (attention) and
     then works on the current word (feed-forward), 16 operations each;
   - give every possible next token a score (3 operations).

   That is 84 operations for stories260K. 36 of them multiply by one of the
   tables (`matvec` in the animation), which is the largest single cost at run
   time. The later steps work on this list.

   <img src="assets/img/graph.gif" width="720" alt="On the left, the 36 tables of the model: one token table, and four attention tables and three feed-forward tables in each of 5 layers. On the right, the compiler writes down the operations one by one, and each multiplication lights up the table it uses. It ends with 84 steps, 36 of which multiply by a table.">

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

   With `--weight-bits 4` a weight is instead a number from -7 to 7, two to a
   byte, with a scale for every 32 weights of a row. The inputs are handled the
   same way. The [2.8M model](MODEL_3M.md) needs this to fit.

   <img src="assets/img/quantize.gif" width="720" alt="Four weights, -0.04, -0.08, 0.28 and 0.17, 4 bytes each, drop through a line marked divide by 0.0022, then round. They come out as -18, -36, 127 and 77, 1 byte each: four numbers in the space of one. The whole model shrinks from 1,037 KB to 273 KB.">

4. **Remove repeated work.** After step 3, every multiplication first quantizes
   its input, turning it into whole numbers. But some multiplications use the
   very same input: three in the attention part of each layer, and two in the
   feed-forward part. The compiler quantizes that input once and lets them share
   the result.

   This takes stories260K from 36 quantize steps to 21 and makes it about 2%
   faster, with the same output.

   <img src="assets/img/repeats.gif" width="720" alt="Three multiplications each quantize the same input, n2, first. The second and third quantize are crossed out, and all three multiplications use the result of the first.">

5. **Pick a kernel for each matrix.** A kernel is the small routine that does
   one of these multiplications. Almost all the arithmetic is "multiply two
   numbers and add the result to a total", so how the kernel does that matters
   a lot. The compiler can use three:

   - `smlad`, the default. It uses a chip instruction, SMLAD, that does two of
     these multiply-and-adds in one step. It also works on two rows of the table
     together, so each input value is read once for both.
   - `plain`, a simple loop that does one at a time.
   - `cmsis`, the routine from Arm's library
     (`arm_nn_vec_mat_mult_t_s16`).

   For 4-bit weights, `smlad` and `plain` have versions of their own.

   On stories260K the board writes 46.1 tokens per second with `plain`, 64.4 with
   `cmsis` and 82.6 with `smlad`.

   <img src="assets/img/smlad.gif" width="720" alt="Working out 2×5 + 3×6. The plain loop multiplies 2×5, then 3×6, and reaches 28 with two instructions, one after the other. SMLAD holds both pairs at once and reaches 28 with one instruction.">

   Two rows at a time:

   <img src="assets/img/two-rows.gif" width="720" alt="Part of a 64 by 64 table is filled in twice. With one SMLAD the loop covers 2 weights of one row in each step. With two SMLADs it covers 2 weights from each of two rows, 4 weights in each step, using the same inputs for both.">

6. **Place the weights.** The chip has two kinds of memory. Flash is large and
   holds the program, including all the tables. RAM is faster to read but
   smaller, and it is also needed for other things. So the compiler picks the
   biggest tables that fit a set amount of RAM, and they are copied there when
   the board starts.

   For stories260K that is 25 of the 36 tables (235 KB). The other 11, all small,
   are read from flash. This makes the model about 10% faster, 82.6 tokens per
   second against 75.1.

   A larger model may not fit in the program's flash at all. With `--spare` the
   compiler puts the tables that are not in RAM into flash that Arduino leaves
   unused, as the [1.1M](MODEL_1M.md) and [2.8M](MODEL_3M.md) models do.

   <img src="assets/img/place.gif" width="720" alt="All 36 tables sit in flash, in the order the model uses them. The biggest are copied to RAM one by one until the next one has no room. 235 KB are in RAM and 25 KB stay in flash.">

7. **Plan memory.** Each operation writes its result somewhere in RAM, and
   most results are only needed for a moment. So the compiler works out when
   each one is last used, and lets the next one reuse its space.

   For example, four results in each layer take turns in the same 256 bytes.
   All the working space of stories260K is 4,664 bytes. If every result had its
   own space it would be 20,632.

   <img src="assets/img/reuse.gif" width="720" alt="Six operations of one layer write their results into RAM. The result n2 is used by three operations and is then free, so the next result goes into its place. The memory saved is marked at the bottom.">

   The whole model, layer by layer. Each block is one result, as wide as the time
   it is needed and as high as the memory it takes. One result, the list that
   every layer adds to, is needed from start to end; it is counted but not drawn:

   <img src="assets/img/memory.gif" width="720" alt="A graph of memory over time while the model works on one token. With a separate space for every result the pile grows to 20.6 KB. Then the results drop into spaces that are free by then, and 4.7 KB is enough.">

8. **Emit the code.** Finally the compiler writes the program that runs on the
   chip. A general program would look up what to do next, and how big it is, as
   it goes. The generated code has all of that decided already: it lists the
   operations one after another, with a kernel made for each table width.

**KV cache.** A model writes one token at a time, and to choose each one it
looks back at all the tokens before it. What it needs from each of those is two
short lists of numbers, a key and a value. They never change once computed.

Without a cache, the model would run every earlier token through itself again
to get them, for every new token. With the cache, it computes them once, keeps
them, and runs only the newest token. Over a 256-token story that is 256 runs
in place of 32,896, which is what makes generating text on a chip this small
practical.

<img src="assets/img/kv-compare.gif" width="720" alt="Writing Once upon a time there was, word by word. Without the cache the model starts over for every word: 21 runs for 6 words. With the cache it runs only the new word and reads the others back: 6 runs. For a 256-token story that is 32,896 runs without the cache and 256 with it.">

This is the generated code writing a story. Every word is saved in the cache, and
attention reads all the saved words for the next one:

<img src="assets/img/kv-cache.gif" width="720" alt="A word goes into the generated code, forward.c: look it up, attention, feed-forward, score. Attention saves the word in the KV cache in RAM and reads all the saved words. The next word comes out and goes back in, and the cache grows by one word each time.">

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

With `--kv int8` each cached number takes 1 byte, with a scale for each head.
The [2.8M model](MODEL_3M.md) needs this.
