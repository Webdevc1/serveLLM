# How ServeLLM works

## A request's journey

1. **HTTP** (`server.py`): the chat messages are formatted with the model's chat template and
   tokenized. A `Sequence` is added to the engine, and the handler waits on a queue.
2. **Scheduling** (`engine/scheduler.py`): before every step, the scheduler picks which sequences
   run and how many tokens each gets, within a token budget. Running sequences go first.
3. **Memory** (`engine/block_manager.py`): a new sequence gets KV-cache blocks for its prompt.
   Blocks whose contents match an earlier prompt's prefix are reused, not recomputed.
4. **One forward pass** (`engine/engine.py`): every scheduled token from every sequence is
   flattened into one row, so there's no padding. Each layer writes the new keys/values into
   their block slots, then each sequence attends over its own blocks (`engine/paged_cache.py`).
5. **Sampling**: only the last row of each sequence becomes logits. Each sequence samples with
   its own settings and seed.
6. **Streaming**: each new token goes into the request's queue. The handler detokenizes it and
   sends it as a Server-Sent Event. Finished sequences free their blocks at once.

## Design decisions (and the alternatives)

| Decision | Why | Alternative rejected |
| --- | --- | --- |
| Models call `ctx.attend(q, k, v)` instead of doing attention themselves | One model implementation runs on a dense cache (tests, speculative decoding) and on the paged engine | Separate model copies per cache type: they drift apart |
| Continuous batching | Finished requests leave and new ones join at every step, so short requests never wait for long ones | Static batching: the batch runs as long as its longest request |
| Paged KV cache, 16-token blocks | Memory is allocated as sequences grow, so nothing is reserved for tokens never generated | Reserving max_len per request: most of it is wasted |
| Preemption by recompute | Simple, and prefix caching makes the recompute cheap | Swapping blocks to CPU memory: more code, PCIe traffic |
| Prefix cache keyed by hash(previous hash, tokens) | Equal hashes imply equal whole prefixes, so lookup is per block in O(1) | Comparing token lists: slow |
| Leave at least one prompt token uncached | The model must run on at least one token to produce the next-token logits | Caching all of it: no logits to sample from |
| Chunked prefill under a token budget | One huge prompt can't stall everyone else's streaming | Prefilling whole prompts at once: latency spikes |
| Weight-only quantization (int8 per channel, int4 per group of 128) | Big memory savings with little quality loss; groups stop one outlier spoiling a row | Activation quantization: much harder to keep accurate |
| Speculative decoding with rejection sampling | Exactly the target model's distribution, so output quality can't drop | Accepting "close enough" guesses: changes the output |
| Left padding for static batches | Every prompt's last token sits in the same column | Right padding: the next-token position differs per row |
| Structured output by masking logits with a schema automaton | Valid JSON is guaranteed, and sampling settings still work | Retrying until the reply parses: slow, and can still fail |
| Vocabulary trie + per-state mask cache | A token's validity depends only on the automaton state, which repeats constantly | Testing all 50k tokens each step: far too slow in Python |

| Tool calls: free text until `<tool_call>`, then the grammar | The model itself decides to talk or act, and a call can't be malformed | Forcing JSON for every reply: it could never just answer |
| `anyOf` told apart by the first property | The tool's name is written first, so the automaton stays deterministic: one state, one set of allowed characters | Tracking every branch at once: states multiply, and the mask cache stops hitting |
| Unloading drops the whole engine | CUDA graphs are recorded for fixed addresses, so moving the weights would break them anyway | Moving weights to RAM: keeps 3.4 GB of a laptop's 16 |

## Structured output (Week 12)

`servellm/structured.py` makes the reply valid JSON that matches a JSON schema
(OpenAI's `response_format`):

1. **The schema becomes an automaton.** It is a pushdown automaton over characters: the
   state is a stack such as "in an object, after key `age`" or "in a string, just saw a
   backslash". `step(state, ch)` returns the next state, or None if `ch` would break the JSON or
   the schema.
2. **Masking.** Before sampling, every token that can't be fully fed through the automaton gets
   a score of -inf. Greedy, temperature, top-k and top-p then pick only among valid tokens.
3. **Speed.** The vocabulary sits in a character trie, so tokens sharing a prefix are checked
   together and a whole branch is dropped at its first bad character.
   - Inside a string, the ~49,700 "plain" tokens (no quote, backslash or control characters)
     can't change the state, so they're allowed in one go and only the ~500 others are walked.
   - Allowed sets are cached per state.
   - On GPT-2's 50,257-token vocabulary, a whole 39-token reply needs about 50 ms of mask work
     the first time and almost none afterwards.
4. **Stopping.** Generation stops the moment the JSON closes, so it doesn't depend on the model
   choosing to emit its end token.
5. **Engine.** In the engine each sequence carries its own constraint, so JSON and free-text
   requests share the same batches.

**Supported:** object/array/string/number/integer/boolean/null, properties, required, items,
min/maxItems, enum, const, anyOf (when the first character tells the branches apart), local
$ref.

**Format:** properties come out in schema order, with compact spacing.

**Limits:**
- Characters that a tokenizer only has as split byte pieces (some emoji) can't be produced.
- Strings have no length limit, so a model can run out of tokens mid-string; the reply then ends
  with `finish_reason: "length"`.

## Limits, honestly
- Decode attention reads the paged cache with one Triton kernel (Week 15), but prompt chunks still gather
  their blocks into a dense tensor and are attended one sequence at a time.
- Quantized weights are dequantized before each matmul. That saves memory but not time without a fused kernel.
- One engine step runs at a time. There's no tensor parallelism across GPUs.
