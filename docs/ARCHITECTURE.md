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

## Limits, honestly
- Paged attention loops over sequences in Python. A production engine does it in one GPU kernel.
- Quantized weights are dequantized before each matmul. That saves memory but not time without a fused kernel.
- One engine step runs at a time. There's no tensor parallelism across GPUs.
