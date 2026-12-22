# Bounded constrained decoding memo

The native GBNF/JSON constraint engine now reuses the built-in JSON grammar
across requests and memoizes full-budget token checks for exact, repeating
parser states within a single request. It preserves the original greedy fast
path (no vocabulary mask when the highest-logit token is legal), and the
original work budget even when logit bias or bans change. Custom schemas and
grammars are compiled normally; their contents and masks are never stored in a
process-wide cache. Copies of one request's constraint can share its memo.

Each entry stores only the parser stack, a partial UTF-8 sequence, EOS IDs,
allowed bits and original grammar work costs. Cache hits still consume the
same logical work budget; a check with reduced budget is evaluated normally.
This is crucial for incomplete/ambiguous grammars, and when a model's banned
logits change across steps. No logits or generated text are kept in the memo.
The cache retains at most four parser states and 2 MiB of tracked allocations
per constrained request, abandons cache allocation for oversized states or
vocabularies, and falls back to the established code on contention or memory
reservation failure. Set `KITT_GRAMMAR_MASK_CACHE=0` to compare with the
uncached mask implementation.

The design takes inspiration from [XGrammar 2](https://arxiv.org/abs/2601.04426),
not a claim that KITT implements its engine/JIT or matches published speedups.
It reduces repeated host-side mask computation; greedy output without a mask,
unique parser states and end-to-end GPU performance may see little benefit.

```sh
cargo test --locked --lib grammar::tests
cargo test --locked --lib grammar_mask_cache_benchmark -- --ignored --nocapture
```

The explicit microbenchmark processes eight identical lexical states with
150,000 synthetic token byte sequences, including the cold cache fill, and
checks every resulting logit against the uncached algorithm. It measures
host-side wall time, not model decode TPS. Tests also exercise partial work
budgets, varying pre-banned tokens, EOS identity, and request isolation.

Example measured on a Linux cloud CPU, Rust 1.95.0 `test` profile (unoptimized):
2.996 s uncached versus 0.513 s with memoization (5.84× for this particular
synthetic repeated-state panel), including cold fill and equality checks. This
is not the throughput of the optimized release binary or a real model.
