# Benchmarks

`run_benchmark.py` sweeps `gamma` (the number of tokens the draft model
proposes per round) across `{1, 2, 4, 6, 8}` and `temperature` across
`{0.2, 0.8, 1.2}`, running `specdec.core.speculative_decode` for each of the
15 combinations and pulling `acceptance_rate`, `tokens_per_target_call`, and
`tokens_per_s` out of `Trace.summary()`. The goal is to see how draft-token
acceptance and per-target-call throughput trade off as the draft is allowed
to run further ahead and as sampling gets less peaked.

Run it in tiny mode for a fast, no-download-of-real-weights smoke test
(only a small tokenizer is fetched) — a randomly-initialized 2-layer GPT-2
stands in for both draft and target, so absolute numbers are meaningless
but the full cache/rollback/resampling code path is exercised end-to-end:

```
python benchmarks/run_benchmark.py --tiny --out results.json
```

Run it against real models (downloads `distilgpt2` and `gpt2` by default)
for numbers that actually mean something:

```
python benchmarks/run_benchmark.py --draft distilgpt2 --target gpt2 --out results.json
```

Both modes print a GitHub-flavored markdown table to stdout and write the
full per-combination results (plus config and wall-clock time) as JSON to
`--out`.

With real models, expect acceptance_rate to fall as temperature rises (a
sharper draft distribution agrees with the target more often at low
temperature, and the two diverge as sampling flattens out), and
tokens_per_target_call to rise with gamma up to a point — each additional
speculative token is worth less than the last as the compounding
acceptance probability decays, so throughput gains taper off (and can
reverse) at high gamma.
