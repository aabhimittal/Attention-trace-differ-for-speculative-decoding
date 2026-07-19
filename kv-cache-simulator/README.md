# KV Cache Budget Simulator

[![CI](https://github.com/aabhimittal/Attention-trace-differ-for-speculative-decoding/actions/workflows/kv-sim-ci.yml/badge.svg)](https://github.com/aabhimittal/Attention-trace-differ-for-speculative-decoding/actions/workflows/kv-sim-ci.yml)
**Live:** [GitHub Pages](https://aabhimittal.github.io/Attention-trace-differ-for-speculative-decoding/kv-cache-simulator/) · [HF Space](https://huggingface.co/spaces/abhimittal/kv-cache-budget-simulator)

Interactive, pure client-side calculator for LLM serving memory. Pick a model
(layers, heads, head_dim, attention variant), GPU, quantization, batch size and
context length → get **exact KV bytes**, how they scale, where PagedAttention
wins, and when you OOM. No GPU, no backend, no build step.

Most KV calculators stop at `2·L·H_kv·d·bytes·S·B`. The part everyone gets
wrong is the **interaction between KV cache and batching throughput** — so this
one also models it: a roofline sweep of batch size at your fixed memory budget,
showing the actual **latency vs. throughput Pareto frontier** and where each KV
precision falls off the memory cliff.

## What it computes

| Panel | Math |
|---|---|
| KV bytes/token/seq/total | Exact accounting for MHA, GQA, MQA and MLA (DeepSeek-style latent cache), incl. group-scale overhead for INT8/INT4 |
| Memory breakdown | weights + framework overhead + KV + free, OOM detection |
| OOM wall | KV vs. sequence length per precision against the KV budget line |
| Pareto frontier | Roofline decode model: `t = max((W + KV)/BW·MBU, 2·P·B/FLOPS·MFU)`; sweep B until OOM; per-precision curves end at their memory wall |
| Compute knee | Closed-form batch where decode flips memory→compute bound (often ∞ at long context — KV reads grow faster than compute) |
| PagedAttention | Reservation vs. block allocator on a mixed-length workload: utilization, waste, and admission capacity gain |
| Capacity table | Max batch at each context length × precision, OOM cells flagged |

Key insight the Pareto chart makes visible: at fixed batch, quantizing KV
barely changes step latency (weights dominate reads at small B). What it
actually buys is **more batch before OOM** — throughput you could not otherwise
reach. Unless the compute knee comes first, in which case extra memory buys
almost nothing. The tool tells you which regime you're in.

## Derivations

All formulas with worked examples: [docs/MATH.md](docs/MATH.md).

Quick sanity anchor: Llama 3 70B (80 layers, GQA 64:8, d=128, FP16) at 8k
context is `2·80·8·128·2·8192 = 2.5 GiB` per sequence — exactly what the
tests assert.

## Repo layout

```
index.html            UI shell
assets/style.css      styling (dark/light)
src/presets.js        model/GPU/quant data
src/kvmath.js         exact byte accounting (pure)
src/paged.js          allocator + admission model (pure)
src/perf.js           roofline decode + Pareto sweep (pure)
src/charts.js         dependency-free canvas charts
src/main.js           DOM wiring
test/*.test.mjs       node:test suite over the pure modules
docs/MATH.md          derivations
hf-space/README.md    HF Spaces frontmatter overlay
.github/workflows/    CI, Pages deploy, HF Space sync
```

## Run locally

```bash
npm test          # node >= 20
npm run serve     # http://localhost:3000  (any static server works)
```

## Deploy

This directory is one of two projects in the repo (the specdec
attention-trace differ lives at the root).

- **GitHub Pages**: `pages.yml` publishes the specdec docs at `/` and this
  app at `/kv-cache-simulator/` on merge to `main`.
- **HF Spaces**: `kv-sim-hf-sync.yml` pushes this directory to
  [the Space](https://huggingface.co/spaces/abhimittal/kv-cache-budget-simulator)
  with the static-SDK README overlaid (uses the `HF_TOKEN` repo secret).

## Honest limits

Byte math is exact. The performance model is a first-order roofline
(MBU 0.7, MFU 0.5, no kernel effects, no chunked prefill, uniform sequence
lengths in the sweep) — for intuition and capacity planning, not benchmarks.

MIT licensed.
