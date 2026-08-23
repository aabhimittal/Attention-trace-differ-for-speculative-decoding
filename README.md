# Attention-trace differ for speculative decoding

See *why* each token in speculative decoding was accepted or rejected — the
per-position acceptance-probability math, the residual resampling, and how
differently the draft and target models **attended** at every position. Not
just the final speedup number: the rejection sampling, actually happening.

**Live demo (HF Space, static, free tier — no ZeroGPU quota, no cold starts):**
https://huggingface.co/spaces/abhimittal/speculative-decoding-trace
- `index.html` — interactive explainer: drag toy distributions, watch
  min(1, p/q), the residual, the losslessness histogram, the speedup curve.
- `live.html` — **real inference in your browser**: quantized ONNX
  `distilgpt2` drafts, `gpt2` verifies via transformers.js (WebGPU/WASM),
  with the acceptance math rendered for every token.

## Repository map

| Piece | What it is |
|---|---|
| `specdec/core.py` | KV-cache-accelerated traced speculative decoding (Leviathan et al. 2023): DynamicCache with rollback-on-rejection, identical temperature/top-k/top-p warping on draft and target (lossless w.r.t. the warped target), per-position trace of q, p, p/q, min(1, p/q), the uniform draw, top-k of both distributions, the residual `norm(max(p−q,0))`, α/TV/KL/JSD, draft-vs-target timing; plus a matched autoregressive baseline |
| `specdec/policy.py` | Adaptive draft-length policies: `EMAGamma` (re-solves the paper's optimal γ each round from an EMA of acceptance and the *measured* draft/target cost ratio) and `BanditGamma` (UCB1 over candidate γ, rewarded by observed throughput) |
| `specdec/guards.py` | Production edge cases: sampling-config validation, NaN/inf logit sanitizing, always-sampleable distributions, draft/target vocabulary alignment, `StopCriteria` (EOS/stop-token ids, stop strings, soft deadline) |
| `specdec/metrics.py` | Distribution diffs (α, TV, KL, JSD) and attention-row diffs (L1, cosine, JSD) |
| `specdec/render.py` | Shared HTML renderers: acceptance trace, attention differ, cloud cross-check |
| `specdec/backends/nim.py` | Optional NVIDIA NIM cross-check: greedy continuation + per-token confidence from a 70B reference model (needs `NVIDIA_API_KEY` env; never stored in the repo) |
| `specdec/cli.py` | `specdec-trace` CLI: run a trace, dump JSON/HTML, time the baseline |
| `app.py` | Gradio app (local, or any Space with a paid/PRO plan): acceptance-trace tab, **attention-differ tab**, cloud cross-check tab |
| `docs/` | The static site deployed to the HF Space, GitHub Pages, and Vercel |
| `tests/` | 138 pytest tests: warp semantics, trace invariants, KV-cache equivalence, statistical losslessness (20k-draw empirical check), renderer escaping, NIM parsing, plus adaptive-γ policies and the industrial edge-case suite (exact token budgets, stop tokens/strings/deadlines, empty prompts, mismatched vocabularies, poisoned logits) |
| `benchmarks/` | γ × temperature sweep harness (markdown table + JSON) |
| `.github/workflows/` | CI (ruff + pytest), Pages deploy, HF Space sync |

## The attention differ

At every drafted position the tracer captures the attention row each model
used to predict that token (mean over layers and heads, eager attention),
diffs them (L1 / cosine / JSD), and renders aligned heat-strips over the
context — rejected positions flagged. Large attention divergence often
precedes the distributional disagreement that causes a rejection; now you
can actually look at it.

```python
from specdec import speculative_decode
trace = speculative_decode(draft, target, tok, "The key idea is",
                           gamma=4, capture_attention=True)
pos = trace.rounds[0].positions[0]
pos.q, pos.p, pos.accept_prob, pos.u        # the acceptance math
pos.attention.l1, pos.attention.target_row  # the attention diff
trace.summary()                             # acceptance rate, tokens/call, timing
```

## Serving-shaped features

Speculative decoding is usually shown as a research loop. These make it
behave like something you could put behind a request handler.

**Adaptive γ.** Acceptance swings hard *within* one generation — boilerplate
accepts everything, entities accept nothing — and every rejected draft token
is wasted compute. `EMAGamma` tracks acceptance with an EMA and re-solves
`argmax_γ (1 − α^(γ+1)) / ((1 − α)(γc + 1))` every round, feeding it the
draft/target cost ratio *measured on the machine it is running on* rather
than a tuned constant. `BanditGamma` is the model-free alternative: UCB1 over
candidate γ rewarded by observed tokens/second, for when the analytic model
stops holding (batching, cache pressure, a draft with a different context
window).

```python
from specdec import speculative_decode, EMAGamma, StopCriteria
trace = speculative_decode(
    draft, target, tok, "The key idea is",
    gamma_policy=EMAGamma(gamma=4, max_gamma=12),
    stop=StopCriteria.from_tokenizer(tok, stop_strings=["\n\n"], max_time_s=2.0),
)
trace.stop_reason           # max_new_tokens | stop_token | stop_string | deadline
trace.summary()["round_latency_p95_s"]   # the SLO number, not just mean tok/s
trace.summary()["predicted_speedup"]     # model vs. measured, to catch a bad γ
```

**Edge cases it now survives**, each covered by a test:

| Failure mode | Behaviour |
|---|---|
| `max_new_tokens` vs. the bonus token | Exact cap — the final round's bonus is dropped instead of overshooting by up to γ |
| EOS / stop tokens mid-round | Round truncated, trace trimmed to what was actually emitted, `stop_reason="stop_token"` |
| Stop strings that start mid-token | Text trimmed, emitted-token counts stay honest |
| Latency SLA | Soft between-rounds deadline (a target forward can't be preempted), reported as `deadline` |
| NaN / +inf logits (fp16 overflow, poisoned cache) | NaN → never sampled, +inf → clamped finite; `strict_logits=True` raises instead |
| A warp that masks every token | Falls back to uniform rather than a `multinomial` crash |
| Draft and target vocabularies of different width | Scored on the overlap and renormalized; unscoreable tokens are auto-rejected and resampled from the residual |
| A tokenizer that can emit ids neither model scores | Hard error at setup, not garbage tokens at round 40 |
| Empty prompt | Seeded with BOS/EOS the way serving stacks do |
| `gamma=0`, `top_p=0`, `max_new_tokens=0`, NaN temperature | Rejected up front by `validate_sampling` |

Per-round latency p50/p95/max/stdev, mean γ, measured cost ratio, and the
model-predicted speedup are all in `trace.summary()`.

## Quickstart

```bash
pip install -e ".[dev,app]"
python app.py                                  # Gradio UI on :7860
specdec-trace --prompt "Hello" --gamma 4 --attention --baseline --html t.html
specdec-trace --prompt "Hello" --gamma-policy ema --stop-eos --max-time 2.0
python -m pytest tests/ -q                     # 138 tests
python benchmarks/run_benchmark.py --tiny      # fast sanity sweep
python -m http.server -d docs 8000             # static site locally
```

Models default to `distilgpt2` → `gpt2` (CPU-friendly); any two
`transformers` causal LMs sharing a tokenizer work.

## The algorithm being traced

```
1. draft samples x ~ q(·)                       γ tokens, autoregressive
2. accept x with prob min(1, p(x)/q(x))         target scores all γ in ONE pass
3. if rejected: resample x′ ~ norm(max(p−q, 0)) and roll the KV caches back
4. if all γ accepted: bonus token free from the target's extra distribution
⇒ P(output = x) = p(x) exactly — lossless — with E[tokens/call] = (1−α^{γ+1})/(1−α)
```

## Deployments

- **HF Space** — static Space (free tier). Synced by
  `.github/workflows/sync-hf-space.yml` on merge to `main` (needs a
  write-scoped `HF_TOKEN` repo secret). Note: hosting the *Gradio* app on
  Spaces free CPU now requires HF PRO; the static Space runs the same math
  client-side instead, and the Gradio app runs anywhere locally.
- **GitHub Pages** — `pages.yml` publishes `docs/` on merge to `main`
  (one-time: Settings → Pages → Source: GitHub Actions).
- **Vercel** — import the repo; `vercel.json` serves `docs/`.

## Reference

Leviathan, Kalman, Matias — *Fast Inference from Transformers via
Speculative Decoding*, ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

MIT license.

## Also in this repo: KV Cache Budget Simulator

[`kv-cache-simulator/`](kv-cache-simulator/) — a standalone, pure client-side
calculator for LLM serving memory: exact KV bytes (MHA/GQA/MQA/MLA, KV
quantization), OOM walls, where PagedAttention wins, and the
latency–throughput Pareto frontier at a fixed memory budget.
Live: [HF Space](https://huggingface.co/spaces/abhimittal/kv-cache-budget-simulator) ·
[GitHub Pages](https://aabhimittal.github.io/Attention-trace-differ-for-speculative-decoding/kv-cache-simulator/).
Details in [its README](kv-cache-simulator/README.md).
