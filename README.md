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
| `specdec/metrics.py` | Distribution diffs (α, TV, KL, JSD) and attention-row diffs (L1, cosine, JSD) |
| `specdec/render.py` | Shared HTML renderers: acceptance trace, attention differ, cloud cross-check |
| `specdec/backends/nim.py` | Optional NVIDIA NIM cross-check: greedy continuation + per-token confidence from a 70B reference model (needs `NVIDIA_API_KEY` env; never stored in the repo) |
| `specdec/cli.py` | `specdec-trace` CLI: run a trace, dump JSON/HTML, time the baseline |
| `app.py` | Gradio app (local, or any Space with a paid/PRO plan): acceptance-trace tab, **attention-differ tab**, cloud cross-check tab |
| `docs/` | The static site deployed to the HF Space, GitHub Pages, and Vercel |
| `tests/` | 51 pytest tests: warp semantics, trace invariants, KV-cache equivalence, statistical losslessness (20k-draw empirical check), renderer escaping, NIM parsing |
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

## Quickstart

```bash
pip install -e ".[dev,app]"
python app.py                                  # Gradio UI on :7860
specdec-trace --prompt "Hello" --gamma 4 --attention --baseline --html t.html
python -m pytest tests/ -q                     # 51 tests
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
