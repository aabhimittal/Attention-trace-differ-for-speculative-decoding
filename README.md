# Attention-trace differ for speculative decoding

Run a **draft model** and a **target model** side by side and see *why* each
token was accepted or rejected — the acceptance-probability math per
position, not just the final speedup number. Everyone cites speculative
decoding; almost nobody has watched the rejection sampling actually happen.

Three deployments, one repo:

| Surface | What runs there | Path |
|---|---|---|
| 🤗 **HF Space** | Real inference: `distilgpt2` drafts, `gpt2` verifies, full per-token trace UI (Gradio) | `app.py`, `spec_decode.py` |
| ▲ **Vercel** | Static interactive simulator of the verification step (no GPU needed) | `docs/` |
| 🐙 **GitHub Pages** | Same static simulator | `docs/` via `.github/workflows/pages.yml` |

## What you see

For every drafted token `x`:

```
q(x)   draft probability          p(x)   target probability
accept with prob  min(1, p(x)/q(x))   using a uniform draw u
if rejected:      resample x' ~ norm(max(p − q, 0))    (the residual)
if all γ accepted: one bonus token free from the target's last distribution
```

The trace records `q`, `p`, the ratio, the actual uniform draw, top-k of both
distributions, the residual distribution on rejection, plus per-position
distribution diffs (α = Σ min(p,q), total variation, KL) and round-level
stats (acceptance rate, tokens per target forward pass).

The static site (`docs/index.html`) lets you **drag the two distributions**
and watch acceptance probability, the residual, the empirical output
histogram converging to `p` (the losslessness theorem), and the
`E[tokens] = (1 − α^{γ+1})/(1 − α)` speedup curve respond live.

## Run locally

```bash
pip install -r requirements.txt
python app.py            # Gradio UI at http://localhost:7860
# static site:
python -m http.server -d docs 8000
```

Everything is CPU-friendly on purpose (small GPT-2 family models): the HF
Space runs on the free CPU tier — no ZeroGPU quotas, no cold-start roulette.

## Library use

```python
from spec_decode import speculative_decode
trace = speculative_decode(draft_model, target_model, tokenizer,
                           "The key idea is", gamma=4, temperature=0.8, seed=0)
trace.acceptance_rate, trace.tokens_per_target_call
trace.to_dict()          # full JSON-able trace, every position's math
```

Any two `transformers` causal LMs sharing a tokenizer work (e.g. a Pythia or
Qwen pair).

## Deploying

- **HF Space**: files under `space/README.md` + `app.py` + `spec_decode.py` +
  `requirements.txt`. The `sync-hf-space.yml` workflow pushes them on merge to
  `main` (needs an `HF_TOKEN` secret).
- **GitHub Pages**: `pages.yml` publishes `docs/` on merge to `main`
  (enable Pages → Source: GitHub Actions once).
- **Vercel**: import the repo; `vercel.json` serves `docs/` as a static site.

## Reference

Leviathan, Kalman, Matias — *Fast Inference from Transformers via Speculative
Decoding*, ICML 2023. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)

MIT license.
