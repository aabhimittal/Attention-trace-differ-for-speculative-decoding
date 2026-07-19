---
title: Speculative Decoding Trace
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.1
app_file: app.py
pinned: false
license: mit
short_description: Watch rejection sampling accept/reject every draft token
---

# Speculative decoding, token by token

Draft model (`distilgpt2`) proposes γ tokens; target model (`gpt2`) verifies
them in one forward pass. This Space visualizes the acceptance-probability
math per position — q(x), p(x), min(1, p/q), the uniform draw, and the
residual distribution rejected tokens are resampled from — not just the
final speedup number.

Runs on **free CPU** by design: small models, no ZeroGPU quota or cold-start
pain.

Source: https://github.com/aabhimittal/attention-trace-differ-for-speculative-decoding
