"""Gradio Space: watch speculative decoding's rejection sampling happen.

Tabs:
  1. Acceptance trace — per-position q/p/ratio/uniform-draw math + token ribbon
  2. Attention differ — how draft vs target attended when predicting each
     position, with divergence metrics, rejected positions flagged
  3. Cloud cross-check — optional (needs NVIDIA_API_KEY Space secret):
     greedy continuation + confidence from a 70B reference model via NIM

CPU-only by design: small models, no ZeroGPU quota or cold starts.
"""
import json

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from specdec.backends import nim
from specdec.core import autoregressive_decode, speculative_decode
from specdec.render import render_attention, render_nim, render_trace

DRAFT_ID = "distilgpt2"
TARGET_IDS = ["gpt2", "gpt2-medium"]

_tok = AutoTokenizer.from_pretrained(DRAFT_ID)
_models: dict[str, torch.nn.Module] = {}


def _get_model(name: str):
    if name not in _models:
        # eager attention so attention weights are materialized for the differ
        m = AutoModelForCausalLM.from_pretrained(name, attn_implementation="eager")
        m.eval()
        _models[name] = m
    return _models[name]


def run(prompt, target_name, max_new, gamma, temperature, top_k, top_p, seed,
        attention, baseline):
    trace = speculative_decode(
        _get_model(DRAFT_ID), _get_model(target_name), _tok, prompt,
        max_new_tokens=int(max_new), gamma=int(gamma),
        temperature=float(temperature), top_k=int(top_k), top_p=float(top_p),
        seed=int(seed), capture_attention=bool(attention),
    )
    d = trace.to_dict()
    base = None
    if baseline:
        base = autoregressive_decode(
            _get_model(target_name), _tok, prompt, max_new_tokens=int(max_new),
            temperature=float(temperature), top_k=int(top_k),
            top_p=float(top_p), seed=int(seed),
        )
        d["baseline"] = base
    return (
        render_trace(d, base),
        render_attention(d),
        trace.output_text,
        json.dumps(d, indent=1, default=str),
    )


def run_nim(prompt, max_new, model):
    return render_nim(nim.cross_check(prompt, max_tokens=int(max_new), model=model))


with gr.Blocks(title="Speculative decoding: watch the rejection sampling") as demo:
    gr.Markdown(
        "# Speculative decoding, token by token\n"
        f"Draft **{DRAFT_ID}** proposes γ tokens; the target verifies them in one "
        "KV-cached forward pass. Each proposal is kept with probability "
        "**min(1, p(x)/q(x))**; rejects are resampled from **norm(max(p − q, 0))**. "
        "This Space shows that math per position — and how differently the two "
        "models *attended* at each one. Runs on free CPU (small models, no "
        "ZeroGPU queue)."
    )
    with gr.Row():
        prompt = gr.Textbox(value="The key idea behind speculative decoding is",
                            label="Prompt", scale=3)
        target_name = gr.Dropdown(TARGET_IDS, value="gpt2", label="Target model")
    with gr.Row():
        max_new = gr.Slider(8, 96, value=40, step=8, label="Max new tokens")
        gamma = gr.Slider(1, 8, value=4, step=1, label="γ (draft tokens per round)")
        temperature = gr.Slider(0.0, 1.5, value=0.8, step=0.1,
                                label="Temperature (0 = greedy)")
        seed = gr.Number(value=0, precision=0, label="Seed")
    with gr.Row():
        top_k = gr.Slider(0, 100, value=0, step=5, label="top-k (0 = off)")
        top_p = gr.Slider(0.1, 1.0, value=1.0, step=0.05, label="top-p (1 = off)")
        attention = gr.Checkbox(value=True, label="Capture attention diff")
        baseline = gr.Checkbox(value=False,
                               label="Time target-only baseline (slower)")
    btn = gr.Button("Run speculative decoding", variant="primary")
    with gr.Tab("Acceptance trace"):
        viz = gr.HTML()
    with gr.Tab("Attention differ"):
        attn_viz = gr.HTML()
    with gr.Tab("Cloud cross-check (70B)"):
        if nim.available():
            gr.Markdown(
                "Ask a large reference model (via NVIDIA NIM) for its greedy "
                "continuation of the same prompt, with per-token confidence — "
                "a scale reference next to the tiny local pair."
            )
            nim_model = gr.Dropdown(
                ["meta/llama-3.1-70b-instruct", "meta/llama-3.1-8b-instruct"],
                value="meta/llama-3.1-70b-instruct", label="Reference model")
            nim_btn = gr.Button("Cross-check with reference model")
            nim_viz = gr.HTML()
            nim_btn.click(run_nim, [prompt, max_new, nim_model], [nim_viz])
        else:
            gr.Markdown(
                "*Disabled — set an `NVIDIA_API_KEY` secret on this Space to "
                "enable the large-model cross-check.*"
            )
    out = gr.Textbox(label="Generated text")
    with gr.Accordion("Raw trace (JSON)", open=False):
        raw = gr.Code(language="json")
    btn.click(run,
              [prompt, target_name, max_new, gamma, temperature, top_k, top_p,
               seed, attention, baseline],
              [viz, attn_viz, out, raw])

if __name__ == "__main__":
    demo.launch()
