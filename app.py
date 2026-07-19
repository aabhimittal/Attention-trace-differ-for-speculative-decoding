"""Gradio Space: watch speculative decoding's rejection sampling happen.

Draft model (distilgpt2) proposes, target model (gpt2) verifies. Every
position shows q(x), p(x), min(1, p/q), the uniform draw, and — on
rejection — the residual distribution the replacement was sampled from.

CPU-only by design: small models, no ZeroGPU quota or cold-start pain.
"""
import html
import json

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from spec_decode import Trace, speculative_decode

DRAFT_ID = "distilgpt2"
TARGET_IDS = ["gpt2", "gpt2-medium"]

# Palette (validated, light-surface): see docs/index.html for the same roles
C = {
    "accept": "#0ca30c", "reject": "#d03b3b", "resample": "#eb6834",
    "bonus": "#2a78d6", "target": "#2a78d6", "draft": "#008300",
    "residual": "#e87ba4", "ink": "#0b0b0b", "ink2": "#52514e",
    "muted": "#898781", "grid": "#e1e0d9", "surface": "#fcfcfb",
}

_tok = AutoTokenizer.from_pretrained(DRAFT_ID)
_models: dict[str, torch.nn.Module] = {}


def _get_model(name: str):
    if name not in _models:
        m = AutoModelForCausalLM.from_pretrained(name)
        m.eval()
        _models[name] = m
    return _models[name]


def _esc(t: str) -> str:
    return html.escape(t).replace(" ", "&middot;") if t.strip() == "" else html.escape(t)


def _bar_rows(topk, color: str, highlight: str | None = None) -> str:
    rows = []
    for tok, prob in zip(topk["tokens"], topk["probs"]):
        hl = "font-weight:700;" if tok == highlight else ""
        rows.append(
            f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
            f'<code style="width:90px;text-align:right;overflow:hidden;color:{C["ink2"]};{hl}">{_esc(tok)}</code>'
            f'<div style="flex:1;background:{C["grid"]};border-radius:4px;height:14px;">'
            f'<div style="width:{max(prob * 100, 0.5):.1f}%;height:14px;background:{color};'
            f'border-radius:4px;"></div></div>'
            f'<span style="width:52px;color:{C["ink2"]};font-size:12px;">{prob:.3f}</span></div>'
        )
    return "".join(rows)


def _position_card(pt: dict) -> str:
    tok = _esc(pt["draft_token"])
    if pt["accepted"]:
        verdict = f'<span style="color:{C["accept"]};font-weight:700;">✓ ACCEPTED</span>'
        outcome = f'kept <code>{tok}</code>'
    else:
        verdict = f'<span style="color:{C["reject"]};font-weight:700;">✗ REJECTED</span>'
        outcome = (f'replaced <code style="text-decoration:line-through;">{tok}</code> '
                   f'→ <code style="color:{C["resample"]};font-weight:700;">'
                   f'{_esc(pt["resampled_token"])}</code> sampled from the residual')
    ratio = "∞" if pt["ratio"] == float("inf") else f'{pt["ratio"]:.3f}'
    math_line = (
        f'q(x) = <b>{pt["q"]:.4f}</b> &nbsp; p(x) = <b>{pt["p"]:.4f}</b> &nbsp; '
        f'p/q = <b>{ratio}</b> &nbsp; accept prob min(1, p/q) = <b>{pt["accept_prob"]:.3f}</b><br>'
        f'uniform draw u = <b>{pt["u"]:.3f}</b> → u {"&lt;" if pt["accepted"] else "&ge;"} '
        f'{pt["accept_prob"]:.3f} → {verdict} — {outcome}'
    )
    dist_line = (f'distribution gap at this position: α = Σ min(p,q) = <b>{pt["alpha"]:.3f}</b> '
                 f'(expected acceptance) &nbsp; TV = <b>{pt["tv"]:.3f}</b> &nbsp; '
                 f'KL(q‖p) = <b>{pt["kl_qp"]:.3f}</b>')
    charts = (
        f'<div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:8px;">'
        f'<div style="flex:1;min-width:240px;"><div style="color:{C["muted"]};font-size:12px;">'
        f'draft q — top 8 <span style="display:inline-block;width:10px;height:10px;'
        f'background:{C["draft"]};border-radius:2px;"></span></div>'
        f'{_bar_rows(pt["draft_topk"], C["draft"], pt["draft_token"])}</div>'
        f'<div style="flex:1;min-width:240px;"><div style="color:{C["muted"]};font-size:12px;">'
        f'target p — top 8 <span style="display:inline-block;width:10px;height:10px;'
        f'background:{C["target"]};border-radius:2px;"></span></div>'
        f'{_bar_rows(pt["target_topk"], C["target"], pt["draft_token"])}</div>'
    )
    if pt["residual_topk"]:
        charts += (
            f'<div style="flex:1;min-width:240px;"><div style="color:{C["muted"]};font-size:12px;">'
            f'residual norm(max(p−q, 0)) <span style="display:inline-block;width:10px;height:10px;'
            f'background:{C["residual"]};border-radius:2px;"></span></div>'
            f'{_bar_rows(pt["residual_topk"], C["residual"], pt["resampled_token"])}</div>'
        )
    charts += "</div>"
    return (
        f'<div style="border:1px solid {C["grid"]};border-radius:8px;padding:10px 12px;margin:8px 0;">'
        f'<div style="color:{C["muted"]};font-size:12px;">position {pt["abs_position"]} — '
        f'draft proposed <code>{tok}</code></div>'
        f'<div style="margin:6px 0;color:{C["ink"]};">{math_line}</div>'
        f'<div style="color:{C["ink2"]};font-size:13px;">{dist_line}</div>{charts}</div>'
    )


def _render(trace: Trace) -> str:
    d = trace.to_dict()
    s = d["summary"]
    # token ribbon
    chips = []
    style = "display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;color:#fff;"
    for r in d["rounds"]:
        for pt in r["positions"]:
            if pt["accepted"]:
                chips.append(f'<span style="{style}background:{C["accept"]};" '
                             f'title="accepted, p/q={pt["ratio"]:.2f}">{_esc(pt["draft_token"])}</span>')
            else:
                chips.append(f'<span style="{style}background:{C["reject"]};opacity:.55;'
                             f'text-decoration:line-through;" title="rejected">'
                             f'{_esc(pt["draft_token"])}</span>')
                chips.append(f'<span style="{style}background:{C["resample"]};" '
                             f'title="resampled from residual">{_esc(pt["resampled_token"])}</span>')
        if r["bonus_token"] is not None:
            chips.append(f'<span style="{style}background:{C["bonus"]};" '
                         f'title="bonus token (all {trace.gamma} accepted)">'
                         f'{_esc(r["bonus_token"])}</span>')
    legend = "".join(
        f'<span style="margin-right:14px;"><span style="display:inline-block;width:10px;'
        f'height:10px;background:{c};border-radius:2px;margin-right:4px;"></span>'
        f'<span style="color:{C["ink2"]};font-size:13px;">{label}</span></span>'
        for label, c in [("accepted", C["accept"]), ("rejected", C["reject"]),
                         ("resampled", C["resample"]), ("bonus", C["bonus"])]
    )
    stats = (
        f'<div style="display:flex;gap:24px;flex-wrap:wrap;margin:12px 0;">'
        + "".join(
            f'<div><div style="font-size:26px;font-weight:700;color:{C["ink"]};">{v}</div>'
            f'<div style="color:{C["muted"]};font-size:12px;">{k}</div></div>'
            for k, v in [
                (f'{s["acceptance_rate"] * 100:.0f}%', "acceptance rate"),
                (f'{s["accepted"]}/{s["proposed"]}', "draft tokens accepted"),
                (f'{s["tokens_per_target_call"]:.2f}×', "tokens per target forward pass"),
                (str(s["target_calls"]), f'target calls (vs {s["tokens_generated"]} autoregressive)'),
            ])
        + "</div>"
    )
    rounds_html = "".join(
        f'<details {"open" if r["round_index"] < 2 else ""} style="margin:6px 0;">'
        f'<summary style="cursor:pointer;color:{C["ink"]};">round {r["round_index"]} — '
        f'{r["accepted"]}/{r["proposed"]} accepted'
        f'{", + bonus token" if r["bonus_token"] is not None else ""}</summary>'
        + "".join(_position_card(pt) for pt in r["positions"])
        + "</details>"
        for r in d["rounds"]
    )
    return (
        f'<div style="font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif;'
        f'background:{C["surface"]};color:{C["ink"]};padding:14px;border-radius:10px;">'
        f'{stats}<div style="margin:6px 0;">{legend}</div>'
        f'<div style="line-height:2;">{"".join(chips)}</div>'
        f'<h3 style="margin-top:18px;">Per-round acceptance math</h3>{rounds_html}</div>'
    )


def run(prompt, target_name, max_new, gamma, temperature, seed):
    trace = speculative_decode(
        _get_model(DRAFT_ID), _get_model(target_name), _tok, prompt,
        max_new_tokens=int(max_new), gamma=int(gamma),
        temperature=float(temperature), seed=int(seed),
    )
    return _render(trace), trace.output_text, json.dumps(trace.to_dict(), indent=1, default=str)


with gr.Blocks(title="Speculative decoding: watch the rejection sampling") as demo:
    gr.Markdown(
        "# Speculative decoding, token by token\n"
        f"Draft **{DRAFT_ID}** proposes γ tokens; the target verifies them in one "
        "forward pass. Each proposal is kept with probability **min(1, p(x)/q(x))**; "
        "rejects are resampled from **norm(max(p − q, 0))**. This Space shows that "
        "math per position — not just the speedup number. Runs on free CPU (small "
        "models, no ZeroGPU queue)."
    )
    with gr.Row():
        prompt = gr.Textbox(value="The key idea behind speculative decoding is",
                            label="Prompt", scale=3)
        target_name = gr.Dropdown(TARGET_IDS, value="gpt2", label="Target model")
    with gr.Row():
        max_new = gr.Slider(8, 96, value=40, step=8, label="Max new tokens")
        gamma = gr.Slider(1, 8, value=4, step=1, label="γ (draft tokens per round)")
        temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperature")
        seed = gr.Number(value=0, precision=0, label="Seed")
    btn = gr.Button("Run speculative decoding", variant="primary")
    viz = gr.HTML()
    out = gr.Textbox(label="Generated text")
    with gr.Accordion("Raw trace (JSON)", open=False):
        raw = gr.Code(language="json")
    btn.click(run, [prompt, target_name, max_new, gamma, temperature, seed],
              [viz, out, raw])

if __name__ == "__main__":
    demo.launch()
