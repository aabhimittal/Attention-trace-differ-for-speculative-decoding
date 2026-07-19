"""HTML rendering of traces — shared by the Gradio app and the CLI.

Colors come from a CVD-validated palette; token text is HTML-escaped.
"""
import html

C = {
    "accept": "#0ca30c", "reject": "#d03b3b", "resample": "#eb6834",
    "bonus": "#2a78d6", "target": "#2a78d6", "draft": "#008300",
    "residual": "#e87ba4", "ink": "#0b0b0b", "ink2": "#52514e",
    "muted": "#898781", "grid": "#e1e0d9", "surface": "#fcfcfb",
}
_WRAP = ('<div style="font-family:system-ui,-apple-system,\'Segoe UI\',sans-serif;'
         f'background:{C["surface"]};color:{C["ink"]};padding:14px;'
         'border-radius:10px;">')


def _esc(t: str) -> str:
    if t is None:
        return ""
    return html.escape(t).replace(" ", "&middot;") if t.strip() == "" else html.escape(t)


def _bar_rows(topk: dict, color: str, highlight: str | None = None) -> str:
    rows = []
    for tok, prob in zip(topk["tokens"], topk["probs"]):
        hl = "font-weight:700;" if tok == highlight else ""
        rows.append(
            f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
            f'<code style="width:90px;text-align:right;overflow:hidden;'
            f'color:{C["ink2"]};{hl}">{_esc(tok)}</code>'
            f'<div style="flex:1;background:{C["grid"]};border-radius:4px;height:14px;">'
            f'<div style="width:{max(prob * 100, 0.5):.1f}%;height:14px;'
            f'background:{color};border-radius:4px;"></div></div>'
            f'<span style="width:52px;color:{C["ink2"]};font-size:12px;">{prob:.3f}</span></div>'
        )
    return "".join(rows)


def _position_card(pt: dict) -> str:
    tok = _esc(pt["draft_token"])
    if pt["accepted"]:
        verdict = f'<span style="color:{C["accept"]};font-weight:700;">✓ ACCEPTED</span>'
        outcome = f"kept <code>{tok}</code>"
    else:
        verdict = f'<span style="color:{C["reject"]};font-weight:700;">✗ REJECTED</span>'
        outcome = (f'replaced <code style="text-decoration:line-through;">{tok}</code> '
                   f'→ <code style="color:{C["resample"]};font-weight:700;">'
                   f'{_esc(pt["resampled_token"])}</code> sampled from the residual')
    ratio = "∞" if pt["ratio"] == float("inf") else f'{pt["ratio"]:.3f}'
    math_line = (
        f'q(x) = <b>{pt["q"]:.4f}</b> &nbsp; p(x) = <b>{pt["p"]:.4f}</b> &nbsp; '
        f'p/q = <b>{ratio}</b> &nbsp; accept prob min(1, p/q) = '
        f'<b>{pt["accept_prob"]:.3f}</b><br>'
        f'uniform draw u = <b>{pt["u"]:.3f}</b> → u '
        f'{"&lt;" if pt["accepted"] else "&ge;"} {pt["accept_prob"]:.3f} → '
        f'{verdict} — {outcome}'
    )
    dist_line = (
        f'distribution gap: α = Σ min(p,q) = <b>{pt["alpha"]:.3f}</b> &nbsp; '
        f'TV = <b>{pt["tv"]:.3f}</b> &nbsp; KL(q‖p) = <b>{pt["kl_qp"]:.3f}</b> &nbsp; '
        f'JSD = <b>{pt["js"]:.3f}</b>'
    )
    charts = (
        f'<div style="display:flex;gap:16px;flex-wrap:wrap;margin-top:8px;">'
        f'<div style="flex:1;min-width:240px;"><div style="color:{C["muted"]};'
        f'font-size:12px;">draft q — top {len(pt["draft_topk"]["tokens"])}</div>'
        f'{_bar_rows(pt["draft_topk"], C["draft"], pt["draft_token"])}</div>'
        f'<div style="flex:1;min-width:240px;"><div style="color:{C["muted"]};'
        f'font-size:12px;">target p — top {len(pt["target_topk"]["tokens"])}</div>'
        f'{_bar_rows(pt["target_topk"], C["target"], pt["draft_token"])}</div>'
    )
    if pt["residual_topk"]:
        charts += (
            f'<div style="flex:1;min-width:240px;"><div style="color:{C["muted"]};'
            f'font-size:12px;">residual norm(max(p−q, 0))</div>'
            f'{_bar_rows(pt["residual_topk"], C["residual"], pt["resampled_token"])}</div>'
        )
    charts += "</div>"
    return (
        f'<div style="border:1px solid {C["grid"]};border-radius:8px;'
        f'padding:10px 12px;margin:8px 0;">'
        f'<div style="color:{C["muted"]};font-size:12px;">position '
        f'{pt["abs_position"]} — draft proposed <code>{tok}</code></div>'
        f'<div style="margin:6px 0;color:{C["ink"]};">{math_line}</div>'
        f'<div style="color:{C["ink2"]};font-size:13px;">{dist_line}</div>{charts}</div>'
    )


def token_ribbon(d: dict) -> str:
    chips = []
    style = "display:inline-block;padding:2px 6px;margin:2px;border-radius:4px;color:#fff;"
    for r in d["rounds"]:
        for pt in r["positions"]:
            if pt["accepted"]:
                chips.append(
                    f'<span style="{style}background:{C["accept"]};" '
                    f'title="accepted, p/q={pt["ratio"]:.2f}">'
                    f'{_esc(pt["draft_token"])}</span>')
            else:
                chips.append(
                    f'<span style="{style}background:{C["reject"]};opacity:.55;'
                    f'text-decoration:line-through;" title="rejected">'
                    f'{_esc(pt["draft_token"])}</span>')
                chips.append(
                    f'<span style="{style}background:{C["resample"]};" '
                    f'title="resampled from residual">'
                    f'{_esc(pt["resampled_token"])}</span>')
        if r["bonus_token"] is not None:
            chips.append(
                f'<span style="{style}background:{C["bonus"]};" '
                f'title="bonus token (all accepted)">{_esc(r["bonus_token"])}</span>')
    legend = "".join(
        f'<span style="margin-right:14px;"><span style="display:inline-block;'
        f'width:10px;height:10px;background:{c};border-radius:2px;'
        f'margin-right:4px;"></span><span style="color:{C["ink2"]};'
        f'font-size:13px;">{label}</span></span>'
        for label, c in [("accepted", C["accept"]), ("rejected", C["reject"]),
                         ("resampled", C["resample"]), ("bonus", C["bonus"])]
    )
    return (f'<div style="margin:6px 0;">{legend}</div>'
            f'<div style="line-height:2;">{"".join(chips)}</div>')


def _stat_tiles(pairs: list[tuple[str, str]]) -> str:
    return (
        '<div style="display:flex;gap:24px;flex-wrap:wrap;margin:12px 0;">'
        + "".join(
            f'<div><div style="font-size:26px;font-weight:700;color:{C["ink"]};">{v}</div>'
            f'<div style="color:{C["muted"]};font-size:12px;">{k}</div></div>'
            for v, k in pairs)
        + "</div>"
    )


def render_trace(d: dict, baseline: dict | None = None) -> str:
    s = d["summary"]
    tiles = [
        (f'{s["acceptance_rate"] * 100:.0f}%', "acceptance rate"),
        (f'{s["accepted"]}/{s["proposed"]}', "draft tokens accepted"),
        (f'{s["tokens_per_target_call"]:.2f}×', "tokens per target forward pass"),
        (str(s["target_calls"]),
         f'target calls (vs {s["tokens_generated"]} autoregressive)'),
        (f'{s["tokens_per_s"]:.1f}', "tokens/s (speculative)"),
    ]
    if baseline:
        tiles.append((f'{baseline["tokens_per_s"]:.1f}', "tokens/s (target-only)"))
        if baseline["tokens_per_s"] > 0:
            tiles.append((
                f'{s["tokens_per_s"] / baseline["tokens_per_s"]:.2f}×',
                "measured wall-clock speedup"))
    rounds_html = "".join(
        f'<details {"open" if r["round_index"] < 2 else ""} style="margin:6px 0;">'
        f'<summary style="cursor:pointer;color:{C["ink"]};">round '
        f'{r["round_index"]} — {r["accepted"]}/{r["proposed"]} accepted'
        f'{", + bonus token" if r["bonus_token"] is not None else ""} '
        f'<span style="color:{C["muted"]};font-size:12px;">'
        f'(draft {r["draft_time_s"] * 1000:.0f} ms, '
        f'target {r["target_time_s"] * 1000:.0f} ms)</span></summary>'
        + "".join(_position_card(pt) for pt in r["positions"])
        + "</details>"
        for r in d["rounds"]
    )
    return (
        _WRAP + _stat_tiles(tiles) + token_ribbon(d)
        + '<h3 style="margin-top:18px;">Per-round acceptance math</h3>'
        + rounds_html + "</div>"
    )


def _heat_strip(tokens: list[str], weights: list[float], rgb: str) -> str:
    m = max(weights) if weights else 1.0
    cells = "".join(
        f'<span title="{_esc(t)} · {w:.3f}" style="display:inline-block;'
        f'min-width:8px;padding:1px 2px;font-size:10px;overflow:hidden;'
        f'max-width:52px;white-space:nowrap;vertical-align:bottom;'
        f'background:rgba({rgb},{(w / m) if m else 0:.2f});">{_esc(t)}</span>'
        for t, w in zip(tokens, weights)
    )
    return f'<div style="line-height:1.7;white-space:nowrap;overflow-x:auto;">{cells}</div>'


def render_attention(d: dict) -> str:
    """Attention differ: per position, how draft vs target attended."""
    cards = []
    for r in d["rounds"]:
        for pt in r["positions"]:
            a = pt.get("attention")
            if not a:
                continue
            status = ("accepted" if pt["accepted"] else "REJECTED")
            scolor = C["accept"] if pt["accepted"] else C["reject"]
            diff = [abs(x - y) for x, y in zip(a["target_row"], a["draft_row"])]
            cards.append(
                f'<div style="border:1px solid {C["grid"]};border-radius:8px;'
                f'padding:10px 12px;margin:8px 0;'
                f'{"border-left:4px solid " + C["reject"] + ";" if not pt["accepted"] else ""}">'
                f'<div style="font-size:13px;color:{C["ink"]};">position '
                f'{pt["abs_position"]} · <code>{_esc(pt["draft_token"])}</code> '
                f'<b style="color:{scolor};">{status}</b>'
                f' &nbsp;<span style="color:{C["muted"]};font-size:12px;">'
                f'attention diff: L1 = {a["l1"]:.3f} · cosine = {a["cosine"]:.3f} '
                f'· JSD = {a["js"]:.3f}</span></div>'
                f'<div style="color:{C["muted"]};font-size:11px;margin-top:6px;">'
                f'target attention</div>{_heat_strip(a["context_tokens"], a["target_row"], "42,120,214")}'
                f'<div style="color:{C["muted"]};font-size:11px;">draft attention</div>'
                f'{_heat_strip(a["context_tokens"], a["draft_row"], "0,131,0")}'
                f'<div style="color:{C["muted"]};font-size:11px;">|target − draft|</div>'
                f'{_heat_strip(a["context_tokens"], diff, "208,59,59")}'
                f'</div>'
            )
    if not cards:
        return (_WRAP + f'<p style="color:{C["ink2"]};">No attention captured — '
                'enable "capture attention" and re-run.</p></div>')
    intro = (
        f'<p style="color:{C["ink2"]};font-size:13px;max-width:75ch;">Each card: '
        'the mean (over layers and heads) attention distribution each model used '
        'over the recent context when predicting that position. Darker = more '
        'attention. Rejected positions are flagged — large attention divergence '
        'often precedes distributional disagreement.</p>'
    )
    return _WRAP + intro + "".join(cards) + "</div>"


def render_nim(result: dict) -> str:
    """Render the big-model cross-check (NVIDIA NIM logprobs)."""
    if "error" in result:
        return (_WRAP + f'<p style="color:{C["reject"]};">NIM cross-check failed: '
                f'{_esc(result["error"])}</p></div>')
    rows = []
    for t in result["tokens"]:
        prob = t["prob"]
        rows.append(
            f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;">'
            f'<code style="width:120px;text-align:right;overflow:hidden;'
            f'color:{C["ink2"]};">{_esc(t["token"])}</code>'
            f'<div style="flex:1;background:{C["grid"]};border-radius:4px;height:14px;">'
            f'<div style="width:{max(prob * 100, 0.5):.1f}%;height:14px;'
            f'background:{C["bonus"]};border-radius:4px;"></div></div>'
            f'<span style="width:60px;color:{C["ink2"]};font-size:12px;">'
            f'{prob:.3f}</span></div>'
        )
    return (
        _WRAP
        + _stat_tiles([
            (result["model"].split("/")[-1], "cloud reference model"),
            (f'{result["mean_prob"]:.3f}', "mean token confidence"),
        ])
        + f'<p style="color:{C["ink2"]};font-size:13px;">Continuation the large '
        'reference model produced for the same prompt (greedy), with its own '
        'per-token probability — a scale reference for what a much bigger '
        '"target" believes.</p>'
        f'<div style="border:1px solid {C["grid"]};border-radius:8px;'
        f'padding:8px 10px;margin:6px 0;color:{C["ink"]};">'
        f'{_esc(result["text"])}</div>'
        + "".join(rows) + "</div>"
    )
