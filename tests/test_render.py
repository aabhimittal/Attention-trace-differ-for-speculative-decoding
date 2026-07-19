"""Tests for specdec.render's HTML generation (pure dict fixtures, no models)."""
from specdec.render import render_attention, render_nim, render_trace


def _topk(tokens, probs):
    return {"tokens": tokens, "probs": probs}


def _position(abs_position, draft_token, accepted, q=0.4, p=0.3, ratio=0.75,
              accept_prob=0.75, u=0.1, resampled_token=None, residual_topk=None,
              attention=None):
    return {
        "abs_position": abs_position,
        "draft_token": draft_token,
        "draft_token_id": 1,
        "q": q, "p": p, "ratio": ratio, "accept_prob": accept_prob, "u": u,
        "accepted": accepted,
        "alpha": 0.6, "tv": 0.4, "kl_qp": 0.1, "js": 0.05,
        "draft_topk": _topk(["a", "b"], [0.5, 0.3]),
        "target_topk": _topk(["a", "c"], [0.4, 0.2]),
        "residual_topk": residual_topk,
        "resampled_token": resampled_token,
        "resampled_token_id": 2 if resampled_token else None,
        "attention": attention,
    }


def _fake_trace_dict():
    round0 = {
        "round_index": 0, "proposed": 2, "accepted": 2,
        "bonus_token": "!", "bonus_token_id": 5,
        "draft_time_s": 0.01, "target_time_s": 0.02,
        "positions": [
            _position(0, "hi", True),
            _position(1, "there", True),
        ],
    }
    round1 = {
        "round_index": 1, "proposed": 2, "accepted": 1,
        "bonus_token": None, "bonus_token_id": None,
        "draft_time_s": 0.01, "target_time_s": 0.02,
        "positions": [
            _position(2, "ok", True),
            _position(3, "<script>", False, resampled_token="safe",
                       residual_topk=_topk(["safe", "x"], [0.6, 0.1])),
        ],
    }
    summary = {
        "proposed": 4, "accepted": 3, "acceptance_rate": 0.75,
        "tokens_generated": 5, "target_calls": 2,
        "tokens_per_target_call": 2.5, "draft_time_s": 0.02,
        "target_time_s": 0.04, "wall_time_s": 0.1,
        "tokens_per_s": 50.0, "mean_alpha": 0.6,
    }
    return {
        "prompt": "hello", "gamma": 2, "temperature": 0.8, "top_k": 0,
        "top_p": 1.0, "seed": 0, "draft_name": "draft", "target_name": "target",
        "rounds": [round0, round1], "output_text": "hi there ok safe",
        "wall_time_s": 0.1, "summary": summary,
    }


def test_render_trace_contains_acceptance_rate():
    html_out = render_trace(_fake_trace_dict())
    assert "acceptance rate" in html_out


def test_render_trace_contains_ribbon_legend_words():
    html_out = render_trace(_fake_trace_dict())
    for word in ["accepted", "rejected", "resampled", "bonus"]:
        assert word in html_out


def test_render_trace_escapes_html_in_tokens():
    html_out = render_trace(_fake_trace_dict())
    assert "&lt;script&gt;" in html_out
    assert "<script>" not in html_out


def test_render_trace_with_baseline_adds_speedup_tile():
    html_out = render_trace(_fake_trace_dict(), baseline={"tokens_per_s": 25.0})
    assert "speedup" in html_out
    assert "target-only" in html_out


def test_render_trace_shows_bonus_token_note():
    html_out = render_trace(_fake_trace_dict())
    assert "bonus token" in html_out


def test_render_attention_no_attention_friendly_message():
    d = _fake_trace_dict()  # positions all have attention=None
    html_out = render_attention(d)
    assert "No attention captured" in html_out


def test_render_attention_with_attention_data():
    d = _fake_trace_dict()
    attn = {
        "context_tokens": ["a", "b", "c"],
        "draft_row": [0.2, 0.3, 0.5],
        "target_row": [0.1, 0.4, 0.5],
        "l1": 0.2, "cosine": 0.95, "js": 0.01,
    }
    d["rounds"][1]["positions"][1]["attention"] = attn
    html_out = render_attention(d)
    assert "No attention captured" not in html_out
    assert "attention diff" in html_out
    assert "REJECTED" in html_out


def test_render_nim_error_contains_failed():
    html_out = render_nim({"error": "boom"})
    assert "failed" in html_out
    assert "boom" in html_out


def test_render_nim_success():
    result = {
        "model": "meta/llama-3.1-70b-instruct",
        "text": "a continuation",
        "tokens": [{"token": "a", "logprob": -0.1, "prob": 0.9}],
        "mean_prob": 0.9,
    }
    html_out = render_nim(result)
    assert "llama-3.1-70b-instruct" in html_out
    assert "a continuation" in html_out
