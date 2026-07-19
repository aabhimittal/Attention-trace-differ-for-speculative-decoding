"""Tests for specdec.core.warp_logits."""
import math

import pytest
import torch

from specdec.core import warp_logits


def test_warp_sums_to_one():
    torch.manual_seed(0)
    logits = torch.randn(37)
    probs = warp_logits(logits, temperature=0.9, top_k=0, top_p=1.0)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert (probs >= 0).all()


def test_temperature_zero_is_one_hot_argmax():
    torch.manual_seed(1)
    logits = torch.randn(20)
    probs = warp_logits(logits, temperature=0.0, top_k=0, top_p=1.0)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-6)
    argmax = int(logits.argmax())
    assert probs[argmax].item() == pytest.approx(1.0, abs=1e-6)
    # every other entry must be exactly zero
    other_mass = probs.sum().item() - probs[argmax].item()
    assert other_mass == pytest.approx(0.0, abs=1e-6)


def test_negative_temperature_also_greedy():
    torch.manual_seed(2)
    logits = torch.randn(15)
    probs = warp_logits(logits, temperature=-1.0, top_k=0, top_p=1.0)
    argmax = int(logits.argmax())
    assert probs[argmax].item() == pytest.approx(1.0, abs=1e-6)


def test_top_k_leaves_exactly_k_nonzero():
    torch.manual_seed(3)
    logits = torch.randn(50)  # random enough to avoid ties
    k = 5
    probs = warp_logits(logits, temperature=1.0, top_k=k, top_p=1.0)
    nonzero = int((probs > 0).sum().item())
    assert nonzero == k
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    # the surviving indices must be exactly the top-k logit indices
    expected_idx = set(torch.topk(logits, k).indices.tolist())
    actual_idx = set(torch.nonzero(probs > 0).flatten().tolist())
    assert actual_idx == expected_idx


def test_top_k_zero_means_no_filtering():
    torch.manual_seed(4)
    logits = torch.randn(30)
    probs = warp_logits(logits, temperature=1.0, top_k=0, top_p=1.0)
    assert (probs > 0).all()


def test_top_p_keeps_smallest_covering_prefix():
    # craft an exact target distribution: softmax(log(p)) == p
    probs_target = torch.tensor([0.5, 0.3, 0.1, 0.05, 0.05])
    logits = torch.log(probs_target)
    out = warp_logits(logits, temperature=1.0, top_k=0, top_p=0.7)
    # only the first two entries (cumulative 0.8 >= 0.7) should survive
    expected = torch.tensor([0.5 / 0.8, 0.3 / 0.8, 0.0, 0.0, 0.0])
    assert torch.allclose(out, expected, atol=1e-5)


def test_top_p_one_is_noop_filtering():
    torch.manual_seed(5)
    logits = torch.randn(10)
    out = warp_logits(logits, temperature=1.0, top_k=0, top_p=1.0)
    assert (out > 0).all()


def test_temperature_monotonicity_lower_temp_sharper():
    torch.manual_seed(6)
    logits = torch.randn(25) * 2.0  # some spread so temp actually matters
    hot = warp_logits(logits, temperature=0.5, top_k=0, top_p=1.0)
    cool = warp_logits(logits, temperature=1.5, top_k=0, top_p=1.0)
    assert hot.max().item() > cool.max().item()


def test_combined_top_k_and_top_p():
    torch.manual_seed(7)
    logits = torch.randn(40)
    probs = warp_logits(logits, temperature=1.0, top_k=10, top_p=0.9)
    assert probs.sum().item() == pytest.approx(1.0, abs=1e-5)
    nonzero = int((probs > 0).sum().item())
    assert nonzero <= 10
    assert nonzero >= 1
