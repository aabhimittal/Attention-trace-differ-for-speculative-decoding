"""Shared fixtures for the specdec test suite.

Uses the real (tiny) "sshleifer/tiny-gpt2" tokenizer so token ids/vocab are
realistic, but builds small *randomly initialized* GPT2LMHeadModel instances
locally (no model weights downloaded) so tests run fast and offline-safe
beyond the one tokenizer fetch.
"""
import torch
import pytest
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

PROMPT = "The quick brown fox jumps over the lazy dog and"


@pytest.fixture(scope="session")
def tokenizer():
    return AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")


def _make_model(vocab_size: int, seed: int) -> GPT2LMHeadModel:
    cfg = GPT2Config(
        vocab_size=vocab_size,
        n_positions=256,
        n_embd=32,
        n_layer=2,
        n_head=2,
        attn_implementation="eager",
    )
    torch.manual_seed(seed)
    model = GPT2LMHeadModel(cfg).eval()
    return model


@pytest.fixture(scope="session")
def draft_model(tokenizer):
    return _make_model(tokenizer.vocab_size, seed=1234)


@pytest.fixture(scope="session")
def target_model(tokenizer):
    return _make_model(tokenizer.vocab_size, seed=5678)


@pytest.fixture(scope="session")
def prompt():
    return PROMPT
