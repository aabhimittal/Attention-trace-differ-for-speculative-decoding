"""Tests for specdec.backends.nim (network calls fully mocked)."""
import math

import pytest
import requests

from specdec.backends import nim


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _fake_payload():
    return {
        "choices": [{
            "message": {"content": "hello world"},
            "logprobs": {"content": [
                {"token": "hello", "logprob": -0.1},
                {"token": " world", "logprob": -0.5},
            ]},
        }],
    }


def test_available_reflects_env_var(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert nim.available() is False
    monkeypatch.setenv("NVIDIA_API_KEY", "sk-test")
    assert nim.available() is True


def test_cross_check_without_api_key_returns_error(monkeypatch):
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    result = nim.cross_check("some prompt")
    assert "error" in result
    assert "NVIDIA_API_KEY" in result["error"]


def test_cross_check_parses_success_response(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "sk-test")

    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return _FakeResponse(_fake_payload())

    monkeypatch.setattr(nim.requests, "post", fake_post)

    result = nim.cross_check("continue this", max_tokens=16)

    assert "error" not in result
    assert result["text"] == "hello world"
    assert result["model"] == nim.DEFAULT_MODEL
    assert len(result["tokens"]) == 2
    assert result["tokens"][0]["token"] == "hello"
    assert result["tokens"][0]["prob"] == pytest.approx(math.exp(-0.1), abs=1e-6)
    assert result["tokens"][1]["prob"] == pytest.approx(math.exp(-0.5), abs=1e-6)
    expected_mean = (math.exp(-0.1) + math.exp(-0.5)) / 2
    assert result["mean_prob"] == pytest.approx(expected_mean, abs=1e-6)

    # sanity on the outgoing request
    assert captured["url"] == nim.NIM_URL
    assert captured["headers"]["Authorization"] == "Bearer sk-test"
    assert captured["json"]["max_tokens"] == 16
    assert captured["json"]["temperature"] == 0.0


def test_cross_check_handles_request_exception(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "sk-test")

    def fake_post(*args, **kwargs):
        raise requests.exceptions.ConnectionError("network down")

    monkeypatch.setattr(nim.requests, "post", fake_post)

    result = nim.cross_check("continue this")
    assert "error" in result
    assert "network down" in result["error"]


def test_cross_check_handles_unexpected_response_shape(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "sk-test")

    def fake_post(*args, **kwargs):
        return _FakeResponse({"choices": []})  # will raise IndexError

    monkeypatch.setattr(nim.requests, "post", fake_post)

    result = nim.cross_check("continue this")
    assert "error" in result
    assert "unexpected response shape" in result["error"]


def test_cross_check_no_logprobs_gives_empty_tokens_and_zero_mean(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "sk-test")

    def fake_post(*args, **kwargs):
        return _FakeResponse({
            "choices": [{"message": {"content": "no logprobs here"}, "logprobs": None}],
        })

    monkeypatch.setattr(nim.requests, "post", fake_post)

    result = nim.cross_check("continue this")
    assert result["tokens"] == []
    assert result["mean_prob"] == 0.0
