"""Anthropic model-layer tests against a local mock HTTP server."""

from __future__ import annotations

from typing import Any

from game_arena.harness import model_generation
import pytest
import tenacity

from anthropic_model import AnthropicModel, usage_cost_usd
import model_common
from runner.config import KIND_ANTHROPIC, ModelConfig
from tests.test_openrouter_model import _MockServer


def _message(text="Final Answer: FOLD", thinking="Folding is safest.", stop_reason="end_turn",
             **usage) -> dict[str, Any]:
  content: list[dict[str, Any]] = []
  if thinking is not None:
    content.append({"type": "thinking", "thinking": thinking, "signature": "sig"})
  content.append({"type": "text", "text": text})
  return {
      "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
      "content": content, "stop_reason": stop_reason, "stop_sequence": None,
      "usage": {"input_tokens": 300, "output_tokens": 120, "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 2500,
                "output_tokens_details": {"thinking_tokens": 90}} | usage,
  }


@pytest.fixture
def server():
  s = _MockServer()
  yield s
  s.close()


@pytest.fixture(autouse=True)
def fast_retry():
  """Disable the harness's exponential backoff for the wrapped generate methods."""
  retry = AnthropicModel.generate_with_text_input.retry
  saved = (retry.wait, retry.stop)
  retry.wait = tenacity.wait_none()
  retry.stop = tenacity.stop_after_attempt(4)
  yield
  retry.wait, retry.stop = saved


def _model(server, name="claude-haiku-5-5", **kw):
  host, port = server.httpd.server_address
  return AnthropicModel(name, api_key="test-key", base_url=f"http://{host}:{port}", **kw)


def _ask(model):
  return model.generate_with_text_input(model_generation.ModelTextInput(
      prompt_text="Your move.", system_instruction="Rules of Truco."))


def test_request_shape_caches_the_system_prompt_and_sends_no_sampling_options(server):
  server.replies.append((200, _message()))
  _ask(_model(server, model_options={"reasoning": {"effort": "low"}, "temperature": 0.2,
                                     "max_tokens": 4000}))
  req = server.requests[0]
  assert req["path"] == "/v1/messages"
  assert {k.lower(): v for k, v in req["headers"].items()}["x-api-key"] == "test-key"
  assert req["body"] == {
      "model": "claude-haiku-5-5", "max_tokens": 4000,
      "messages": [{"role": "user", "content": [{"type": "text", "text": "Your move."}]}],
      "system": [{"type": "text", "text": "Rules of Truco.",
                  "cache_control": {"type": "ephemeral"}}],
      "thinking": {"type": "adaptive", "display": "summarized"},
      "output_config": {"effort": "low"},
  }


def test_default_request_uses_the_benchmark_token_default_and_model_effort(server):
  server.replies.append((200, _message()))
  _ask(_model(server))
  body = server.requests[0]["body"]
  assert body["max_tokens"] == model_common.DEFAULT_MAX_TOKENS and "output_config" not in body


def test_response_becomes_generate_return_with_thoughts_tokens_and_cost(server):
  server.replies.append((200, _message()))
  out = _ask(_model(server))
  assert out.main_response == "Final Answer: FOLD"
  assert out.main_response_and_thoughts == "<think>Folding is safest.</think>Final Answer: FOLD"
  assert out.prompt_tokens == 2800 and out.generation_tokens == 120
  assert out.reasoning_tokens == 90 and out.total_tokens == 2920
  assert model_common.served_provider(out) == "anthropic"
  # 300 x $0.10 + 120 x $0.50 + 2500 x $0.01 per million tokens.
  assert model_common.served_cost(out) == pytest.approx((30 + 60 + 25) / 1e6)


def test_unpriced_model_has_unknown_cost():
  assert usage_cost_usd("claude-unknown", {"input_tokens": 10}) is None
  assert usage_cost_usd("claude-opus-5-5", {"input_tokens": 1_000_000,
                                            "cache_creation_input_tokens": 1_000_000}) == 9.0


def test_refusal_gives_an_empty_reply_not_an_error(server):
  server.replies.append((200, _message(text="", thinking=None, stop_reason="refusal")))
  out = _ask(_model(server))
  assert out.main_response == "" and out.response_for_logging["stop_reason"] == "refusal"


def test_client_error_is_not_retried(server):
  server.replies.append((400, {"type": "error", "error": {"type": "invalid_request_error",
                                                          "message": "bad"}}))
  with pytest.raises(model_generation.DoNotRetryError):
    _ask(_model(server))
  assert len(server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 529])
def test_transient_errors_are_retried_by_the_harness_only(server, status):
  server.replies.extend([(status, {"type": "error", "error": {"type": "overloaded_error",
                                                              "message": "busy"}}),
                         (200, _message())])
  assert _ask(_model(server)).main_response == "Final Answer: FOLD"
  assert len(server.requests) == 2


def test_missing_key_raises(monkeypatch):
  monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
  with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
    AnthropicModel("claude-opus-5-5")


@pytest.mark.parametrize("entry", [
    {"slug": "anthropic:claude-sonnet-5-5"},
    {"slug": "claude-sonnet-5-5", "kind": "anthropic"},
])
def test_from_entry_selects_the_anthropic_kind(entry, monkeypatch):
  monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
  cfg = ModelConfig.from_entry(entry)
  assert cfg.kind == KIND_ANTHROPIC and cfg.slug == "claude-sonnet-5-5"
  assert ModelConfig.from_entry(cfg.to_dict()) == cfg
  agent = cfg.build_agent()
  assert agent.name == "claude-sonnet-5-5"
  assert isinstance(cfg.build_model(), AnthropicModel)


def test_openrouter_claude_slug_stays_openrouter():
  assert ModelConfig.from_entry({"slug": "anthropic/claude-sonnet-5-5"}).kind == "openrouter"
