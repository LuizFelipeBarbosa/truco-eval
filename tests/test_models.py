"""Model layer tests: shared policy, OpenRouter, Anthropic, and Decisions API."""

from __future__ import annotations

import http.server
import json
import socketserver
import threading
from typing import Any

from game_arena.harness import model_generation
import pytest
import tenacity

import models as truco_models
from models import (
  DECISIONS_BASE_URL,
  AnthropicModel,
  DecisionModel,
  OpenRouterModel,
  usage_cost_usd,
)
from runner.config import KIND_ANTHROPIC, ModelConfig
from truco import TrucoMatch, canonical_json


def test_default_max_tokens_is_the_benchmark_value():
  assert truco_models.DEFAULT_MAX_TOKENS == 16384
  assert truco_models.max_tokens({}) == 16384
  assert truco_models.max_tokens({"max_tokens": "512"}) == 512


@pytest.mark.parametrize("status, never_retry", [
    (400, True), (401, True), (404, True), (408, False), (429, False), (500, False), (200, False),
])
def test_non_retryable_statuses(status, never_retry):
  assert truco_models.is_non_retryable_status(status) is never_retry


def test_split_thoughts_wraps_out_of_band_reasoning():
  assert truco_models.split_thoughts("Final Answer: FOLD", "why") == (
      "Final Answer: FOLD", "<think>why</think>Final Answer: FOLD")


def test_split_thoughts_separates_inline_think_tags():
  main, full = truco_models.split_thoughts("<think>why</think>Final Answer: FOLD", None)
  assert main == "Final Answer: FOLD"
  assert full == "<think>why</think>Final Answer: FOLD"
  assert truco_models.split_thoughts("plain", None) == ("plain", "plain")


def test_served_cost_and_provider_read_the_logged_response():
  gr = model_generation.GenerateReturn(
      main_response="", main_response_and_thoughts="",
      response_for_logging={"provider": "P", "usage": {"cost": "0.25"}})
  assert truco_models.served_provider(gr) == "P"
  assert truco_models.served_cost(gr) == 0.25
  empty = model_generation.GenerateReturn(main_response="", main_response_and_thoughts="")
  assert truco_models.served_provider(empty) is None and truco_models.served_cost(empty) is None


def test_canonical_json_encoding_is_pinned():
  # Replay verification compares bytes against files written by earlier code: this encoding
  # must never change.
  assert canonical_json({"b": [1, 2], "a": "Q♠", "c": None}) == '{"a":"Q♠","b":[1,2],"c":null}'
  match = TrucoMatch(3)
  assert match.serialize_events() == "".join(canonical_json(e) + "\n" for e in match.events)


class _MockServer:
  """Threaded HTTP server that records requests and serves scripted replies."""

  def __init__(self):
    self.requests: list[dict[str, Any]] = []
    self.replies: list[tuple[int, dict[str, Any] | str]] = []
    server = self

    class Handler(http.server.BaseHTTPRequestHandler):
      def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        server.requests.append({
            "path": self.path,
            "headers": {k: v for k, v in self.headers.items()},
            "body": json.loads(body),
        })
        status, payload = server.replies.pop(0) if server.replies else (200, _ok())
        data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

      def log_message(self, *args):  # silence
        pass

    class Server(http.server.ThreadingHTTPServer):
      def server_bind(self):  # Skip the slow reverse-DNS lookup in HTTPServer.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]

    self.httpd = Server(("127.0.0.1", 0), Handler)
    self.thread = threading.Thread(
        target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    self.thread.start()

  @property
  def url(self) -> str:
    host, port = self.httpd.server_address
    return f"http://{host}:{port}/api/v1/chat/completions"

  def close(self):
    self.httpd.shutdown()
    self.httpd.server_close()


def _ok(content="Final Answer: FOLD", reasoning=None, provider="DeepInfra", **usage):
  message: dict[str, Any] = {"role": "assistant", "content": content}
  if reasoning is not None:
    message["reasoning"] = reasoning
  return {
      "id": "gen-1",
      "provider": provider,
      "model": "some/model",
      "choices": [{"message": message, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                "cost": 0.00042, "completion_tokens_details": {"reasoning_tokens": 12}}
      | usage,
  }


@pytest.fixture
def server():
  s = _MockServer()
  yield s
  s.close()


@pytest.fixture(autouse=True)
def fast_retry():
  """Disable the harness's exponential backoff for the wrapped generate methods."""
  saved = []
  for fn in (OpenRouterModel.generate_with_text_input, OpenRouterModel.generate_with_image_text_input,
             AnthropicModel.generate_with_text_input, DecisionModel.decide):
    retry = fn.retry
    saved.append((retry, retry.wait, retry.stop))
    retry.wait = tenacity.wait_none()
    retry.stop = tenacity.stop_after_attempt(4)
  yield
  for retry, wait, stop in saved:
    retry.wait, retry.stop = wait, stop


def _model(server, **kw):
  return OpenRouterModel("openai/gpt-5-mini", api_key="test-key", base_url=server.url, **kw)


def test_openrouter_request_shape_and_headers(server):
  model = _model(server, model_options={"temperature": 0.3, "top_p": 0.9, "top_k": 40,
                                        "max_tokens": 2048})
  out = model.generate_with_text_input(model_generation.ModelTextInput(
      prompt_text="Hello", system_instruction="You are seat 0."))
  assert len(server.requests) == 1
  req = server.requests[0]
  assert req["path"] == "/api/v1/chat/completions"
  assert req["headers"]["Authorization"] == "Bearer test-key"
  assert req["headers"]["Content-Type"] == "application/json"
  body = req["body"]
  assert body["model"] == "openai/gpt-5-mini"
  assert body["messages"] == [
      {"role": "system", "content": "You are seat 0."},
      {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
  ]
  assert body["max_tokens"] == 2048
  assert body["temperature"] == 0.3 and body["top_p"] == 0.9 and body["top_k"] == 40
  assert body["usage"] == {"include": True}
  assert "provider" not in body
  assert out.main_response == "Final Answer: FOLD"
  assert out.request_for_logging == body
  assert out.duration_success_only_secs is not None


def test_default_max_tokens_is_high(server):
  _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert server.requests[0]["body"]["max_tokens"] == truco_models.DEFAULT_MAX_TOKENS
  assert truco_models.DEFAULT_MAX_TOKENS >= 8192


def test_provider_pinning_passthrough_and_served_provider(server):
  provider = {"order": ["DeepInfra"], "allow_fallbacks": False}
  model = _model(server, model_options={"provider": provider, "reasoning": {"effort": "low"}})
  server.replies.append((200, _ok(provider="DeepInfra")))
  out = model.generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  body = server.requests[0]["body"]
  assert body["provider"] == provider
  assert body["reasoning"] == {"effort": "low"}
  assert truco_models.served_provider(out) == "DeepInfra"


def test_retry_on_5xx_then_success(server):
  server.replies.extend([(500, {"error": "boom"}), (503, "not json"), (200, _ok())])
  out = _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert len(server.requests) == 3
  assert out.main_response == "Final Answer: FOLD"


def test_retry_on_429(server):
  server.replies.extend([(429, {"error": {"message": "rate limited", "code": 429}}), (200, _ok())])
  _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert len(server.requests) == 2


def test_no_retry_on_4xx(server):
  server.replies.append((400, {"error": {"message": "bad request", "code": 400}}))
  with pytest.raises(model_generation.DoNotRetryError) as excinfo:
    _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert len(server.requests) == 1
  assert "bad request" in str(excinfo.value)


def test_no_retry_on_401(server):
  server.replies.append((401, {"error": {"message": "no key", "code": 401}}))
  with pytest.raises(model_generation.DoNotRetryError):
    _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert len(server.requests) == 1


def test_error_body_with_200_is_retried(server):
  server.replies.extend([(200, {"error": {"message": "provider overloaded", "code": 502}}),
                         (200, _ok())])
  _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert len(server.requests) == 2


def test_token_usage_and_cost_capture(server):
  server.replies.append((200, _ok(prompt_tokens=1000, completion_tokens=250, total_tokens=1250)))
  out = _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert out.prompt_tokens == 1000
  assert out.generation_tokens == 250
  assert out.total_tokens == 1250
  assert out.reasoning_tokens == 12
  assert truco_models.served_cost(out) == pytest.approx(0.00042)


def test_reasoning_capture(server):
  server.replies.append((200, _ok(content="Final Answer: TRUCO", reasoning="they look weak")))
  out = _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert out.main_response == "Final Answer: TRUCO"
  assert out.main_response_and_thoughts == "<think>they look weak</think>Final Answer: TRUCO"


def test_reasoning_details_fallback_and_think_tags(server):
  reply = _ok(content="<think>hmm</think>Final Answer: FOLD")
  reply["choices"][0]["message"]["reasoning_details"] = [{"type": "reasoning.text", "text": "d1"}]
  server.replies.append((200, reply))
  out = _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert out.main_response_and_thoughts.startswith("<think>d1</think>")
  # Inline think tags are stripped from main_response when no API reasoning.
  server.replies.append((200, _ok(content="<think>hmm</think>Final Answer: FOLD")))
  out = _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert out.main_response == "Final Answer: FOLD"


def test_none_content_becomes_empty_string(server):
  server.replies.append((200, _ok(content=None)))
  out = _model(server).generate_with_text_input(model_generation.ModelTextInput(prompt_text="x"))
  assert out.main_response == ""


def test_missing_api_key_raises(monkeypatch):
  monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
  with pytest.raises(ValueError):
    OpenRouterModel("openai/gpt-5-mini")
  # Self-hosted endpoints do not need a key.
  OpenRouterModel("local", base_url="http://localhost:8000/v1/chat/completions")


def test_image_text_input(server):
  model = _model(server)
  out = model.generate_with_image_text_input(model_generation.ModelImageTextInput(
      prompt_text="look", prompt_image_bytes=b"abc", prompt_image_mime_type="image/png"))
  content = server.requests[0]["body"]["messages"][0]["content"]
  assert content[0] == {"type": "text", "text": "look"}
  assert content[1]["type"] == "image_url"
  assert out.main_response == "Final Answer: FOLD"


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


def _anthropic_model(server, name="claude-haiku-5-5", **kw):
  host, port = server.httpd.server_address
  return AnthropicModel(name, api_key="test-key", base_url=f"http://{host}:{port}", **kw)


def _ask(model):
  return model.generate_with_text_input(model_generation.ModelTextInput(
      prompt_text="Your move.", system_instruction="Rules of Truco."))


def test_request_shape_caches_the_system_prompt_and_sends_no_sampling_options(server):
  server.replies.append((200, _message()))
  _ask(_anthropic_model(server, model_options={"reasoning": {"effort": "low"}, "temperature": 0.2,
                                     "max_tokens": 4000}))
  req = server.requests[0]
  assert req["path"] == "/v1/messages"
  headers = {k.lower(): v for k, v in req["headers"].items()}
  assert headers.get("authorization") == "Bearer test-key" or headers.get("x-api-key") == "test-key"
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
  _ask(_anthropic_model(server))
  body = server.requests[0]["body"]
  assert body["max_tokens"] == truco_models.DEFAULT_MAX_TOKENS and "output_config" not in body


def test_anthropic_thinking_can_be_overridden_or_disabled(server):
  server.replies.extend([(200, _message(thinking=None)), (200, _message())])
  _ask(_anthropic_model(server, model_options={"thinking": False}))
  assert "thinking" not in server.requests[0]["body"]
  custom = {"type": "enabled", "budget_tokens": 2048}
  _ask(_anthropic_model(server, model_options={"thinking": custom}))
  assert server.requests[1]["body"]["thinking"] == custom


def test_response_becomes_generate_return_with_thoughts_tokens_and_cost(server):
  server.replies.append((200, _message()))
  out = _ask(_anthropic_model(server))
  assert out.main_response == "Final Answer: FOLD"
  assert out.main_response_and_thoughts == "<think>Folding is safest.</think>Final Answer: FOLD"
  assert out.prompt_tokens == 2800 and out.generation_tokens == 120
  assert out.reasoning_tokens == 90 and out.total_tokens == 2920
  assert truco_models.served_provider(out) == "anthropic"
  # 300 x $0.10 + 120 x $0.50 + 2500 x $0.01 per million tokens.
  assert truco_models.served_cost(out) == pytest.approx((30 + 60 + 25) / 1e6)


def test_unpriced_model_has_unknown_cost():
  assert usage_cost_usd("claude-unknown", {"input_tokens": 10}) is None
  assert usage_cost_usd("claude-opus-5-5", {"input_tokens": 1_000_000,
                                            "cache_creation_input_tokens": 1_000_000}) == 9.0


def test_refusal_gives_an_empty_reply_not_an_error(server):
  server.replies.append((200, _message(text="", thinking=None, stop_reason="refusal")))
  out = _ask(_anthropic_model(server))
  assert out.main_response == "" and out.response_for_logging["stop_reason"] == "refusal"


def test_anthropic_client_error_is_not_retried(server):
  server.replies.append((400, {"type": "error", "error": {"type": "invalid_request_error",
                                                          "message": "bad"}}))
  with pytest.raises(model_generation.DoNotRetryError):
    _ask(_anthropic_model(server))
  assert len(server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 529])
def test_transient_errors_are_retried_by_the_harness_only(server, status):
  server.replies.extend([(status, {"type": "error", "error": {"type": "overloaded_error",
                                                              "message": "busy"}}),
                         (200, _message())])
  assert _ask(_anthropic_model(server)).main_response == "Final Answer: FOLD"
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


_QUESTIONS = {"action": {"type": "choice", "instructions": "Pick one.",
                         "criteria": {"FOLD": "Fold.", "PLAY 4♣": "Play 4♣."}}}


def _decision_ok(choice="PLAY 4♣", provider="TypeSafe", cost=0.00002) -> dict[str, Any]:
  usage: dict[str, Any] = {"input_tokens": 480, "output_tokens": 3}
  if cost is not None:
    usage["cost"] = cost
  return {
      "id": "dec-1", "model": "typesafe/jev-1.14", "provider": provider,
      "answers": {"action": {"type": "choice", "choice": choice, "confidence": 0.8,
                             "probabilities": {"FOLD": 0.2, "PLAY 4♣": 0.8}}},
      "usage": usage,
  }


def _decision_model(server, **kw):
  return DecisionModel("typesafe/jev-1.14", api_key="test-key", base_url=server.url, **kw)


def test_decision_request_shape_and_headers(server):
  server.replies.append((200, _decision_ok()))
  _decision_model(server).decide(["situation", "rules"], _QUESTIONS)
  req = server.requests[0]
  assert req["headers"]["Authorization"] == "Bearer test-key"
  assert req["body"] == {"model": "typesafe/jev-1.14", "state": ["situation", "rules"],
                         "questions": _QUESTIONS}


def test_provider_is_forwarded_and_nothing_else(server):
  server.replies.append((200, _decision_ok()))
  provider = {"order": ["TypeSafe"], "allow_fallbacks": False}
  _decision_model(server, model_options={"provider": provider, "temperature": 0.5}).decide("s", _QUESTIONS)
  assert server.requests[0]["body"] == {"model": "typesafe/jev-1.14", "state": "s",
                                        "questions": _QUESTIONS, "provider": provider}


def test_response_becomes_generate_return(server):
  server.replies.append((200, _decision_ok()))
  out = _decision_model(server).decide("s", _QUESTIONS)
  assert out.main_response == out.main_response_and_thoughts == "PLAY 4♣"
  assert out.prompt_tokens == 480 and out.generation_tokens == 3 and out.total_tokens == 483
  assert out.duration_success_only_secs is not None
  assert truco_models.served_cost(out) == pytest.approx(0.00002)
  assert truco_models.served_provider(out) == "TypeSafe"
  assert truco_models.served_answers(out)["action"]["probabilities"]["PLAY 4♣"] == 0.8


def test_missing_cost_is_unknown(server):
  server.replies.append((200, _decision_ok(cost=None)))
  assert truco_models.served_cost(_decision_model(server).decide("s", _QUESTIONS)) is None


def test_decision_client_error_is_not_retried(server):
  server.replies.append((400, {"error": {"code": 400, "message": "unknown field"}}))
  with pytest.raises(model_generation.DoNotRetryError):
    _decision_model(server).decide("s", _QUESTIONS)
  assert len(server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 502])
def test_transient_errors_are_retried(server, status):
  server.replies.extend([(status, {"error": "busy"}), (200, _decision_ok())])
  assert _decision_model(server).decide("s", _QUESTIONS).main_response == "PLAY 4♣"
  assert len(server.requests) == 2


def test_decide_once_does_not_retry(server):
  server.replies.append((500, {"error": "busy"}))
  with pytest.raises(RuntimeError):
    _decision_model(server).decide_once("s", _QUESTIONS)
  assert len(server.requests) == 1


def test_body_without_answers_is_an_error(server):
  server.replies.extend([(200, {"model": "x", "usage": {}})] * 4)
  with pytest.raises(RuntimeError, match="no answers"):
    _decision_model(server).decide("s", _QUESTIONS)


def test_missing_key_raises_for_openrouter(monkeypatch):
  monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
  with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
    DecisionModel("typesafe/jev-1.14")
  assert DecisionModel("x", base_url="http://localhost:1/decide").base_url != DECISIONS_BASE_URL


@pytest.mark.parametrize("prefix, slug, env_var, token_field", [
    ("openai", "gpt-5-mini", "OPENAI_API_KEY", "max_completion_tokens"),
    ("deepseek", "deepseek-reasoner", "DEEPSEEK_API_KEY", "max_tokens"),
    ("kimi", "kimi-k2-thinking", "KIMI_API_KEY", "max_tokens"),
])
def test_direct_chat_providers_request_and_reasoning_content(
    server, monkeypatch, prefix, slug, env_var, token_field
):
  monkeypatch.setenv(env_var, "direct-secret")
  cfg = ModelConfig.from_entry({
      "slug": f"{prefix}:{slug}",
      "model_options": {"reasoning": {"effort": "low"}, "max_tokens": 4096},
      "base_url": server.url,
  })
  assert cfg.kind == prefix and cfg.slug == slug
  server.replies.append((200, {
      "choices": [{"message": {"content": "Final Answer: FOLD", "reasoning_content": "weak hand"}}],
      "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
  }))
  out = cfg.build_model().generate_text_once("Your move.", "Rules")
  req = server.requests[0]
  assert req["headers"]["Authorization"] == "Bearer direct-secret"
  assert req["body"][token_field] == 4096
  assert "usage" not in req["body"] and "provider" not in req["body"]
  assert "reasoning" not in req["body"]
  if prefix == "openai":
    assert req["body"]["reasoning_effort"] == "low"
  else:
    assert "reasoning_effort" not in req["body"]
  assert out.main_response == "Final Answer: FOLD"
  assert out.main_response_and_thoughts == "<think>weak hand</think>Final Answer: FOLD"
  assert truco_models.served_provider(out) == prefix


def test_kimi_accepts_moonshot_api_key_and_missing_key_raises(monkeypatch):
  monkeypatch.delenv("KIMI_API_KEY", raising=False)
  monkeypatch.delenv("MOONSHOT_API_KEY", raising=False)
  with pytest.raises(ValueError, match="KIMI_API_KEY or MOONSHOT_API_KEY"):
    truco_models.DirectChatModel("kimi", "kimi-k2-thinking")
  monkeypatch.setenv("MOONSHOT_API_KEY", "ms-key")
  m = truco_models.DirectChatModel("kimi", "kimi-k2-thinking")
  assert m.base_url == "https://api.moonshot.ai/v1/chat/completions"
