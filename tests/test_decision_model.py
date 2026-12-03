"""Decision-model layer tests against a local mock HTTP server."""

from __future__ import annotations

from typing import Any

from game_arena.harness import model_generation
import pytest
import tenacity

from decision_model import DEFAULT_BASE_URL, DecisionModel
import model_common
from tests.test_openrouter_model import _MockServer

_QUESTIONS = {"action": {"type": "choice", "instructions": "Pick one.",
                         "criteria": {"FOLD": "Fold.", "PLAY 4♣": "Play 4♣."}}}


def _ok(choice="PLAY 4♣", provider="TypeSafe", cost=0.00002) -> dict[str, Any]:
  usage: dict[str, Any] = {"input_tokens": 480, "output_tokens": 3}
  if cost is not None:
    usage["cost"] = cost
  return {
      "id": "dec-1", "model": "typesafe/jev-1.14", "provider": provider,
      "answers": {"action": {"type": "choice", "choice": choice, "confidence": 0.8,
                             "probabilities": {"FOLD": 0.2, "PLAY 4♣": 0.8}}},
      "usage": usage,
  }


@pytest.fixture
def server():
  s = _MockServer()
  yield s
  s.close()


@pytest.fixture(autouse=True)
def fast_retry():
  """Disable the exponential backoff of ``DecisionModel.decide``."""
  retry = DecisionModel.decide.retry
  saved = (retry.wait, retry.stop)
  retry.wait = tenacity.wait_none()
  retry.stop = tenacity.stop_after_attempt(4)
  yield
  retry.wait, retry.stop = saved


def _model(server, **kw):
  return DecisionModel("typesafe/jev-1.14", api_key="test-key", base_url=server.url, **kw)


def test_request_shape_and_headers(server):
  server.replies.append((200, _ok()))
  _model(server).decide(["situation", "rules"], _QUESTIONS)
  req = server.requests[0]
  assert req["headers"]["Authorization"] == "Bearer test-key"
  assert req["body"] == {"model": "typesafe/jev-1.14", "state": ["situation", "rules"],
                         "questions": _QUESTIONS}


def test_provider_is_forwarded_and_nothing_else(server):
  server.replies.append((200, _ok()))
  provider = {"order": ["TypeSafe"], "allow_fallbacks": False}
  _model(server, model_options={"provider": provider, "temperature": 0.5}).decide("s", _QUESTIONS)
  assert server.requests[0]["body"] == {"model": "typesafe/jev-1.14", "state": "s",
                                        "questions": _QUESTIONS, "provider": provider}


def test_response_becomes_generate_return(server):
  server.replies.append((200, _ok()))
  out = _model(server).decide("s", _QUESTIONS)
  assert out.main_response == out.main_response_and_thoughts == "PLAY 4♣"
  assert out.prompt_tokens == 480 and out.generation_tokens == 3 and out.total_tokens == 483
  assert out.duration_success_only_secs is not None
  assert model_common.served_cost(out) == pytest.approx(0.00002)
  assert model_common.served_provider(out) == "TypeSafe"
  assert model_common.served_answers(out)["action"]["probabilities"]["PLAY 4♣"] == 0.8


def test_missing_cost_is_unknown(server):
  server.replies.append((200, _ok(cost=None)))
  assert model_common.served_cost(_model(server).decide("s", _QUESTIONS)) is None


def test_client_error_is_not_retried(server):
  server.replies.append((400, {"error": {"code": 400, "message": "unknown field"}}))
  with pytest.raises(model_generation.DoNotRetryError):
    _model(server).decide("s", _QUESTIONS)
  assert len(server.requests) == 1


@pytest.mark.parametrize("status", [429, 500, 502])
def test_transient_errors_are_retried(server, status):
  server.replies.extend([(status, {"error": "busy"}), (200, _ok())])
  assert _model(server).decide("s", _QUESTIONS).main_response == "PLAY 4♣"
  assert len(server.requests) == 2


def test_decide_once_does_not_retry(server):
  server.replies.append((500, {"error": "busy"}))
  with pytest.raises(RuntimeError):
    _model(server).decide_once("s", _QUESTIONS)
  assert len(server.requests) == 1


def test_body_without_answers_is_an_error(server):
  server.replies.extend([(200, {"model": "x", "usage": {}})] * 4)
  with pytest.raises(RuntimeError, match="no answers"):
    _model(server).decide("s", _QUESTIONS)


def test_missing_key_raises_for_openrouter(monkeypatch):
  monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
  with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
    DecisionModel("typesafe/jev-1.14")
  assert DecisionModel("x", base_url="http://localhost:1/decide").base_url != DEFAULT_BASE_URL
