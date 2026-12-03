"""Decision-model class: OpenRouter's Decisions API (Jev, Clef, pplx-decider, ...).

Decision models do not generate text. A request carries a ``state`` (the
context) and named typed ``questions``; for a ``choice`` question the reply is
the most probable option plus a probability for every option, computed in one
forward pass. OpenRouter serves every such model behind one endpoint
(``POST /api/alpha/decisions``), so one class covers the whole family.

Because the input is ``state`` + ``questions`` rather than chat content, this
is not a harness ``MultimodalModel``; ``runner.agents.DecisionAgent`` drives it
directly. It still returns a harness ``GenerateReturn`` so the match stats read
tokens, ``provider`` and ``usage.cost`` exactly as for the chat layers:

* ``main_response`` is the chosen option of the first question.
* ``response_for_logging`` is the full response (``answers`` with every
  option's probability, ``provider``, ``usage.cost`` in USD).
* ``prompt_tokens`` / ``generation_tokens`` are ``usage.input_tokens`` /
  ``usage.output_tokens`` (output is free on every current provider).

Retry policy matches the harness and ``model_common``: an HTTP 4xx other than
408/429 raises ``DoNotRetryError`` and is never retried; anything else is
retried by ``decide`` with random exponential backoff for up to an hour.
``decide_once`` makes one request with no retry (the preflight uses it).
"""

from __future__ import annotations

import datetime
import os
import time
from typing import Any, Mapping

from absl import logging
from game_arena.harness import model_generation
import requests
import tenacity

import model_common

DEFAULT_BASE_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_TIMEOUT_SECS = 600


def _should_retry(retry_state: tenacity.RetryCallState) -> bool:
  """Retry any failure except ``DoNotRetryError`` (the harness's condition)."""
  if retry_state.outcome is None or not retry_state.outcome.failed:
    return False
  return not isinstance(retry_state.outcome.exception(), model_generation.DoNotRetryError)


class DecisionModel:
  """A decision model served through OpenRouter's Decisions API (or a compatible URL)."""

  def __init__(
      self,
      model_name: str,
      *,
      model_options: Mapping[str, Any] | None = None,
      api_options: Mapping[str, Any] | None = None,
      api_key: str | None = None,
      base_url: str = DEFAULT_BASE_URL,
  ):
    self._model_name = model_name
    self._model_options = dict(model_options or {})
    self._api_options = dict(api_options or {})
    if api_key is None:
      api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
      if base_url == DEFAULT_BASE_URL:
        raise ValueError(
            "OPENROUTER_API_KEY environment variable not set. Set it to use "
            f"{model_name} through OpenRouter."
        )
      api_key = "none"  # Self-hosted endpoints usually ignore the token.
    self._base_url = base_url
    self._headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": self._api_options.get("referer", "https://github.com/truco-eval"),
        "X-Title": self._api_options.get("title", "truco-eval"),
    }

  @property
  def model_name(self) -> str:
    return self._model_name

  @property
  def base_url(self) -> str:
    return self._base_url

  def build_request(self, state: Any, questions: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON body that will be POSTed (exposed for logging and tests).

    Only fields the Decisions API defines are sent: it rejects unknown ones.
    """
    request: dict[str, Any] = {
        "model": self._model_name,
        "state": state,
        "questions": dict(questions),
    }
    if self._model_options.get("provider") is not None:
      request["provider"] = self._model_options["provider"]
    return request

  def _post(self, request: Mapping[str, Any]) -> dict[str, Any]:
    timeout = self._api_options.get("timeout", DEFAULT_TIMEOUT_SECS)
    try:
      response = requests.post(
          self._base_url, json=request, headers=self._headers, timeout=timeout
      )
    except requests.exceptions.RequestException as e:
      # Connection errors / timeouts are transient: let the retry loop handle them.
      raise RuntimeError(f"Decisions request failed: {e}") from e
    status = response.status_code
    if model_common.is_non_retryable_status(status):
      raise model_generation.DoNotRetryError(
          f"Decisions API returned HTTP {status} for model {self._model_name}",
          info=response.text[:2000],
      )
    if status != 200:
      raise RuntimeError(
          f"Decisions API returned HTTP {status} for model {self._model_name}: "
          f"{response.text[:500]}"
      )
    try:
      body = response.json()
    except ValueError as e:
      raise RuntimeError(f"Decisions API returned non-JSON body: {response.text[:500]}") from e
    if "error" in body and not body.get("answers"):
      err = body["error"]
      code = err.get("code") if isinstance(err, dict) else None
      if isinstance(code, int) and model_common.is_non_retryable_status(code):
        raise model_generation.DoNotRetryError(
            f"Decisions API error {code} for model {self._model_name}", info=err
        )
      raise RuntimeError(f"Decisions API error for model {self._model_name}: {err}")
    if not isinstance(body.get("answers"), dict):
      raise RuntimeError(f"Decisions API response has no answers: {str(body)[:500]}")
    return body

  def decide_once(
      self, state: Any, questions: Mapping[str, Any]
  ) -> model_generation.GenerateReturn:
    """One request without retry; ``main_response`` is the first question's answer."""
    request = self.build_request(state, questions)
    start = time.perf_counter()
    body = self._post(request)
    elapsed = time.perf_counter() - start

    first = next(iter(request["questions"]), None)
    answer = body["answers"].get(first) or {}
    choice = answer.get("choice")
    main_response = "" if choice is None else str(choice)
    usage = body.get("usage") or {}
    logging.info(
        "Decisions API served %s via provider %s (usage=%s)",
        self._model_name, body.get("provider"), usage,
    )
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    total = (input_tokens or 0) + (output_tokens or 0) if usage else None
    return model_generation.GenerateReturn(
        main_response=main_response,
        main_response_and_thoughts=main_response,
        request_for_logging=request,
        response_for_logging=body,
        generation_tokens=output_tokens,
        prompt_tokens=input_tokens,
        total_tokens=total,
        duration_success_only_secs=elapsed,
    )

  @tenacity.retry(
      retry=_should_retry,
      wait=tenacity.wait_random_exponential(min=1, max=60),
      stop=tenacity.stop_after_delay(datetime.timedelta(minutes=60)),
      reraise=True,
  )
  def decide(self, state: Any, questions: Mapping[str, Any]) -> model_generation.GenerateReturn:
    """``decide_once`` with the harness retry policy."""
    return self.decide_once(state, questions)

