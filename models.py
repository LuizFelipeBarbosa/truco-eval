"""Model layers and shared policy: OpenRouter, Kaggle Proxy, Anthropic, and Decisions API.

Every layer returns ``GenerateReturn`` objects whose ``response_for_logging`` is
OpenRouter-shaped (``provider`` and ``usage.cost`` in USD, plus ``answers`` for
decision models), read through :func:`served_provider`, :func:`served_cost`, and
:func:`served_answers`.

Shared policy:
* ``max_tokens`` defaults to :data:`DEFAULT_MAX_TOKENS` (chat layers only).
* HTTP 4xx other than 408/429 raises ``DoNotRetryError`` and is never retried;
  everything else is retried (by the harness retry decorator or ``tenacity``).
* Out-of-band reasoning is wrapped in ``<think>`` tags in
  ``main_response_and_thoughts``; otherwise inline ``<think>`` tags are split.

Optional provider SDKs (``anthropic``, ``kaggle_benchmarks``, ``openai``) are
imported lazily so the orchestrator and tests can import this module without them.
"""

from __future__ import annotations

import base64
import datetime
import os
import time
from typing import Any, Mapping, Sequence

from absl import logging
from game_arena.harness import model_generation
import tenacity

DEFAULT_MAX_TOKENS = 16384
RETRYABLE_4XX = (408, 429)
DEFAULT_TIMEOUT_SECS = 600

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
DECISIONS_BASE_URL = "https://openrouter.ai/api/alpha/decisions"
ANTHROPIC_PROVIDER = "anthropic"
KBENCH_PROVIDER = "kaggle-model-proxy"

_PASSTHROUGH_OPTIONS = (
    "temperature", "top_p", "top_k", "provider", "reasoning", "reasoning_effort", "thinking",
    "seed", "stop", "presence_penalty", "frequency_penalty", "repetition_penalty",
    "min_p", "top_a", "response_format",
)

DIRECT_PROVIDERS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1/chat/completions",
        "env_vars": ("OPENAI_API_KEY",),
        "token_field": "max_completion_tokens",
        "label": "OpenAI",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/chat/completions",
        "env_vars": ("DEEPSEEK_API_KEY",),
        "token_field": "max_tokens",
        "label": "DeepSeek",
    },
    "kimi": {
        "base_url": "https://api.moonshot.ai/v1/chat/completions",
        "env_vars": ("KIMI_API_KEY", "MOONSHOT_API_KEY"),
        "token_field": "max_tokens",
        "label": "Kimi",
    },
}

# USD per million tokens on the Claude API (prompts up to 100K tokens; ours are ~5K):
# (input, output, 5-minute cache write = 1.25x input, cache read).
PRICES_USD_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


# ------------------------------------------------------------------ shared policy

def max_tokens(model_options: Mapping[str, Any]) -> int:
  """The request's ``max_tokens``: the configured value or the default."""
  return int(model_options.get("max_tokens", DEFAULT_MAX_TOKENS))


def is_non_retryable_status(status: int) -> bool:
  """Whether an HTTP status is a 4xx that can never succeed on retry."""
  return 400 <= status < 500 and status not in RETRYABLE_4XX


def text_content(prompt_text: str) -> list[dict[str, Any]]:
  """Chat content parts for a text-only prompt."""
  return [{"type": "text", "text": prompt_text}]


def split_thoughts(content: str, reasoning: str | None) -> tuple[str, str]:
  """Return ``(main_response, main_response_and_thoughts)`` for a reply."""
  if reasoning:
    return content, f"<think>{reasoning}</think>{content}"
  separated = model_generation.separate_main_response_and_thoughts(content)
  return (separated[0] if separated is not None else content), content


def served_provider(generate_return: model_generation.GenerateReturn) -> str | None:
  """Return the provider that served a response, when it is recorded."""
  return (generate_return.response_for_logging or {}).get("provider")


def served_cost(generate_return: model_generation.GenerateReturn) -> float | None:
  """Return the recorded response cost in USD, when present."""
  cost = ((generate_return.response_for_logging or {}).get("usage") or {}).get("cost")
  return float(cost) if cost is not None else None


def served_answers(generate_return: model_generation.GenerateReturn) -> dict[str, Any] | None:
  """Return a decision model's ``answers`` (with probabilities), or ``None``."""
  answers = (generate_return.response_for_logging or {}).get("answers")
  return answers if isinstance(answers, dict) else None


# ------------------------------------------------------------------ HTTP helpers

def _openrouter_headers(
    model_name: str, base_url: str, default_url: str,
    api_key: str | None, api_options: Mapping[str, Any],
) -> dict[str, str]:
  if api_key is None:
    api_key = os.environ.get("OPENROUTER_API_KEY")
  if not api_key:
    if base_url == default_url:
      raise ValueError(
          "OPENROUTER_API_KEY environment variable not set. Set it to use "
          f"{model_name} through OpenRouter."
      )
    api_key = "none"  # Self-hosted endpoints usually ignore the token.
  return {
      "Authorization": f"Bearer {api_key}",
      "Content-Type": "application/json",
      "HTTP-Referer": api_options.get("referer", "https://github.com/LuizFelipeBarbosa/truco-eval"),
      "X-Title": api_options.get("title", "truco-eval"),
  }


def _post_json(
    url: str, request: Mapping[str, Any], headers: Mapping[str, str],
    timeout: float, *, label: str, model_name: str, ok_key: str,
) -> dict[str, Any]:
  import requests  # pylint: disable=import-outside-toplevel

  try:
    response = requests.post(url, json=request, headers=headers, timeout=timeout)
  except requests.exceptions.RequestException as e:
    raise RuntimeError(f"{label} request failed: {e}") from e
  status = response.status_code
  if is_non_retryable_status(status):
    raise model_generation.DoNotRetryError(
        f"{label} returned HTTP {status} for model {model_name}",
        info=response.text[:2000],
    )
  if status != 200:
    raise RuntimeError(
        f"{label} returned HTTP {status} for model {model_name}: {response.text[:500]}"
    )
  try:
    body = response.json()
  except ValueError as e:
    raise RuntimeError(f"{label} returned non-JSON body: {response.text[:500]}") from e
  if "error" in body and not body.get(ok_key):
    err = body["error"]
    code = err.get("code") if isinstance(err, dict) else None
    if isinstance(code, int) and is_non_retryable_status(code):
      raise model_generation.DoNotRetryError(f"{label} error {code} for model {model_name}", info=err)
    raise RuntimeError(f"{label} error for model {model_name}: {err}")
  return body


class _TextMultimodalModel(model_generation.MultimodalModel):
  """Shared plumbing for harness ``MultimodalModel`` adapters."""

  def __init__(self, model_name: str, *, model_options: Mapping[str, Any] | None = None,
               api_options: Mapping[str, Any] | None = None):
    super().__init__(model_name, model_options=model_options, api_options=api_options)
    self._model_options = dict(self._model_options or {})
    self._api_options = dict(self._api_options or {})

  def _generate(self, content: Sequence[Mapping[str, Any]],
                system_instruction: str | None = None) -> model_generation.GenerateReturn:
    raise NotImplementedError

  def generate_text_once(self, prompt_text: str,
                         system_instruction: str | None = None) -> model_generation.GenerateReturn:
    """One request without the harness retry that wraps ``generate_with_text_input``."""
    return self._generate(text_content(prompt_text), system_instruction)

  def generate_with_text_input(
      self, model_input: model_generation.ModelTextInput
  ) -> model_generation.GenerateReturn:
    return self.generate_text_once(model_input.prompt_text, model_input.system_instruction)

  def generate_with_image_text_input(
      self, model_input: model_generation.ModelImageTextInput
  ) -> model_generation.GenerateReturn:
    from game_arena.harness import model_generation_http  # pylint: disable=import-outside-toplevel

    content = model_generation_http._create_image_text_content(model_input)  # pylint: disable=protected-access
    return self._generate(content, model_input.system_instruction)


# ------------------------------------------------------------------ OpenRouter

class OpenRouterModel(_TextMultimodalModel):
  """Wrapper for models served through OpenRouter (or any OpenAI-compatible URL)."""

  DEFAULT_BASE_URL = OPENROUTER_BASE_URL
  _PROVIDER_NAME: str | None = None
  _HTTP_LABEL = "OpenRouter"
  _TOKEN_FIELD = "max_tokens"
  _INCLUDE_USAGE_DEFAULT = True

  def __init__(
      self, model_name: str, *,
      model_options: Mapping[str, Any] | None = None,
      api_options: Mapping[str, Any] | None = None,
      api_key: str | None = None,
      base_url: str = OPENROUTER_BASE_URL,
  ):
    super().__init__(model_name, model_options=model_options, api_options=api_options)
    self._base_url = base_url
    self._headers = _openrouter_headers(
        model_name, base_url, OPENROUTER_BASE_URL, api_key, self._api_options
    )

  @property
  def base_url(self) -> str:
    return self._base_url

  def build_request(self, content: Sequence[Mapping[str, Any]],
                    system_instruction: str | None = None) -> dict[str, Any]:
    """The JSON body that will be POSTed (exposed for logging and tests)."""
    messages: list[dict[str, Any]] = []
    if system_instruction is not None:
      messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": list(content)})
    request: dict[str, Any] = {
        "model": self._model_name,
        "messages": messages,
        self._TOKEN_FIELD: max_tokens(self._model_options),
    }
    for option in _PASSTHROUGH_OPTIONS:
      if option in self._model_options:
        if self._PROVIDER_NAME is not None and option == "provider":
          continue
        if self._PROVIDER_NAME is not None and option == "reasoning":
          if self._PROVIDER_NAME == "openai":
            if effort := (self._model_options["reasoning"] or {}).get("effort"):
              request["reasoning_effort"] = effort
          continue
        request[option] = self._model_options[option]
    if self._api_options.get("include_usage", self._INCLUDE_USAGE_DEFAULT):
      request["usage"] = {"include": True}
    if extra_body := self._model_options.get("extra_body"):
      request.update(dict(extra_body))
    return request

  def _post(self, request: Mapping[str, Any]) -> dict[str, Any]:
    return _post_json(
        self._base_url, request, self._headers,
        self._api_options.get("timeout", DEFAULT_TIMEOUT_SECS),
        label=self._HTTP_LABEL, model_name=self._model_name, ok_key="choices",
    )

  def _generate(self, content: Sequence[Mapping[str, Any]],
                system_instruction: str | None = None) -> model_generation.GenerateReturn:
    request = self.build_request(content, system_instruction)
    completion = self._post(request)
    choices = completion.get("choices") or []
    if not choices:
      raise RuntimeError(f"{self._HTTP_LABEL} response has no choices: {completion}")
    message = choices[0].get("message") or {}
    content_text = message.get("content")
    if content_text is None:
      logging.warning("%s completion content is None for %s. Returning empty string.",
                      self._HTTP_LABEL, self._model_name)
      content_text = ""
    elif isinstance(content_text, list):
      content_text = "".join(p.get("text", "") for p in content_text if isinstance(p, dict))
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if not reasoning and message.get("reasoning_details"):
      parts = [str(t) for d in message["reasoning_details"]
               if isinstance(d, dict) and (t := d.get("text") or d.get("summary"))]
      reasoning = "\n".join(parts) or None
    main_response, with_thoughts = split_thoughts(content_text, reasoning)
    usage = completion.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    if self._PROVIDER_NAME is not None and not completion.get("provider"):
      completion = {**completion, "provider": self._PROVIDER_NAME}
    logging.info("%s served %s via provider %s (usage=%s)",
                 self._HTTP_LABEL, self._model_name, completion.get("provider"), usage)
    return model_generation.GenerateReturn(
        main_response=main_response,
        main_response_and_thoughts=with_thoughts,
        request_for_logging=request,
        response_for_logging=completion,
        generation_tokens=usage.get("completion_tokens"),
        prompt_tokens=usage.get("prompt_tokens"),
        reasoning_tokens=details.get("reasoning_tokens"),
        total_tokens=usage.get("total_tokens"),
    )


class DirectChatModel(OpenRouterModel):
  """Direct OpenAI-compatible chat endpoint (OpenAI, DeepSeek, Kimi/Moonshot)."""

  _INCLUDE_USAGE_DEFAULT = False

  def __init__(
      self, provider: str, model_name: str, *,
      model_options: Mapping[str, Any] | None = None,
      api_options: Mapping[str, Any] | None = None,
      api_key: str | None = None,
      base_url: str | None = None,
  ):
    if provider not in DIRECT_PROVIDERS:
      raise ValueError(f"Unknown direct provider {provider!r}")
    spec = DIRECT_PROVIDERS[provider]
    _TextMultimodalModel.__init__(
        self, model_name, model_options=model_options, api_options=api_options)
    self._PROVIDER_NAME = provider
    self._HTTP_LABEL = spec["label"]
    self._TOKEN_FIELD = spec["token_field"]
    self._base_url = base_url or spec["base_url"]
    if api_key is None:
      api_key = next((v for var in spec["env_vars"] if (v := os.environ.get(var))), None)
    if not api_key:
      if self._base_url == spec["base_url"]:
        env_hint = " or ".join(spec["env_vars"])
        raise ValueError(
            f"{env_hint} environment variable not set. Set it to use {model_name} via {spec['label']}."
        )
      api_key = "none"
    self._headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


# ------------------------------------------------------------ Kaggle Model Proxy

def resolve_slug(slug: str, available) -> str:
  """Map a bare slug (``gpt-oss-20b``) to the proxy key (``openai/gpt-oss-20b``)."""
  if slug in available:
    return slug

  def bare(key: str) -> set[str]:
    name = key.split("/", 1)[-1]
    return {name.split("@", 1)[0], name.replace("@", "-")}

  matches = [k for k in available if slug in bare(k)]
  if len(matches) == 1:
    return matches[0]
  raise ValueError(f"{slug!r} is not available on the Model Proxy (matches: {matches}). "
                   f"Available: {sorted(available)}")


class KbenchModel(_TextMultimodalModel):
  """A model served through the Kaggle Model Proxy via ``kaggle_benchmarks``."""

  def __init__(self, model_name: str, *, model_options: Mapping[str, Any] | None = None,
               api_options: Mapping[str, Any] | None = None):
    super().__init__(model_name, model_options=model_options, api_options=api_options)
    import kaggle_benchmarks as kbench  # pylint: disable=import-outside-toplevel

    self._kbench = kbench
    self._llm = kbench.llms[resolve_slug(model_name, kbench.llms)]
    self._llm.stream_responses = False  # Streaming drops reasoning traces.

  def _generate(self, content: Sequence[Mapping[str, Any]],
                system_instruction: str | None = None) -> model_generation.GenerateReturn:
    if any(part.get("type") != "text" for part in content):
      raise model_generation.UnsupportedCapabilityError("Truco prompts are text-only.")
    prompt_text = "".join(part["text"] for part in content)
    kwargs: dict[str, Any] = {"max_tokens": max_tokens(self._model_options)}
    if effort := (self._model_options.get("reasoning") or {}).get("effort"):
      kwargs["reasoning"] = effort
    request = {"model": self._model_name, "system": system_instruction,
               "prompt": prompt_text, **kwargs}
    error: Exception | None = None
    with self._kbench.chats.new(f"truco:{self._model_name}", orphan=True):
      self._kbench.user.send(prompt_text)
      try:
        message = self._llm.respond(system=system_instruction, **kwargs)
      except Exception as e:  # pylint: disable=broad-exception-caught
        error = e
    if error is not None:
      import openai  # pylint: disable=import-outside-toplevel

      if isinstance(error, openai.APIStatusError) and is_non_retryable_status(error.status_code):
        raise model_generation.DoNotRetryError(
            f"Model Proxy returned HTTP {error.status_code} for {self._model_name}",
            info=str(error)[:2000],
        ) from error
      raise error
    main_response, with_thoughts = split_thoughts(message.content or "", message.reasoning_traces)
    usage = message.usage
    cost_nd = usage.total_cost_nanodollars
    total = (None if usage.input_tokens is None or usage.output_tokens is None
             else usage.input_tokens + usage.output_tokens)
    return model_generation.GenerateReturn(
        main_response=main_response,
        main_response_and_thoughts=with_thoughts,
        request_for_logging=request,
        response_for_logging={
            "provider": KBENCH_PROVIDER,
            "usage": {
                "prompt_tokens": usage.input_tokens,
                "completion_tokens": usage.output_tokens,
                "cost": None if cost_nd is None else cost_nd / 1e9,
                "backend_latency_ms": usage.total_backend_latency_ms,
            },
        },
        generation_tokens=usage.output_tokens,
        prompt_tokens=usage.input_tokens,
        total_tokens=total,
    )

  def generate_with_image_text_input(
      self, model_input: model_generation.ModelImageTextInput
  ) -> model_generation.GenerateReturn:
    raise model_generation.UnsupportedCapabilityError("Truco prompts are text-only.")


# -------------------------------------------------------------------- Anthropic

def usage_cost_usd(model_name: str, usage: Mapping[str, Any]) -> float | None:
  """Cost of one Anthropic response from its ``usage``, or ``None`` if unpriced."""
  prices = PRICES_USD_PER_MTOK.get(model_name)
  if prices is None:
    return None
  in_p, out_p, write_p, read_p = prices
  return (
      (usage.get("input_tokens") or 0) * in_p
      + (usage.get("output_tokens") or 0) * out_p
      + (usage.get("cache_creation_input_tokens") or 0) * write_p
      + (usage.get("cache_read_input_tokens") or 0) * read_p
  ) / 1e6


def _anthropic_content(content: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  blocks: list[dict[str, Any]] = []
  for part in content:
    if part.get("type") == "text":
      blocks.append({"type": "text", "text": part["text"]})
    elif part.get("type") == "image_url":
      header, _, data = part["image_url"]["url"].partition(",")
      if not header.startswith("data:") or ";base64" not in header:
        raise ValueError("Only base64 data-URL images are supported")
      base64.b64decode(data, validate=True)
      media_type = header[len("data:"):].split(";", 1)[0]
      blocks.append({"type": "image",
                     "source": {"type": "base64", "media_type": media_type, "data": data}})
    else:
      raise ValueError(f"Unsupported content part {part.get('type')!r}")
  return blocks


class AnthropicModel(_TextMultimodalModel):
  """A Claude model called directly through the Anthropic Messages API."""

  def __init__(
      self, model_name: str, *,
      model_options: Mapping[str, Any] | None = None,
      api_options: Mapping[str, Any] | None = None,
      api_key: str | None = None,
      base_url: str | None = None,
  ):
    super().__init__(model_name, model_options=model_options, api_options=api_options)
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
      raise ValueError(
          "ANTHROPIC_API_KEY environment variable not set. Set it to use "
          f"{model_name} through the Anthropic API."
      )
    import anthropic  # pylint: disable=import-outside-toplevel

    self._anthropic = anthropic
    self._client = anthropic.Anthropic(
        api_key=api_key, base_url=base_url, max_retries=0,
        timeout=self._api_options.get("timeout", DEFAULT_TIMEOUT_SECS),
    )

  def build_request(self, content: Sequence[Mapping[str, Any]],
                    system_instruction: str | None = None) -> dict[str, Any]:
    """The keyword arguments of ``messages.create`` (exposed for logging and tests)."""
    request: dict[str, Any] = {
        "model": self._model_name,
        "max_tokens": max_tokens(self._model_options),
        "messages": [{"role": "user", "content": _anthropic_content(content)}],
    }
    thinking = self._model_options.get("thinking", {"type": "adaptive", "display": "summarized"})
    if thinking:
      request["thinking"] = thinking
    if system_instruction is not None:
      request["system"] = [{"type": "text", "text": system_instruction,
                            "cache_control": {"type": "ephemeral"}}]
    if effort := (self._model_options.get("reasoning") or {}).get("effort"):
      request["output_config"] = {"effort": effort}
    return request

  def _create(self, request: Mapping[str, Any]) -> Any:
    anthropic = self._anthropic
    try:
      return self._client.messages.create(**request)
    except anthropic.APIStatusError as e:
      if is_non_retryable_status(e.status_code):
        raise model_generation.DoNotRetryError(
            f"Anthropic returned HTTP {e.status_code} for model {self._model_name}",
            info=str(e)[:2000],
        ) from e
      raise RuntimeError(
          f"Anthropic returned HTTP {e.status_code} for model {self._model_name}: {str(e)[:500]}"
      ) from e
    except anthropic.APIConnectionError as e:
      raise RuntimeError(f"Anthropic request failed: {e}") from e

  def _generate(self, content: Sequence[Mapping[str, Any]],
                system_instruction: str | None = None) -> model_generation.GenerateReturn:
    request = self.build_request(content, system_instruction)
    message = self._create(request)
    texts = [b.text for b in message.content if b.type == "text"]
    thoughts = [b.thinking for b in message.content if b.type == "thinking" and b.thinking]
    if message.stop_reason not in ("end_turn", "stop_sequence"):
      logging.warning("Anthropic %s stopped with %s", self._model_name, message.stop_reason)
    main_response, with_thoughts = split_thoughts("".join(texts), "\n".join(thoughts) or None)
    usage = message.usage.model_dump() if message.usage else {}
    usage["cost"] = usage_cost_usd(self._model_name, usage)
    response = message.model_dump(mode="json")
    response["provider"] = ANTHROPIC_PROVIDER
    response["usage"] = usage
    prompt_tokens = sum(usage.get(k) or 0 for k in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    output_tokens = usage.get("output_tokens")
    details = usage.get("output_tokens_details") or {}
    logging.info("Anthropic served %s (usage=%s)", self._model_name, usage)
    return model_generation.GenerateReturn(
        main_response=main_response,
        main_response_and_thoughts=with_thoughts,
        request_for_logging=request,
        response_for_logging=response,
        generation_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        reasoning_tokens=details.get("thinking_tokens"),
        total_tokens=prompt_tokens + (output_tokens or 0),
    )


# -------------------------------------------------------------- Decision models

def _should_retry(retry_state: tenacity.RetryCallState) -> bool:
  if retry_state.outcome is None or not retry_state.outcome.failed:
    return False
  return not isinstance(retry_state.outcome.exception(), model_generation.DoNotRetryError)


class DecisionModel:
  """A decision model served through OpenRouter's Decisions API (or compatible URL)."""

  DEFAULT_BASE_URL = DECISIONS_BASE_URL

  def __init__(
      self, model_name: str, *,
      model_options: Mapping[str, Any] | None = None,
      api_options: Mapping[str, Any] | None = None,
      api_key: str | None = None,
      base_url: str = DECISIONS_BASE_URL,
  ):
    self._model_name = model_name
    self._model_options = dict(model_options or {})
    self._api_options = dict(api_options or {})
    self._base_url = base_url
    self._headers = _openrouter_headers(
        model_name, base_url, DECISIONS_BASE_URL, api_key, self._api_options
    )

  @property
  def model_name(self) -> str:
    return self._model_name

  @property
  def base_url(self) -> str:
    return self._base_url

  def build_request(self, state: Any, questions: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON body that will be POSTed (only Decisions API fields are sent)."""
    request: dict[str, Any] = {
        "model": self._model_name,
        "state": state,
        "questions": dict(questions),
    }
    if self._model_options.get("provider") is not None:
      request["provider"] = self._model_options["provider"]
    return request

  def _post(self, request: Mapping[str, Any]) -> dict[str, Any]:
    body = _post_json(
        self._base_url, request, self._headers,
        self._api_options.get("timeout", DEFAULT_TIMEOUT_SECS),
        label="Decisions API", model_name=self._model_name, ok_key="answers",
    )
    if not isinstance(body.get("answers"), dict):
      raise RuntimeError(f"Decisions API response has no answers: {str(body)[:500]}")
    return body

  def decide_once(self, state: Any,
                  questions: Mapping[str, Any]) -> model_generation.GenerateReturn:
    """One request without retry; ``main_response`` is the first question's choice."""
    request = self.build_request(state, questions)
    start = time.perf_counter()
    body = self._post(request)
    elapsed = time.perf_counter() - start
    first = next(iter(request["questions"]), None)
    choice = (body["answers"].get(first) or {}).get("choice")
    main_response = "" if choice is None else str(choice)
    usage = body.get("usage") or {}
    logging.info("Decisions API served %s via provider %s (usage=%s)",
                 self._model_name, body.get("provider"), usage)
    in_tok, out_tok = usage.get("input_tokens"), usage.get("output_tokens")
    total = (in_tok or 0) + (out_tok or 0) if usage else None
    return model_generation.GenerateReturn(
        main_response=main_response,
        main_response_and_thoughts=main_response,
        request_for_logging=request,
        response_for_logging=body,
        generation_tokens=out_tok,
        prompt_tokens=in_tok,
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
