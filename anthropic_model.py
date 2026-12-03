"""Anthropic Messages API model class for the Game Arena harness (Claude models).

Calls Claude directly with the user's ``ANTHROPIC_API_KEY`` through the official
``anthropic`` SDK, so Opus, Sonnet and Haiku run on Anthropic credits rather
than OpenRouter's. Differences from ``openrouter_model``:

* The system instruction is one text block marked ``cache_control``: it is the
  same ~10 KB rules text on every request of a run, so after the first request
  it is billed as a cache read. Caching changes the price, never the output.
* Thinking is left adaptive (it cannot be turned off on the 5.5 models) with
  ``display: "summarized"``, so the reasoning summary is logged in
  ``main_response_and_thoughts`` wrapped in ``<think>`` tags.
  ``model_options["reasoning"] = {"effort": "low"|...|"max"}`` maps to
  ``output_config.effort``; unset means the model's default (``medium`` on Opus
  5.5 and Haiku 5.5, ``high`` on Sonnet 5.5), which is recorded per run.
* No sampling options are sent: the Messages API rejects ``temperature``,
  ``top_p`` and ``top_k`` on every model.
* No refusal fallback is requested. A fallback would let a different model
  answer for the seat; a refused request instead yields an empty reply, which
  the sampler re-prompts and then replaces with the random fallback, like any
  other illegal reply. ``stop_reason`` is logged in the response.
* The API reports tokens, not dollars, so ``usage.cost`` is computed from
  :data:`PRICES_USD_PER_MTOK` (input, output, 5-minute cache write, cache read).
  A model missing from the table gets no cost (shown as n/a), never a guess.
* The SDK's own retries are disabled (``max_retries=0``) so that the harness
  retry decorator is the only retry loop. A 4xx other than 408/429 raises
  ``DoNotRetryError``; 429, 5xx and 529 (overloaded) are retried.

The token default, retry codes and reasoning handling live in ``model_common``.
"""

from __future__ import annotations

import base64
import os
from typing import Any, Mapping, Sequence

from absl import logging
from game_arena.harness import model_generation, model_generation_http

import model_common

PROVIDER = "anthropic"
DEFAULT_TIMEOUT_SECS = 600
# USD per million tokens on the Claude API (prompts up to 100K tokens; ours are ~5K):
# (input, output, cache write with 5-minute TTL = 1.25x input, cache read).
PRICES_USD_PER_MTOK: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


def usage_cost_usd(model_name: str, usage: Mapping[str, Any]) -> float | None:
  """The cost of one response from its ``usage``, or ``None`` for an unpriced model."""
  prices = PRICES_USD_PER_MTOK.get(model_name)
  if prices is None:
    return None
  input_price, output_price, write_price, read_price = prices
  return (
      (usage.get("input_tokens") or 0) * input_price
      + (usage.get("output_tokens") or 0) * output_price
      + (usage.get("cache_creation_input_tokens") or 0) * write_price
      + (usage.get("cache_read_input_tokens") or 0) * read_price
  ) / 1e6


def _anthropic_content(content: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
  """Convert harness (OpenAI-shaped) content parts to Anthropic content blocks."""
  blocks: list[dict[str, Any]] = []
  for part in content:
    if part.get("type") == "text":
      blocks.append({"type": "text", "text": part["text"]})
    elif part.get("type") == "image_url":
      url = part["image_url"]["url"]
      header, _, data = url.partition(",")
      if not header.startswith("data:") or ";base64" not in header:
        raise ValueError("Only base64 data-URL images are supported")
      base64.b64decode(data, validate=True)
      media_type = header[len("data:"):].split(";", 1)[0]
      blocks.append({"type": "image",
                     "source": {"type": "base64", "media_type": media_type, "data": data}})
    else:
      raise ValueError(f"Unsupported content part {part.get('type')!r}")
  return blocks


class AnthropicModel(model_generation.MultimodalModel):
  """A Claude model called directly through the Anthropic Messages API."""

  def __init__(
      self,
      model_name: str,
      *,
      model_options: Mapping[str, Any] | None = None,
      api_options: Mapping[str, Any] | None = None,
      api_key: str | None = None,
      base_url: str | None = None,
  ):
    super().__init__(model_name, model_options=model_options, api_options=api_options)
    if self._model_options is None:
      self._model_options = {}
    if self._api_options is None:
      self._api_options = {}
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

  def build_request(
      self,
      content: Sequence[Mapping[str, Any]],
      system_instruction: str | None = None,
  ) -> dict[str, Any]:
    """The keyword arguments of ``messages.create`` (exposed for logging and tests)."""
    request: dict[str, Any] = {
        "model": self._model_name,
        "max_tokens": model_common.max_tokens(self._model_options),
        "messages": [{"role": "user", "content": _anthropic_content(content)}],
        "thinking": {"type": "adaptive", "display": "summarized"},
    }
    if system_instruction is not None:
      request["system"] = [{"type": "text", "text": system_instruction,
                            "cache_control": {"type": "ephemeral"}}]
    effort = (self._model_options.get("reasoning") or {}).get("effort")
    if effort:
      request["output_config"] = {"effort": effort}
    return request

  def _create(self, request: Mapping[str, Any]) -> Any:
    anthropic = self._anthropic
    try:
      return self._client.messages.create(**request)
    except anthropic.APIStatusError as e:
      if model_common.is_non_retryable_status(e.status_code):
        raise model_generation.DoNotRetryError(
            f"Anthropic returned HTTP {e.status_code} for model {self._model_name}",
            info=str(e)[:2000],
        ) from e
      raise RuntimeError(
          f"Anthropic returned HTTP {e.status_code} for model {self._model_name}: "
          f"{str(e)[:500]}"
      ) from e
    except anthropic.APIConnectionError as e:  # includes timeouts: transient, retried
      raise RuntimeError(f"Anthropic request failed: {e}") from e

  def _generate(
      self,
      content: Sequence[Mapping[str, Any]],
      system_instruction: str | None = None,
  ) -> model_generation.GenerateReturn:
    request = self.build_request(content, system_instruction)
    message = self._create(request)

    texts, thoughts = [], []
    for block in message.content:
      if block.type == "text":
        texts.append(block.text)
      elif block.type == "thinking" and block.thinking:
        thoughts.append(block.thinking)
    if message.stop_reason not in ("end_turn", "stop_sequence"):
      logging.warning("Anthropic %s stopped with %s", self._model_name, message.stop_reason)
    main_response, main_response_and_thoughts = model_common.split_thoughts(
        "".join(texts), "\n".join(thoughts) or None)

    usage = message.usage.model_dump() if message.usage else {}
    usage["cost"] = usage_cost_usd(self._model_name, usage)
    response = message.model_dump(mode="json")
    response["provider"] = PROVIDER
    response["usage"] = usage
    prompt_tokens = sum(usage.get(k) or 0 for k in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    output_tokens = usage.get("output_tokens")
    details = usage.get("output_tokens_details") or {}
    logging.info("Anthropic served %s (usage=%s)", self._model_name, usage)
    return model_generation.GenerateReturn(
        main_response=main_response,
        main_response_and_thoughts=main_response_and_thoughts,
        request_for_logging=request,
        response_for_logging=response,
        generation_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        reasoning_tokens=details.get("thinking_tokens"),
        total_tokens=prompt_tokens + (output_tokens or 0),
    )

  def generate_text_once(
      self, prompt_text: str, system_instruction: str | None = None
  ) -> model_generation.GenerateReturn:
    """One request without the harness retry that wraps ``generate_with_text_input``."""
    return self._generate(model_common.text_content(prompt_text), system_instruction)

  def generate_with_text_input(
      self, model_input: model_generation.ModelTextInput
  ) -> model_generation.GenerateReturn:
    return self.generate_text_once(model_input.prompt_text, model_input.system_instruction)

  def generate_with_image_text_input(
      self, model_input: model_generation.ModelImageTextInput
  ) -> model_generation.GenerateReturn:
    content = model_generation_http._create_image_text_content(model_input)  # pylint: disable=protected-access
    return self._generate(content, model_input.system_instruction)
