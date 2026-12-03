"""Seat agents: LLM-backed (via the sampler), decision-model-backed, random bot, and scripted."""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping, Protocol, Sequence

from game_arena.harness import model_generation, samplers

from runner import decision_prompts, render
from runner.sampler import TrucoSampler


@dataclasses.dataclass(frozen=True, kw_only=True)
class Decision:
  action: str
  talk: str | None = None
  source: str = "model"  # "model" | "fallback" | "random_bot" | "heuristic_bot" | "scripted"
  prompts: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  generate_returns: list[model_generation.GenerateReturn] = dataclasses.field(default_factory=list)
  illegal: list[dict[str, Any]] = dataclasses.field(default_factory=list)
  extracted_action: str | None = None


class Agent(Protocol):
  name: str

  def decide(
      self,
      observation: dict[str, Any],
      legal_actions: Sequence[str],
      fallback_fn: Callable[[], str],
  ) -> Decision:
    ...


class RandomBotAgent:
  """Plays a uniformly random legal action from the engine's fallback stream."""

  name = "random"

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    return Decision(action=fallback_fn(), source="random_bot")


class ScriptedAgent:
  """Returns canned model responses (for tests); falls back to a policy fn."""

  name = "scripted"

  def __init__(self, responses: Sequence[str]):
    self._responses = list(responses)

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    action = self._responses.pop(0) if self._responses else fallback_fn()
    return Decision(action=action, source="scripted")


class LLMAgent:
  """One seat driven by a harness ``Model`` through ``TrucoSampler``."""

  def __init__(self, model: model_generation.Model, name: str, *, max_reprompts: int = 1):
    self.name = name
    self._sampler = TrucoSampler(model, max_reprompts=max_reprompts)

  @property
  def system_instruction(self) -> str:
    return self._sampler.system_instruction

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    readable = render.render_observation(observation)
    out: samplers.SamplerOutput = self._sampler.sample_action_with_state_input(
        observation=observation, legal_actions=legal_actions,
        readable_state_str=readable, fallback_fn=fallback_fn,
    )
    aux = out.auxiliary_outputs
    return Decision(
        action=out.action,
        talk=aux["talk"],
        source="fallback" if aux["fallback"] else "model",
        prompts=aux["attempts"],
        generate_returns=list(out.generate_returns),
        illegal=aux["illegal"],
        extracted_action=out.extracted_action,
    )


class DecisionModelLike(Protocol):
  """What ``DecisionAgent`` needs from ``decision_model.DecisionModel``."""

  def decide(self, state: Any,
             questions: Mapping[str, Any]) -> model_generation.GenerateReturn:
    ...


class DecisionAgent:
  """One seat driven by a decision model: one ``choice`` question over the legal actions.

  The action is the model's top option (its ``choice``, not a sample). The
  illegal-action policy is the sampler's: a reply that is not exactly one legal
  action is recorded and the identical request is asked again, up to
  ``max_reprompts`` times, then a random legal action is drawn from the
  fallback stream. There is no rethink text, since the options are already the
  legal list. A decision model never talks.
  """

  def __init__(self, model: DecisionModelLike, name: str, *, max_reprompts: int = 1):
    self.name = name
    self._model = model
    self._max_reprompts = max_reprompts

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    legal = list(legal_actions)
    state = decision_prompts.build_state(observation, legal)
    questions = decision_prompts.build_questions(observation, legal)
    text = decision_prompts.prompt_text(state, questions)
    attempts: list[dict[str, Any]] = []
    generate_returns: list[model_generation.GenerateReturn] = []
    illegal: list[dict[str, Any]] = []
    chosen: str | None = None
    for attempt in range(self._max_reprompts + 1):
      generate_return = self._model.decide(state, questions)
      generate_returns.append(generate_return)
      reply = generate_return.main_response or ""
      matched = reply if reply in legal else None
      attempts.append({
          "attempt": attempt, "prompt_text": text, "extracted_action": reply or None,
          "matched_action": matched, "quoted_generation": None,
      })
      if matched is not None:
        chosen = matched
        break
      illegal.append({
          "attempt": attempt, "raw_response": reply, "extracted_action": reply or None,
          "legal_actions": legal, "prompt_text": text,
      })
    fallback = chosen is None
    if fallback:
      chosen = fallback_fn()
      assert chosen in legal
    return Decision(
        action=chosen,
        source="fallback" if fallback else "model",
        prompts=attempts,
        generate_returns=generate_returns,
        illegal=illegal,
        extracted_action=attempts[-1]["extracted_action"],
    )
