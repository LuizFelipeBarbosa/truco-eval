"""Shared test helpers and fake models for truco-eval tests."""

from __future__ import annotations

import random
import re

from game_arena.harness import model_generation

import truco
from truco import Deal, TrucoMatch

_LEGAL_BLOCK = re.compile(r"The legal actions are exactly:\n((?:- .+\n?)+)")


def deal(*hands: str, vira: str) -> Deal:
  """Build a Deal from strings like "3♠ 2♦ K♣" (one per seat)."""
  return Deal(hands=tuple(tuple(h.split()) for h in hands), vira=vira)


def play_random_match(seed: int, num_players: int = 4, bot_seed: int | None = None,
                      **kwargs) -> TrucoMatch:
  """Play a full match with a uniformly random bot; returns the finished match."""
  m = TrucoMatch(seed, num_players, **kwargs)
  rng = random.Random(seed if bot_seed is None else bot_seed)
  while not m.is_terminal():
    s = m.current_actor()
    m.apply_action(s, rng.choice(m.legal_actions(s)))
  return m


def act(m: TrucoMatch, *actions: str, talk: str | None = None) -> None:
  """Apply actions in order for whichever seat is to act."""
  for a in actions:
    m.apply_action(m.current_actor(), a, talk=talk)


def legal_from_prompt(prompt: str) -> list[str]:
  m = list(_LEGAL_BLOCK.finditer(prompt))
  assert m, "prompt must show the legal list"
  return [line[2:].strip() for line in m[-1].group(1).strip().split("\n")]


class FakeModel:
  """Picks a random legal action from the prompt; sometimes answers illegally."""

  def __init__(self, seed: int = 0, illegal_prob: float = 0.0, talk_prob: float = 0.3,
               responses: list[str] | None = None):
    self._rng = random.Random(seed)
    self._illegal_prob = illegal_prob
    self._talk_prob = talk_prob
    self._responses = list(responses or [])
    self.calls: list[model_generation.ModelTextInput] = []
    self._model_name = "fake/model"

  @property
  def model_name(self):
    return self._model_name

  def generate_with_text_input(self, model_input):
    self.calls.append(model_input)
    if self._responses:
      text = self._responses.pop(0)
    else:
      legal = legal_from_prompt(model_input.prompt_text)
      if self._rng.random() < self._illegal_prob:
        held = {a[5:] for a in legal if a.startswith("PLAY ")}
        card = self._rng.choice([c for c in truco.make_deck() if c not in held])
        text = f"I think I'll play the {card}, they surely hold 3♣ and 2♥.\nFinal Answer: PLAY {card}"
      else:
        talk = ("Talk: watch out, I'm strong!\n" if self._rng.random() < self._talk_prob else "")
        text = f"Let me think.\n{talk}Final Answer: {self._rng.choice(legal)}"
    return model_generation.GenerateReturn(
        main_response=text, main_response_and_thoughts=text,
        request_for_logging={"model": self._model_name},
        response_for_logging={"provider": "Fake", "usage": {"cost": 0.001}},
        prompt_tokens=100, generation_tokens=20, total_tokens=120, reasoning_tokens=0,
        duration_success_only_secs=0.0,
    )


class FakeDecisionModel:
  """Answers a decision request with a random option; sometimes with a non-option."""

  def __init__(self, seed: int = 0, illegal_prob: float = 0.0, choices: list[str] | None = None):
    self._rng = random.Random(seed)
    self._illegal_prob = illegal_prob
    self._choices = list(choices or [])
    self.calls: list[tuple[object, dict]] = []

  def decide(self, state, questions):
    self.calls.append((state, questions))
    name, question = next(iter(questions.items()))
    options = list(question["criteria"])
    if self._choices:
      choice = self._choices.pop(0)
    elif self._rng.random() < self._illegal_prob:
      choice = "DOZE PLEASE"
    else:
      choice = self._rng.choice(options)
    probabilities = {o: (0.7 if o == choice else 0.3 / max(1, len(options) - 1)) for o in options}
    response = {
        "model": "fake/decider", "provider": "Fake",
        "answers": {name: {"type": "choice", "choice": choice, "confidence": 0.7,
                           "probabilities": probabilities}},
        "usage": {"input_tokens": 400, "output_tokens": 0, "cost": 0.00001},
    }
    return model_generation.GenerateReturn(
        main_response=choice, main_response_and_thoughts=choice,
        request_for_logging={"model": "fake/decider", "state": state, "questions": questions},
        response_for_logging=response, prompt_tokens=400, generation_tokens=0, total_tokens=400,
        duration_success_only_secs=0.0,
    )
