"""What a decision model is told: the ``state`` and ``questions`` of one request.

Decision models (``decision_model``) answer typed questions about a state with
a probability per option instead of generating text. One Truco decision is one
``choice`` question whose options are exactly the legal actions, in engine
order, so the reply is always one of them.

* ``state`` is a list of two texts. The first is the situation: the same
  rendered observation, decision paragraph and legal list an LLM sees
  (``prompts.SITUATION_BY_DECISION_TYPE``), without the answer-format footer,
  which asks for prose. The second is the full rules (``RULES_FOR_MODELS``).
  The situation comes first because some providers truncate a long state; the
  rules text is then what is lost, never the game state.
* The question asks for the action that maximizes the seat's team's chance of
  winning the match. Each option's description restates its consequence with
  the same wording as the LLM prompt clauses.
* No talk: a decision model cannot speak, so its seats never add table talk.

Everything here is built from ``TrucoMatch.observation(seat)`` and the legal
list only. :func:`prompt_text` joins it for the transcript and the isolation
check, with the rules entry replaced by a placeholder: the rules are a fixed
text, identical for every seat (like the LLM system instruction, which is not
grepped either), and they name example cards such as 4♣, which the hidden-card
grep would otherwise flag on every request.
This module defines the decision-model track of the benchmark: changing it is
a new benchmark version for decision models (not for LLM results).
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from runner import prompts as truco_prompts
from runner import render
from runner.rules_text import RULES_FOR_MODELS
from truco.match import (
    HAND_MAO_DE_FERRO,
    PHASE_MAO_DE_ONZE,
    RAISE_NAMES,
    RAISE_VALUE_BY_NAME,
)

QUESTION_NAME = "action"
RULES_STATE = "Rules of Truco Paulista (the only rules in force):\n" + RULES_FOR_MODELS
RULES_PLACEHOLDER = "<rules: decision_prompts.RULES_STATE>"
INSTRUCTIONS = ("You control seat {seat} (Team {team}) in a game of Truco Paulista. "
                "Which legal action should you take now to maximize Team {team}'s chance "
                "of winning the match?")


def build_state(observation: dict[str, Any], legal_actions: Sequence[str]) -> list[str]:
  """The request ``state``: the situation text, then the rules."""
  readable = render.render_observation(observation)
  decision_type = truco_prompts.decision_type_for(observation)
  template = truco_prompts.SITUATION_BY_DECISION_TYPE[decision_type]
  subs = truco_prompts.prompt_substitutions(observation, legal_actions, readable)
  return [template.format(**subs), RULES_STATE]


def describe_action(observation: dict[str, Any], action: str) -> str | None:
  """A one-line description of ``action``'s consequence (``None`` if unknown)."""
  call = observation.get("pending_call")
  if action.startswith("PLAY "):
    target = action[5:]
    if observation["hand_type"] == HAND_MAO_DE_FERRO:
      return f"Play the face-down card at position {target} (it is revealed when played)."
    return f"Play {target} from your hand."
  if action in RAISE_NAMES:
    return f"Call {action}: raise the stake to {RAISE_VALUE_BY_NAME[action]}."
  if action == "FOLD":
    return (f"Fold: the hand ends now and the opponents score the current stake "
            f"({observation['stake']}).")
  if action == "ACCEPT" and call:
    return (f"Accept {call['name']}: the stake becomes {call['value']} and your team gains "
            "the right to raise.")
  if action == "DECLINE" and call:
    return (f"Decline: the hand ends now and Team {call['calling_team']} scores "
            f"{call['pre_call_stake']}.")
  if action == "RAISE" and call:
    step = RAISE_NAMES.index(call["name"]) + 1
    if step < len(RAISE_NAMES):
      name = RAISE_NAMES[step]
      return (f"Accept {call['name']} and immediately call {name} "
              f"(raise the stake to {RAISE_VALUE_BY_NAME[name]}).")
    return f"Accept {call['name']} and immediately raise to the next step."
  if action == "MAO_PLAY" and observation["phase"] == PHASE_MAO_DE_ONZE:
    return ("Play this hand for a fixed stake of 3 with no raises allowed "
            "(folding stays allowed).")
  if action == "MAO_FORFEIT" and observation["phase"] == PHASE_MAO_DE_ONZE:
    return "Forfeit: the opponents score 1 point and the next hand is dealt."
  return None


def build_questions(observation: dict[str, Any],
                    legal_actions: Sequence[str]) -> dict[str, dict[str, Any]]:
  """The request ``questions``: one ``choice`` over the legal actions."""
  return {
      QUESTION_NAME: {
          "type": "choice",
          "instructions": INSTRUCTIONS.format(seat=observation["seat"],
                                              team=observation["team"]),
          "criteria": {a: describe_action(observation, a) for a in legal_actions},
      },
  }


def prompt_text(state: Sequence[str], questions: dict[str, dict[str, Any]]) -> str:
  """Everything a request sends, as one text (logged and grepped for hidden cards).

  The fixed rules entry appears as :data:`RULES_PLACEHOLDER`; every other part is verbatim.
  """
  parts = [RULES_PLACEHOLDER if part == RULES_STATE else part for part in state]
  for name, question in questions.items():
    parts.append(f"Question {name} ({question['type']}): {question['instructions']}")
    parts.append(json.dumps(question.get("criteria"), ensure_ascii=False, indent=2))
  return "\n\n".join(parts)
