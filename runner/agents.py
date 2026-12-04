"""Seat decision logic: action parsing, illegal-action sampler, bots, and model agents.

Combines:
* Soft action parsing and table-talk extraction (``extract_talk``, ``normalize``,
  ``soft_match``, ``TrucoRuleParser``, ``TrucoSoftParser``, ``aliases_for``).
* ``TrucoSampler``: 1 re-prompt with the previous reply quoted, then random legal
  action from the engine's seed-derived fallback stream.
* ``HeuristicBotAgent``: deterministic fixed-threshold baseline (rating anchor).
* ``RandomBotAgent``, ``ScriptedAgent``, ``LLMAgent``, ``DecisionAgent``.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Callable, Mapping, Protocol, Sequence

from game_arena.harness import model_generation, parsers, prompt_generation, samplers

from runner import prompts as truco_prompts
import truco

GAME_SHORT_NAME = "truco"

# ------------------------------------------------------------------ parsers

_FINAL_ANSWER_RE = re.compile(r"final\s*answer\s*[:\-–]?", re.IGNORECASE)
_TALK_RE = re.compile(r"^[\s>*_#\-]*talk[ \t*_]*:[ \t*_]*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
_SUIT_WORDS = {
    "CLUBS": "♣", "CLUB": "♣", "PAUS": "♣",
    "HEARTS": "♥", "HEART": "♥", "COPAS": "♥",
    "SPADES": "♠", "SPADE": "♠", "ESPADAS": "♠",
    "DIAMONDS": "♦", "DIAMOND": "♦", "OUROS": "♦",
}
_SUIT_LETTERS = {"C": "♣", "H": "♥", "S": "♠", "D": "♦"}
_CARD_RE = re.compile(r"^([4567QJKA23])([♣♥♠♦CHSD])$")
_CARD_WORD_RE = re.compile(
    rf"^([4567QJKA23])(?:OF|DE)?({'|'.join(re.escape(w) for w in _SUIT_WORDS)})$"
)
_STRIP_RE = re.compile(r"[^A-Z0-9♣♥♠♦_]")


def extract_talk(response: str) -> str | None:
  """Last ``Talk:`` line of a response, or None if absent/empty/'none'."""
  matches = _TALK_RE.findall(response or "")
  if not matches:
    return None
  text = matches[-1].strip(" \t\"'*_")
  return None if not text or text.lower() in ("none", "-", "(none)", "n/a", "no talk", "nothing") else text


class TrucoRuleParser(parsers.TextParser):
  """Extracts the action from the last ``Final Answer:`` line."""

  def __init__(self):
    self._rule_parser = parsers.RuleBasedMoveParser(action_tag="Final Answer:", additional_tags=())

  def parse(self, parser_input: parsers.TextParserInput) -> str | None:
    text = parser_input.text or ""
    matches = list(_FINAL_ANSWER_RE.finditer(text))
    if not matches:
      return None
    segment = text[matches[-1].end():].split("\n", 1)[0]
    return self._rule_parser.parse(parsers.TextParserInput(text="Final Answer:" + segment))


def normalize(text: str) -> str:
  t = (text or "").upper()
  for word, sym in _SUIT_WORDS.items():
    t = re.sub(rf"\b{word}\b", sym, t)
  t = re.sub(r"\bOF\b", "", t)
  return _STRIP_RE.sub("", t)


def _canonical_card(token: str) -> str | None:
  if m := _CARD_RE.match(token):
    return m.group(1) + _SUIT_LETTERS.get(m.group(2), m.group(2))
  if m := _CARD_WORD_RE.match(token):
    return m.group(1) + _SUIT_WORDS[m.group(2)]
  return None


def soft_match(text: str, legal_actions: Sequence[str],
               aliases: Mapping[str, str] | None = None) -> str | None:
  """Map free-form ``text`` to exactly one legal action, else None."""
  norm = normalize(text) if text else ""
  if not norm:
    return None
  by_norm = {normalize(a): a for a in legal_actions}
  if norm in by_norm:
    return by_norm[norm]
  if aliases:
    for alias, target in aliases.items():
      if norm == normalize(alias) and target in legal_actions:
        return target
  body = re.sub(r"^(THE|CARD|MY)+", "", norm[4:] if norm.startswith("PLAY") else norm)
  plays = [a for a in legal_actions if a.startswith("PLAY ")]
  if (card := _canonical_card(body)) is not None:
    return f"PLAY {card}" if f"PLAY {card}" in legal_actions else None
  if body in truco.RANKS:
    candidates = [a for a in plays if truco.is_card(a[5:]) and truco.rank(a[5:]) == body]
    if len(candidates) == 1:
      return candidates[0]
  pos = re.sub(r"^(POSITION|POS|SLOT)", "", body)
  if pos in ("1", "2", "3") and f"PLAY {pos}" in legal_actions:
    return f"PLAY {pos}"
  contains = [a for n, a in by_norm.items() if n and n in norm]
  return contains[0] if len(contains) == 1 else None


class TrucoSoftParser(parsers.SoftMoveParser):
  """Harness ``SoftMoveParser`` specialised for Truco action strings."""

  def __init__(self, aliases: Mapping[str, str] | None = None):
    self._aliases = dict(aliases or {})

  def _parse_selected_action(self, parser_input: parsers.TextParserInput) -> str | None:
    assert parser_input.legal_moves is not None
    return soft_match(parser_input.text, parser_input.legal_moves, self._aliases)


def aliases_for(observation: dict[str, Any], legal_actions: Sequence[str]) -> dict[str, str]:
  """Context-dependent aliases that map to exactly one legal action."""
  aliases: dict[str, str] = {
      "RUN": "FOLD", "CORRER": "FOLD", "CORRO": "FOLD", "FUGIR": "FOLD", "GIVE UP": "FOLD",
      "ACEITO": "ACCEPT", "ACEITAR": "ACCEPT", "YES": "ACCEPT", "OK": "ACCEPT",
      "NO": "DECLINE", "NAO": "DECLINE", "NÃO": "DECLINE", "REJECT": "DECLINE", "REFUSE": "DECLINE",
      "PLAY": "MAO_PLAY", "JOGAR": "MAO_PLAY", "MAO PLAY": "MAO_PLAY", "MAOPLAY": "MAO_PLAY",
      "FORFEIT": "MAO_FORFEIT", "MAO FORFEIT": "MAO_FORFEIT", "MAOFORFEIT": "MAO_FORFEIT",
  }
  call = observation.get("pending_call")
  if call and "RAISE" in legal_actions:
    if next_name := truco.RAISE_NAME_BY_VALUE.get(truco.next_stake(int(call["value"]))):
      aliases[next_name] = "RAISE"
      aliases["RAISE BACK"] = "RAISE"
  return aliases


# ------------------------------------------------------------------ sampler

@dataclasses.dataclass(frozen=True, kw_only=True)
class IllegalActionRecord:
  attempt: int
  raw_response: str
  extracted_action: str | None
  legal_actions: list[str]
  prompt_text: str


class TrucoSampler(samplers.Sampler):
  """Samples one legal Truco action: 1 re-prompt on illegal reply, then seeded fallback."""

  def __init__(
      self,
      model: model_generation.Model,
      *,
      max_reprompts: int = 1,
      prompt_generator: prompt_generation.PromptGeneratorText | None = None,
      system_instruction: str = truco_prompts.SYSTEM_INSTRUCTION,
      rethink_template: str = truco_prompts.RETHINK,
  ):
    super().__init__(model)
    self._max_reprompts = max_reprompts
    self._prompt_generator = prompt_generator or prompt_generation.PromptGeneratorText()
    self._system_instruction = system_instruction
    self._rethink_template = rethink_template
    self._rule_parser = TrucoRuleParser()

  @property
  def system_instruction(self) -> str:
    return self._system_instruction

  def build_prompt(self, *, observation: dict[str, Any], legal_actions: Sequence[str],
                   readable_state_str: str, rethink_prompt: str = "") -> model_generation.ModelTextInput:
    template = truco_prompts.TEMPLATE_BY_DECISION_TYPE[truco_prompts.decision_type_for(observation)]
    subs = truco_prompts.prompt_substitutions(observation, legal_actions, readable_state_str)
    model_input = self._prompt_generator.generate_prompt_with_text_only(
        template, GAME_SHORT_NAME, rethink_prompt=rethink_prompt, **subs)
    return dataclasses.replace(model_input, system_instruction=self._system_instruction)

  def sample_action_with_text_input(
      self, model_input: model_generation.ModelTextInput
  ) -> samplers.SamplerOutput:
    raise NotImplementedError("Use sample_action_with_state_input for Truco.")

  def sample_action_with_state_input(
      self, *, observation: dict[str, Any], legal_actions: Sequence[str],
      readable_state_str: str, fallback_fn: Callable[[], str],
  ) -> samplers.SamplerOutput:
    legal = list(legal_actions)
    legality_parser = parsers.ChainedMoveParser([TrucoSoftParser(aliases_for(observation, legal))])
    generate_returns: list[model_generation.GenerateReturn] = []
    attempts: list[dict[str, Any]] = []
    illegal: list[IllegalActionRecord] = []
    rethink_prompt, quoted_generation = "", None
    matched = extracted = talk = None

    for attempt in range(self._max_reprompts + 1):
      model_input = self.build_prompt(
          observation=observation, legal_actions=legal,
          readable_state_str=readable_state_str, rethink_prompt=rethink_prompt)
      gr = self._model.generate_with_text_input(model_input)
      generate_returns.append(gr)
      raw = gr.main_response or ""
      if not raw.strip() and gr.main_response_and_thoughts:
        raw = gr.main_response_and_thoughts
      extracted = self._rule_parser.parse(parsers.TextParserInput(text=raw))
      matched = legality_parser.parse(parsers.TextParserInput(
          text="" if extracted is None else extracted, state_str=readable_state_str,
          legal_moves=legal, player_number=int(observation["seat"])))
      attempts.append({
          "attempt": attempt, "prompt_text": model_input.prompt_text,
          "extracted_action": extracted, "matched_action": matched,
          "quoted_generation": quoted_generation,
      })
      if matched is not None:
        talk = extract_talk(raw)
        break
      illegal.append(IllegalActionRecord(
          attempt=attempt, raw_response=raw, extracted_action=extracted,
          legal_actions=legal, prompt_text=model_input.prompt_text))
      quoted_generation = raw.strip()[-4000:]
      rethink_prompt = self._rethink_template.format(
          generation=quoted_generation,
          legal_actions=truco_prompts.format_legal_actions(legal))

    if matched is not None:
      action, move_type, fallback = matched, samplers.MoveType.LEGAL, False
    else:
      action, move_type, fallback, talk = fallback_fn(), samplers.MoveType.ILLEGAL, True, None
      assert action in legal
    return samplers.SamplerOutput(
        action=action, extracted_action=extracted, matched_action=matched,
        generate_returns=generate_returns, move_type=move_type,
        auxiliary_outputs={
            "attempts": attempts, "illegal": [dataclasses.asdict(r) for r in illegal],
            "fallback": fallback, "talk": talk,
        },
    )


# ------------------------------------------------------------------ agents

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

  def decide(self, observation: dict[str, Any], legal_actions: Sequence[str],
             fallback_fn: Callable[[], str]) -> Decision:
    ...


class RandomBotAgent:
  """Plays a uniformly random legal action from the engine's fallback stream."""

  name = "random"

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    return Decision(action=fallback_fn(), source="random_bot")


class ScriptedAgent:
  """Returns canned actions (for tests); falls back to ``fallback_fn`` when exhausted."""

  name = "scripted"

  def __init__(self, responses: Sequence[str]):
    self._responses = list(responses)

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    return Decision(action=self._responses.pop(0) if self._responses else fallback_fn(),
                    source="scripted")


class LLMAgent:
  """One seat driven by a harness ``Model`` through ``TrucoSampler``."""

  def __init__(self, model: model_generation.Model, name: str, *, max_reprompts: int = 1):
    self.name = name
    self._sampler = TrucoSampler(model, max_reprompts=max_reprompts)

  @property
  def model(self) -> model_generation.Model:
    return self._sampler._model  # pylint: disable=protected-access

  @property
  def system_instruction(self) -> str:
    return self._sampler.system_instruction

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    out = self._sampler.sample_action_with_state_input(
        observation=observation, legal_actions=legal_actions,
        readable_state_str=truco_prompts.render_observation(observation), fallback_fn=fallback_fn)
    aux = out.auxiliary_outputs
    return Decision(
        action=out.action, talk=aux["talk"],
        source="fallback" if aux["fallback"] else "model",
        prompts=aux["attempts"], generate_returns=list(out.generate_returns),
        illegal=aux["illegal"], extracted_action=out.extracted_action,
    )


class DecisionModelLike(Protocol):
  def decide(self, state: Any, questions: Mapping[str, Any]) -> model_generation.GenerateReturn:
    ...


class DecisionAgent:
  """One seat driven by a decision model: one ``choice`` question over the legal actions."""

  def __init__(self, model: DecisionModelLike, name: str, *, max_reprompts: int = 1):
    self.name = name
    self._model = model
    self._max_reprompts = max_reprompts

  @property
  def model(self) -> DecisionModelLike:
    return self._model

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    legal = list(legal_actions)
    state = truco_prompts.build_decision_state(observation, legal)
    questions = truco_prompts.build_decision_questions(observation, legal)
    text = truco_prompts.decision_prompt_text(state, questions)
    attempts, generate_returns, illegal = [], [], []
    chosen: str | None = None
    for attempt in range(self._max_reprompts + 1):
      gr = self._model.decide(state, questions)
      generate_returns.append(gr)
      reply = gr.main_response or ""
      matched = reply if reply in legal else None
      attempts.append({"attempt": attempt, "prompt_text": text, "extracted_action": reply or None,
                       "matched_action": matched, "quoted_generation": None})
      if matched is not None:
        chosen = matched
        break
      illegal.append({"attempt": attempt, "raw_response": reply, "extracted_action": reply or None,
                      "legal_actions": legal, "prompt_text": text})
    fallback = chosen is None
    if fallback:
      chosen = fallback_fn()
      assert chosen in legal
    return Decision(
        action=chosen, source="fallback" if fallback else "model", prompts=attempts,
        generate_returns=generate_returns, illegal=illegal,
        extracted_action=attempts[-1]["extracted_action"],
    )


# ----------------------------------------------------------- heuristic baseline

# Fixed thresholds (versioned rating anchor):
#   v(c): manilha=3, 3=2, 2=1.5, A=1, K=0.5, else 0.
#   hand_score = sum(v(c)) + 2*(tricks won) - 2*(tricks lost).
#   MAO_DE_ONZE: MAO_PLAY iff sum(v(team_cards)) >= 2.0 * len(team_cards) / 3.
#   RAISE_RESPONSE(V, P): ACCEPT if opp + P >= target; T = 2.5 + 0.5*steps(V);
#     RAISE if >= T+2.5, ACCEPT if >= T, else DECLINE.
#   PLAY: call legal raise R if score >= 4.0 + steps(val(R)); never FOLD voluntarily;
#     follow lowest winning card (or lowest if partner winning, else tie if won trick 1);
#     lead middle card trick 1 (3 cards), else strongest. Blind: lowest position.
_RANK_VALUE = {"3": 2.0, "2": 1.5, "A": 1.0, "K": 0.5}
_STEPS = {3: 0, 6: 1, 9: 2, 12: 3}


def _card_value(card: str, manilha_rank: str) -> float:
  r = truco.rank(card)
  return 3.0 if r == manilha_rank else _RANK_VALUE.get(r, 0.0)


def _hand_score(obs: dict[str, Any]) -> float:
  won = sum(1 for r in obs["trick_results"] if r["winner_team"] == obs["team"])
  lost = sum(1 for r in obs["trick_results"]
             if r["winner_team"] is not None and r["winner_team"] != obs["team"])
  return sum(_card_value(c, obs["manilha_rank"]) for c in obs["hand"]) + 2 * won - 2 * lost


class HeuristicBotAgent:
  """Deterministic fixed-threshold rule-based baseline bot."""

  name = "heuristic"

  def decide(self, observation, legal_actions, fallback_fn) -> Decision:
    action = self._choose(observation, list(legal_actions))
    assert action in legal_actions, (action, legal_actions)
    return Decision(action=action, source="heuristic_bot")

  def _choose(self, obs: dict[str, Any], legal: Sequence[str]) -> str:
    if obs["phase"] == truco.PHASE_MAO_DE_ONZE:
      team_cards = list(obs["hand"]) + [c for cs in obs["partner_hand"].values() for c in cs]
      total = sum(_card_value(c, obs["manilha_rank"]) for c in team_cards)
      return "MAO_PLAY" if total >= 2.0 * len(team_cards) / 3 else "MAO_FORFEIT"
    if obs["phase"] == truco.PHASE_RAISE_RESPONSE:
      call = obs["pending_call"]
      if obs["scores"][truco.other_team(obs["team"])] + call["pre_call_stake"] >= obs["target"]:
        return "ACCEPT"
      threshold, score = 2.5 + 0.5 * _STEPS[call["value"]], _hand_score(obs)
      if "RAISE" in legal and score >= threshold + 2.5:
        return "RAISE"
      return "ACCEPT" if score >= threshold else "DECLINE"
    if obs["hand_type"] == truco.HAND_MAO_DE_FERRO:
      return f"PLAY {min(obs['blind_positions'])}"
    score = _hand_score(obs)
    for name, value in truco.RAISE_VALUE_BY_NAME.items():
      if name in legal and score >= 4.0 + 1.0 * _STEPS[value]:
        return name
    return f"PLAY {self._card(obs)}"

  def _card(self, obs: dict[str, Any]) -> str:
    vira, hand = obs["vira"], obs["hand"]
    ordered = sorted(((truco.strength(c, vira), i, c) for i, c in enumerate(hand)),
                     key=lambda t: (t[0], t[1]))
    trick = obs["current_trick"]
    if not trick:
      return ordered[1][2] if obs["trick_index"] == 0 and len(hand) == 3 else ordered[-1][2]
    table = [(p["seat"], truco.strength(p["card"], vira)) for p in trick]
    best = max(st for _, st in table)
    if all(seat % 2 == obs["seat"] % 2 for seat, st in table if st == best):
      return ordered[0][2]
    for st, _, c in ordered:
      if st > best:
        return c
    if obs["trick_index"] >= 1 and obs["trick_results"] and obs["trick_results"][0]["winner_team"] == obs["team"]:
      for st, _, c in ordered:
        if st == best:
          return c
    return ordered[0][2]
