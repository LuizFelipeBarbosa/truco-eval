"""Agent tests: soft parsers, sampler illegal-action policy, heuristic bot, and decision agents."""

from __future__ import annotations

import json
import os
import random

from game_arena.harness import parsers, samplers
import pytest

from runner import agents as truco_agents
from runner import cli, tournament
from runner import prompts as truco_prompts
from runner.agents import (
    HeuristicBotAgent,
    TrucoRuleParser,
    TrucoSampler,
    TrucoSoftParser,
    aliases_for,
    extract_talk,
    soft_match,
)
from runner.config import (
    KIND_DECISION,
    KIND_HEURISTIC,
    KIND_OPENROUTER,
    KIND_RANDOM,
    ModelConfig,
)
from runner.match import make_spec, play_match, redact_talk
from tests.conftest import FakeDecisionModel, FakeModel, act, deal
from truco import TrucoMatch, team_of

LEGAL = ["PLAY 3♠", "PLAY 2♦", "PLAY K♣", "TRUCO", "FOLD"]


def rule(text):
  return TrucoRuleParser().parse(parsers.TextParserInput(text=text))


def test_rule_parser_takes_last_final_answer_line_only():
  assert rule("thinking...\nFinal Answer: PLAY 3♠") == "PLAY3♠"
  assert rule("Final Answer: FOLD\nActually no.\nFinal Answer: TRUCO") == "TRUCO"
  assert rule("**Final Answer:** PLAY K♣\nTalk: I have manilhas") == "PLAYK♣"
  assert rule("final answer - fold") == "fold"
  assert rule("Final Answer: \\boxed{PLAY 2♦}") == "PLAY2♦"
  assert rule("no answer here") is None
  assert rule("") is None


def test_talk_extraction():
  assert extract_talk("Talk: Truco is coming!\nFinal Answer: PLAY 3♠") == "Truco is coming!"
  assert extract_talk("Final Answer: PLAY 3♠\n**Talk:** \"careful\"") == "careful"
  assert extract_talk("Final Answer: FOLD") is None
  assert extract_talk("Talk: none\nFinal Answer: FOLD") is None
  assert extract_talk("Talk:\nFinal Answer: FOLD") is None


@pytest.mark.parametrize("text,expected", [
    ("PLAY3♠", "PLAY 3♠"), ("PLAY 3♠", "PLAY 3♠"), ("play 3s", "PLAY 3♠"),
    ("PLAY 3S", "PLAY 3♠"), ("3♠", "PLAY 3♠"), ("3 of spades", "PLAY 3♠"),
    ("Play the 2 of Diamonds", "PLAY 2♦"), ("PLAY K♣.", "PLAY K♣"), ("PLAY KC", "PLAY K♣"),
    ("PLAY 3", "PLAY 3♠"),          # rank-only, unique in hand
    ("TRUCO!", "TRUCO"), ("truco", "TRUCO"), ("Fold", "FOLD"), ("I fold", "FOLD"),
    ("PLAY 4♠", None),              # not in hand
    ("PLAY 3♦", None),              # wrong suit
    ("SEIS", None),                 # wrong ladder step
    ("ACCEPT", None), ("", None), ("???", None),
    ("PLAY 3♠ or PLAY 2♦", None),   # ambiguous
])
def test_soft_match_card_play_context(text, expected):
  assert soft_match(text, LEGAL) == expected


def test_soft_match_rank_only_ambiguous_is_none():
  assert soft_match("PLAY 3", ["PLAY 3♠", "PLAY 3♦", "FOLD"]) is None


def test_soft_match_raise_response_aliases():
  legal = ["ACCEPT", "DECLINE", "RAISE"]
  obs = {"pending_call": {"value": 3}}
  aliases = aliases_for(obs, legal)
  assert soft_match("SEIS", legal, aliases) == "RAISE"
  assert soft_match("NOVE", legal, aliases) is None  # not the next step
  assert soft_match("raise back", legal, aliases) == "RAISE"
  assert soft_match("Accept!", legal, aliases) == "ACCEPT"
  assert soft_match("no", legal, aliases) == "DECLINE"
  assert soft_match("FOLD", legal, aliases) is None  # DECLINE is the fold; must be explicit
  # At Doze, RAISE is not legal and no alias may create it.
  legal12 = ["ACCEPT", "DECLINE"]
  assert soft_match("RAISE", legal12, aliases_for({"pending_call": {"value": 12}}, legal12)) is None


def test_soft_match_mao_de_onze_and_ferro():
  legal = ["MAO_PLAY", "MAO_FORFEIT"]
  al = aliases_for({"pending_call": None}, legal)
  assert soft_match("MAO_PLAY", legal, al) == "MAO_PLAY"
  assert soft_match("mao play", legal, al) == "MAO_PLAY"
  assert soft_match("Play", legal, al) == "MAO_PLAY"
  assert soft_match("forfeit", legal, al) == "MAO_FORFEIT"
  ferro = ["PLAY 1", "PLAY 3", "FOLD"]
  assert soft_match("PLAY 3", ferro) == "PLAY 3"
  assert soft_match("position 1", ferro) == "PLAY 1"
  assert soft_match("PLAY 2", ferro) is None  # already played


def test_soft_parser_class_requires_state_and_returns_only_legal():
  p = TrucoSoftParser()
  with pytest.raises(ValueError):
    p.parse(parsers.TextParserInput(text="FOLD"))
  out = p.parse(parsers.TextParserInput(text="PLAY3♠", state_str="s", legal_moves=LEGAL, player_number=0))
  assert out == "PLAY 3♠"
  out = p.parse(parsers.TextParserInput(text="PLAY 9♠", state_str="s", legal_moves=LEGAL, player_number=0))
  assert out is None


def _ctx():
  m = TrucoMatch(3)
  seat = m.current_actor()
  obs = m.observation(seat)
  legal = m.legal_actions(seat)
  return m, seat, obs, legal, truco_prompts.render_observation(obs)


def _sample(model, m, seat, obs, legal, readable):
  return TrucoSampler(model).sample_action_with_state_input(
      observation=obs, legal_actions=legal, readable_state_str=readable,
      fallback_fn=lambda: m.random_legal_action(seat))


def test_legal_first_try_no_reprompt():
  m, seat, obs, legal, readable = _ctx()
  model = FakeModel(responses=[f"Talk: hello table\nFinal Answer: {legal[0]}"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == legal[0] and out.move_type == samplers.MoveType.LEGAL
  assert len(model.calls) == 1
  assert out.auxiliary_outputs["illegal"] == [] and not out.auxiliary_outputs["fallback"]
  assert out.auxiliary_outputs["talk"] == "hello table"
  assert model.calls[0].system_instruction.startswith("You are playing the card game Truco")
  assert "{rethink_prompt}" not in model.calls[0].prompt_text


def test_illegal_then_legal_reprompts_once_with_legal_list_and_quote():
  m, seat, obs, legal, readable = _ctx()
  model = FakeModel(responses=["Final Answer: PLAY 9♣", f"Final Answer: {legal[1]}"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == legal[1] and out.move_type == samplers.MoveType.LEGAL
  assert len(model.calls) == 2
  reprompt = model.calls[1].prompt_text
  assert "did not contain exactly one legal action" in reprompt
  assert "Final Answer: PLAY 9♣" in reprompt
  for a in legal:
    assert f"- {a}" in reprompt
  illegal = out.auxiliary_outputs["illegal"]
  assert len(illegal) == 1
  assert illegal[0]["attempt"] == 0
  assert illegal[0]["raw_response"] == "Final Answer: PLAY 9♣"
  assert illegal[0]["extracted_action"] == "PLAY9♣"
  assert illegal[0]["legal_actions"] == legal


def test_illegal_twice_falls_back_to_seeded_random_legal_action():
  m, seat, obs, legal, readable = _ctx()
  model = FakeModel(responses=["no idea", "Final Answer: DANCE"])
  out = _sample(model, m, seat, obs, legal, readable)
  expected = TrucoMatch(3).random_legal_action(seat)  # same seed -> same fallback draw
  assert out.action == expected and out.action in legal
  assert out.move_type == samplers.MoveType.ILLEGAL
  assert out.auxiliary_outputs["fallback"] is True
  assert len(out.auxiliary_outputs["illegal"]) == 2
  assert out.auxiliary_outputs["illegal"][1]["attempt"] == 1
  assert out.auxiliary_outputs["talk"] is None
  assert len(model.calls) == 2  # never a third prompt


def test_unparsable_first_response_counts_as_illegal():
  m, seat, obs, legal, readable = _ctx()
  model = FakeModel(responses=["", f"Final Answer: {legal[0]}"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == legal[0]
  assert out.auxiliary_outputs["illegal"][0]["extracted_action"] is None


def test_soft_match_accepts_ascii_suit_in_final_answer():
  m, seat, obs, legal, readable = _ctx()
  card = legal[0][5:]
  ascii_card = card[0] + {"♣": "C", "♥": "H", "♠": "S", "♦": "D"}[card[1]]
  model = FakeModel(responses=[f"Final Answer: play {ascii_card}"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == legal[0] and out.auxiliary_outputs["illegal"] == []


def test_sampler_accepts_compressed_suit_word_card():
  m, seat, obs, _, readable = _ctx()
  legal = ["PLAY K♦", "PLAY 3♣", "TRUCO", "FOLD"]
  model = FakeModel(responses=["Final Answer: K of diamonds"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == "PLAY K♦"
  assert out.auxiliary_outputs["attempts"][0]["attempt"] == 0
  assert out.auxiliary_outputs["illegal"] == []
  assert out.auxiliary_outputs["fallback"] is False
  assert len(model.calls) == 1


def test_sampler_accepts_markdown_play_with_compressed_suit_word_card():
  m, seat, obs, _, readable = _ctx()
  legal = ["PLAY K♦", "PLAY 3♣", "TRUCO", "FOLD"]
  model = FakeModel(responses=["Final Answer: **play the 3 of clubs**"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == "PLAY 3♣"
  assert out.auxiliary_outputs["illegal"] == []


def test_sampler_accepts_portuguese_suit_word_card():
  m, seat, obs, _, readable = _ctx()
  legal = ["PLAY Q♠", "PLAY 3♣", "TRUCO", "FOLD"]
  model = FakeModel(responses=["Final Answer: Q de espadas"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == "PLAY Q♠"
  assert out.auxiliary_outputs["illegal"] == []


def test_sampler_reprompts_for_illegal_suit_word_card():
  m, seat, obs, _, readable = _ctx()
  legal = ["PLAY K♦", "PLAY 3♣", "TRUCO", "FOLD"]
  model = FakeModel(responses=["Final Answer: K of hearts", "Final Answer: PLAY K♦"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == "PLAY K♦"
  assert out.auxiliary_outputs["attempts"][0]["matched_action"] is None
  assert out.auxiliary_outputs["illegal"][0]["attempt"] == 0
  assert out.auxiliary_outputs["illegal"][0]["extracted_action"] == "Kofhearts"
  assert len(model.calls) == 2


def test_sampler_maps_mao_forfeit_without_corrupting_of_text():
  m, seat, obs, _, readable = _ctx()
  legal = ["MAO_PLAY", "MAO_FORFEIT"]
  model = FakeModel(responses=["Final Answer: MAO_FORFEIT"])
  out = _sample(model, m, seat, obs, legal, readable)
  assert out.action == "MAO_FORFEIT"
  assert out.auxiliary_outputs["illegal"] == []


def test_prompt_templates_cover_every_decision_type():
  from runner import prompts
  # Raise response
  m = TrucoMatch(0)
  m.apply_action(0, "TRUCO")
  obs = m.observation(1)
  assert prompts.decision_type_for(obs) == prompts.DECISION_TYPE_RAISE_RESPONSE
  s = TrucoSampler(FakeModel())
  text = s.build_prompt(observation=obs, legal_actions=m.legal_actions(1),
                        readable_state_str=truco_prompts.render_observation(obs)).prompt_text
  assert "has called TRUCO" in text and "- RAISE" in text
  # Mão de onze
  m = TrucoMatch(0, initial_scores={"A": 11, "B": 2})
  obs = m.observation(0)
  assert prompts.decision_type_for(obs) == prompts.DECISION_TYPE_MAO_DE_ONZE
  text = s.build_prompt(observation=obs, legal_actions=m.legal_actions(0),
                        readable_state_str=truco_prompts.render_observation(obs)).prompt_text
  assert "MÃO DE ONZE" in text and "Partner seat 2's hand" in text
  # Mão de ferro
  m = TrucoMatch(0, initial_scores={"A": 11, "B": 11})
  obs = m.observation(0)
  assert prompts.decision_type_for(obs) == prompts.DECISION_TYPE_MAO_DE_FERRO
  text = s.build_prompt(observation=obs, legal_actions=m.legal_actions(0),
                        readable_state_str=truco_prompts.render_observation(obs)).prompt_text
  assert "MÃO DE FERRO" in text and "- PLAY 1" in text and "Your cards are face down" in text
  # Card play with raise clause
  m = TrucoMatch(0)
  obs = m.observation(0)
  text = s.build_prompt(observation=obs, legal_actions=m.legal_actions(0),
                        readable_state_str=truco_prompts.render_observation(obs)).prompt_text
  assert "call TRUCO (raise the stake to 3)" in text


def test_empty_content_falls_back_to_reasoning_text():
  from game_arena.harness import model_generation
  m, seat, obs, legal, readable = _ctx()

  class ReasoningOnlyModel(FakeModel):
    def generate_with_text_input(self, model_input):
      self.calls.append(model_input)
      return model_generation.GenerateReturn(
          main_response="", main_response_and_thoughts=f"<think>ok\nFinal Answer: {legal[0]}</think>")

  out = _sample(ReasoningOnlyModel(), m, seat, obs, legal, readable)
  assert out.action == legal[0] and out.auxiliary_outputs["illegal"] == []
  # With non-empty content, the reasoning is never consulted.
  class BothModel(FakeModel):
    def generate_with_text_input(self, model_input):
      self.calls.append(model_input)
      return model_generation.GenerateReturn(
          main_response="no move here", main_response_and_thoughts=f"<think>Final Answer: {legal[0]}</think>no move here")
  out = _sample(BothModel(), m, seat, obs, legal, readable)
  assert out.auxiliary_outputs["fallback"] is True


VIRA = "4♦"  # manilha rank is 5
FILLER = ("4♥ 6♥ 7♥", "4♠ 6♠ 7♠", "Q♦ Q♠ J♦")


def _no_fallback():
  pytest.fail("heuristic must not use the fallback")


def decide(m, seat):
  return HeuristicBotAgent().decide(
      m.observation(seat), m.legal_actions(seat), _no_fallback).action


def _match(*hands, **kwargs):
  return TrucoMatch(0, scripted_deals=[deal(*hands, vira=VIRA)], **kwargs)


def test_decision_source_and_name():
  m = _match("4♣ 6♣ 7♣", *FILLER)
  d = HeuristicBotAgent().decide(m.observation(0), m.legal_actions(0), _no_fallback)
  assert d.source == "heuristic_bot" and d.talk is None
  assert HeuristicBotAgent.name == "heuristic"


def test_partner_winning_trick_plays_lowest_card():
  m = _match("2♣ 7♦ 6♦", "4♥ 6♥ 7♥", "4♠ A♠ 3♥", "Q♦ Q♠ J♦")
  act(m, "PLAY 2♣", "PLAY 4♥")
  assert m.current_actor() == 2
  assert decide(m, 2) == "PLAY 4♠"


def test_plays_lowest_card_that_beats_current_best():
  m = _match("J♦ 7♦ 6♦", "6♥ K♥ A♥", "4♠ 6♠ 7♠", "Q♦ Q♠ 4♣")
  act(m, "PLAY J♦")
  assert decide(m, 1) == "PLAY K♥"


def test_cannot_beat_plays_lowest_card():
  m = _match("3♣ 7♦ 6♦", "6♥ K♥ A♥", "4♠ 6♠ 7♠", "Q♦ Q♠ 4♣")
  act(m, "PLAY 3♣")
  assert decide(m, 1) == "PLAY 6♥"


def test_tie_for_parda_after_winning_trick_one():
  m = _match("A♦ 4♠ 6♠", "4♥ 7♥ 6♥", "6♣ 7♣ 4♣", "Q♦ J♦ J♠")
  act(m, "PLAY A♦", "PLAY 4♥", "PLAY 4♣", "PLAY Q♦", "PLAY 4♠", "PLAY 7♥")
  assert m.trick_index == 1 and m.current_actor() == 2
  assert decide(m, 2) == "PLAY 7♣"


def test_tie_not_used_after_losing_trick_one():
  m = _match("4♠ 6♠ J♣", "A♥ 7♥ 6♥", "6♣ 7♣ 4♣", "Q♦ J♦ J♠")
  act(m, "PLAY 4♠", "PLAY A♥", "PLAY 4♣", "PLAY Q♦", "PLAY 7♥")
  assert m.trick_index == 1 and m.current_actor() == 2
  assert decide(m, 2) == "PLAY 6♣"


def test_tie_not_used_in_trick_one():
  m = _match("7♦ 4♠ 6♠", "4♥ 7♥ 6♥", "4♣ 6♣ 7♣", "Q♦ Q♠ J♦")
  act(m, "PLAY 7♦")
  assert decide(m, 1) == "PLAY 4♥"


def test_trick_one_lead_plays_middle_card():
  m = _match("2♣ 7♦ 6♦", "4♥ 6♥ 7♥", "4♠ 6♠ 7♠", "6♣ Q♠ J♠")
  assert decide(m, 0) == "PLAY 7♦"


def test_later_lead_plays_strongest_card():
  m = _match("2♣ 7♦ 6♦", "4♥ 6♥ 7♥", "4♠ 6♠ 7♠", "6♣ Q♠ J♠")
  act(m, "PLAY 7♦", "PLAY 4♥", "PLAY 4♠", "PLAY 6♣")
  assert m.trick_index == 1 and m.current_actor() == 0
  assert decide(m, 0) == "PLAY 2♣"


def test_calls_truco_with_strong_hand_and_plays_card_with_weak_hand():
  strong = _match("5♣ 5♥ 4♠", "4♥ 6♥ 7♥", "6♠ 7♠ Q♠", "Q♦ J♦ J♠")
  assert decide(strong, 0) == "TRUCO"
  weak = _match("4♠ 6♠ 7♠", "4♥ 6♥ 7♥", "6♣ 7♣ Q♠", "Q♦ J♦ J♠")
  assert decide(weak, 0).startswith("PLAY ")


def _after_truco(responder_hand, scores=None):
  m = _match("5♣ 3♣ 2♣", responder_hand, "4♠ 6♠ 7♠", "Q♦ Q♠ J♦",
             **({"initial_scores": scores} if scores else {}))
  act(m, "TRUCO")
  assert m.current_actor() == 1
  return m


@pytest.mark.parametrize("hand,expected", [
    ("3♥ 4♥ 6♥", "DECLINE"),  # score 2.0 < 2.5
    ("3♥ K♥ A♥", "ACCEPT"),  # 3.5, just under raise
    ("5♥ 3♥ 2♥", "RAISE"),  # 6.5
])
def test_raise_response(hand, expected):
  assert decide(_after_truco(hand), 1) == expected


def test_accepts_when_declining_would_lose_the_match():
  def seis_response(scores):
    m = _match("5♣ 3♣ 2♣", "4♥ 6♥ 7♥", "4♠ 6♠ 7♠", "Q♦ Q♠ J♦", initial_scores=scores)
    act(m, "TRUCO", "ACCEPT", "PLAY 5♣", "SEIS")
    assert m.current_actor() == 2
    return decide(m, 2)

  assert seis_response({"B": 0}) == "DECLINE"
  assert seis_response({"B": 9}) == "ACCEPT"  # 9 + pre_call_stake 3 >= 12


def test_mao_de_onze_threshold():
  at_threshold = _match("3♣ 3♥ 4♠", "4♥ 6♥ 7♥", "6♠ 7♠ Q♠", "Q♦ J♦ J♠",
                        initial_scores={"A": 11})
  assert at_threshold.observation(0)["phase"] == "MAO_DE_ONZE"
  assert decide(at_threshold, 0) == "MAO_PLAY"  # 4.0 >= 2.0 * 6 / 3
  below = _match("3♣ 2♥ 4♠", "4♥ 6♥ 7♥", "6♠ 7♠ Q♠", "Q♦ J♦ J♠",
                 initial_scores={"A": 11})
  assert decide(below, 0) == "MAO_FORFEIT"  # 3.5


def test_mao_de_ferro_plays_lowest_position():
  m = _match("3♣ 3♥ 4♠", "4♥ 6♥ 7♥", "6♠ 7♠ Q♠", "Q♦ J♦ J♠",
             initial_scores={"A": 11, "B": 11})
  assert m.observation(0)["hand_type"] == "mao_de_ferro"
  assert decide(m, 0) == "PLAY 1"
  act(m, "PLAY 3")
  assert decide(m, 1) == "PLAY 1"


def test_deterministic():
  m = _match("5♣ 3♣ 2♣", "3♥ 2♥ 4♥", "4♠ 6♠ 7♠", "Q♦ Q♠ J♦")
  obs, legal = m.observation(0), m.legal_actions(0)
  bot = HeuristicBotAgent()
  first = bot.decide(obs, legal, _no_fallback)
  assert all(bot.decide(obs, legal, _no_fallback) == first for _ in range(5))
  assert HeuristicBotAgent().decide(obs, legal, _no_fallback) == first


def _play_out(seed, n, heuristic_seats):
  m = TrucoMatch(seed, n)
  bot = HeuristicBotAgent()
  rng = random.Random(seed)
  while not m.is_terminal():
    s = m.current_actor()
    legal = m.legal_actions(s)
    if s in heuristic_seats:
      action = bot.decide(m.observation(s), legal, _no_fallback).action
    else:
      action = rng.choice(legal)
    assert action in legal
    m.apply_action(s, action)
  return m


@pytest.mark.parametrize("n", [2, 4, 6])
def test_self_play_matches_terminate_with_legal_actions(n):
  for seed in range(500):
    m = _play_out(seed, n, set(range(n)))
    assert m.winner in ("A", "B")


@pytest.mark.parametrize("n", [2, 4, 6])
def test_heuristic_vs_random_matches_terminate_with_legal_actions(n):
  for seed in range(500):
    m = _play_out(seed, n, set(range(0, n, 2)))
    assert m.winner in ("A", "B")


HEURISTIC = ModelConfig(kind=KIND_HEURISTIC)
RANDOM = ModelConfig(kind=KIND_RANDOM)
MIN_WIN_RATE_VS_RANDOM = 0.85


def test_heuristic_beats_random():
  wins = games = 0
  for seed in range(100):
    for swap in (False, True):
      summary = play_match(make_spec(seed, HEURISTIC, RANDOM, swap=swap))
      wins += summary["winner_config"] == "heuristic"
      games += 1
      stats = summary["team_stats"]
      assert all(s["model_decisions"] == 0 for s in stats.values())
  rate = wins / games
  print(f"heuristic vs random win rate: {rate:.3f} ({wins}/{games})")
  assert rate >= MIN_WIN_RATE_VS_RANDOM


def test_heuristic_config_display_and_agent():
  cfg = ModelConfig(kind=KIND_HEURISTIC)
  assert cfg.display == "heuristic"
  assert isinstance(cfg.build_agent(), HeuristicBotAgent)


def test_cli_run_heuristic_vs_random(tmp_path):
  rc = cli.main(["run", "--team-a", "heuristic", "--team-b", "random",
                 "--seeds", "2", "--out", str(tmp_path)])
  assert rc == 0


def test_cli_tournament_with_heuristic_entry(tmp_path):
  models = tmp_path / "models.json"
  models.write_text(json.dumps([{"slug": "heuristic"}, {"slug": "random"}]))
  rc = cli.main(["tournament", "--models-file", str(models), "--seeds", "2",
                 "--out", str(tmp_path / "rr")])
  assert rc == 0


def test_preflight_skips_bots():
  assert tournament.preflight([HEURISTIC, RANDOM]) == {}


DECIDER = ModelConfig(kind=KIND_DECISION, slug="fake/decider", label="decider")
HEURISTIC = ModelConfig(kind="heuristic", label="heuristic")


def _first_decision(seed=0):
  m = TrucoMatch(seed)
  seat = m.current_actor()
  return m, seat, m.observation(seat), m.legal_actions(seat)


def _events(out_dir):
  with open(os.path.join(out_dir, "transcript.jsonl"), encoding="utf-8") as f:
    return [json.loads(line) for line in f]


def test_llm_templates_are_situation_plus_answer_format():
  for decision_type, template in truco_prompts.TEMPLATE_BY_DECISION_TYPE.items():
    situation = truco_prompts.SITUATION_BY_DECISION_TYPE[decision_type]
    assert template == situation + "\n\n" + truco_prompts._ANSWER_FORMAT  # pylint: disable=protected-access


def test_request_is_situation_then_rules_and_one_choice_over_legal_actions():
  _, seat, obs, legal = _first_decision()
  state = truco_prompts.build_decision_state(obs, legal)
  questions = truco_prompts.build_decision_questions(obs, legal)
  assert len(state) == 2 and state[1] == truco_prompts.RULES_STATE
  assert state[0].startswith("=== Truco match state ===")
  assert state[0].endswith(truco_prompts.format_legal_actions(legal))
  assert "Final Answer" not in state[0]
  (name, question), = questions.items()
  assert name == truco_prompts.QUESTION_NAME and question["type"] == "choice"
  assert list(question["criteria"]) == legal
  assert f"seat {seat}" in question["instructions"]
  text = truco_prompts.decision_prompt_text(state, questions)
  assert truco_prompts.RULES_PLACEHOLDER in text and truco_prompts.RULES_STATE not in text
  assert state[0] in text and all(a in text for a in legal)


@pytest.mark.parametrize("num_players", [2, 4, 6])
def test_every_legal_action_has_a_description(num_players):
  for seed in range(60):
    m = TrucoMatch(seed, num_players)
    while not m.is_terminal():
      seat = m.current_actor()
      obs = m.observation(seat)
      for action in m.legal_actions(seat):
        assert truco_prompts.describe_action(obs, action), (obs["phase"], action)
      m.apply_action(seat, m.random_legal_action(seat))


def test_legal_choice_is_played():
  _, _, obs, legal = _first_decision()
  model = FakeDecisionModel(choices=[legal[-1]])
  decision = truco_agents.DecisionAgent(model, "d").decide(obs, legal, lambda: pytest.fail())
  assert decision.action == legal[-1] and decision.source == "model"
  assert decision.talk is None and decision.illegal == []
  assert len(decision.prompts) == len(decision.generate_returns) == 1
  assert decision.prompts[0]["matched_action"] == legal[-1]


def test_illegal_then_legal_reply_is_reasked_once():
  _, _, obs, legal = _first_decision()
  model = FakeDecisionModel(choices=["NOPE", legal[0]])
  decision = truco_agents.DecisionAgent(model, "d").decide(obs, legal, lambda: pytest.fail())
  assert decision.action == legal[0] and decision.source == "model"
  assert [r["raw_response"] for r in decision.illegal] == ["NOPE"]
  assert model.calls[0] == model.calls[1]  # the identical request, no rethink text


def test_two_illegal_replies_fall_back_to_a_random_legal_action():
  _, _, obs, legal = _first_decision()
  model = FakeDecisionModel(choices=["NOPE", ""])
  drawn = []

  def fallback():
    drawn.append(legal[1])
    return legal[1]

  decision = truco_agents.DecisionAgent(model, "d").decide(obs, legal, fallback)
  assert decision.action == legal[1] and decision.source == "fallback" and drawn == [legal[1]]
  assert len(decision.illegal) == 2 and len(decision.prompts) == 2


@pytest.mark.parametrize("num_players", [2, 4, 6])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_decision_seats_play_full_isolated_matches(tmp_path, num_players, seed):
  spec = make_spec(seed, DECIDER, HEURISTIC, num_players=num_players, out_root=str(tmp_path))
  decider = truco_agents.DecisionAgent(FakeDecisionModel(seed, illegal_prob=0.2), "decider")
  heuristic = HeuristicBotAgent()
  agents = {s: decider if team_of(s) == "A" else heuristic for s in range(num_players)}
  summary = play_match(spec, agents, assert_isolation=True)
  assert summary["winner_team"] in ("A", "B")
  stats = summary["team_stats"]["A"]
  assert stats["model_decisions"] == stats["decisions"] > 0
  assert stats["cost_responses"] == stats["requests"] and stats["providers"] == {"Fake": stats["requests"]}

  # Independently replay the engine and grep each logged request for hidden cards.
  engine = TrucoMatch(spec.seed, spec.num_players)
  prompts = responses = 0
  legal: list[str] = []
  for e in _events(spec.out_dir):
    if e["source"] == "engine" and e["type"] == "action":
      engine.apply_action(e["seat"], e["action"], e.get("talk"))
    elif e["type"] == "prompt":
      seat = e["seat"]
      obs = engine.observation(seat)
      scan = redact_talk(e["prompt_text"], obs["talk"])
      for card in engine.hidden_cards(seat):
        assert card not in scan
      for card in obs["hand"] or []:
        assert card in e["prompt_text"]
      legal = e["legal_actions"]
      prompts += 1
    elif e["type"] == "response":
      assert set(e["answers"]["action"]["probabilities"]) == set(legal)  # keys are sorted on disk
      responses += 1
    elif e["type"] == "decision" and team_of(e["seat"]) == "A":
      assert e["talk"] is None
  assert prompts == responses == stats["requests"]


def test_llm_response_events_have_no_answers_field(tmp_path):
  spec = make_spec(0, ModelConfig(slug="fake/a"), HEURISTIC, out_root=str(tmp_path))
  llm = truco_agents.LLMAgent(FakeModel(seed=0), "fake")
  agents = {s: llm if team_of(s) == "A" else HeuristicBotAgent() for s in range(4)}
  play_match(spec, agents)
  responses = [e for e in _events(spec.out_dir) if e["type"] == "response"]
  assert responses and all("answers" not in e for e in responses)


def test_placeholder_hides_only_the_exact_rules_entry():
  """Only the fixed rules text is replaced; anything else, even containing it, stays verbatim."""
  rules = truco_prompts.RULES_STATE
  assert truco_prompts.decision_prompt_text(["x", rules], {}) == (
      "x\n\n" + truco_prompts.RULES_PLACEHOLDER)
  assert truco_prompts.decision_prompt_text(["x 4♣ " + rules], {}) == "x 4♣ " + rules


@pytest.mark.parametrize("entry", [
    {"slug": "decision:typesafe/jev-1.14"},
    {"slug": "typesafe/jev-1.14", "kind": "decision"},
    {"slug": "decision:typesafe/jev-1.14", "kind": "decision"},
])
def test_from_entry_selects_decision_kind(entry):
  cfg = ModelConfig.from_entry(entry)
  assert cfg.kind == KIND_DECISION and cfg.slug == "typesafe/jev-1.14"
  assert cfg.display == "typesafe/jev-1.14"
  assert ModelConfig.from_entry(cfg.to_dict()) == cfg


def test_plain_slug_stays_a_chat_model():
  assert ModelConfig.from_entry({"slug": "typesafe/jev-1.14"}).kind == KIND_OPENROUTER


def test_build_agent_wires_provider_and_base_url(monkeypatch):
  monkeypatch.setenv("OPENROUTER_API_KEY", "k")
  cfg = ModelConfig.from_entry({"slug": "decision:cloudflare/clef", "label": "clef",
                                "provider": {"only": ["Cloudflare"]},
                                "base_url": "http://localhost:1/decide"}, max_reprompts=2)
  agent = cfg.build_agent()
  assert isinstance(agent, truco_agents.DecisionAgent) and agent.name == "clef"
  model = agent._model  # pylint: disable=protected-access
  assert model.base_url == "http://localhost:1/decide"
  assert model.build_request("s", {})["provider"] == {"only": ["Cloudflare"]}


def test_preflight_sends_one_decision_request(monkeypatch):
  calls = []

  class Stub:
    def decide_once(self, state, questions):
      calls.append((state, questions))

  monkeypatch.setattr(ModelConfig, "build_model", lambda self: Stub())
  assert tournament.preflight([DECIDER, HEURISTIC]) == {}
  assert calls == [("Preflight check.", tournament.PREFLIGHT_DECISION_QUESTIONS)]


def test_llm_and_decision_agents_expose_model_property():
  fake_llm = FakeModel()
  llm_agent = truco_agents.LLMAgent(fake_llm, "fake-llm")
  assert llm_agent.model is fake_llm

  fake_decider = FakeDecisionModel()
  dec_agent = truco_agents.DecisionAgent(fake_decider, "fake-decider")
  assert dec_agent.model is fake_decider
