"""Decision-model seats: request layout, the illegal-reply policy, isolation and logging."""

from __future__ import annotations

import json
import os

import pytest

from runner import agents as truco_agents
from runner import decision_prompts, tournament
from runner import prompts as truco_prompts
from runner.config import KIND_DECISION, KIND_OPENROUTER, ModelConfig
from runner.heuristic import HeuristicBotAgent
from runner.match_runner import make_spec, play_match, redact_talk
from tests.fake_model import FakeDecisionModel, FakeModel
from truco.match import TrucoMatch, team_of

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
  state = decision_prompts.build_state(obs, legal)
  questions = decision_prompts.build_questions(obs, legal)
  assert len(state) == 2 and state[1] == decision_prompts.RULES_STATE
  assert state[0].startswith("=== Truco match state ===")
  assert state[0].endswith(truco_prompts.format_legal_actions(legal))
  assert "Final Answer" not in state[0]
  (name, question), = questions.items()
  assert name == decision_prompts.QUESTION_NAME and question["type"] == "choice"
  assert list(question["criteria"]) == legal
  assert f"seat {seat}" in question["instructions"]
  text = decision_prompts.prompt_text(state, questions)
  assert decision_prompts.RULES_PLACEHOLDER in text and decision_prompts.RULES_STATE not in text
  assert state[0] in text and all(a in text for a in legal)


@pytest.mark.parametrize("num_players", [2, 4, 6])
def test_every_legal_action_has_a_description(num_players):
  for seed in range(60):
    m = TrucoMatch(seed, num_players)
    while not m.is_terminal():
      seat = m.current_actor()
      obs = m.observation(seat)
      for action in m.legal_actions(seat):
        assert decision_prompts.describe_action(obs, action), (obs["phase"], action)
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
  rules = decision_prompts.RULES_STATE
  assert decision_prompts.prompt_text(["x", rules], {}) == (
      "x\n\n" + decision_prompts.RULES_PLACEHOLDER)
  assert decision_prompts.prompt_text(["x 4♣ " + rules], {}) == "x 4♣ " + rules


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
