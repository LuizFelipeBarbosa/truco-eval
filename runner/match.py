"""Match loop, per-match JSONL/replay logging, isolation auditing, and deterministic replay."""

from __future__ import annotations

import collections
import json
import os
from typing import Any, Mapping, TextIO

import models as truco_models
from runner import agents as truco_agents
from runner import config as truco_config
from runner import prompts as truco_prompts
from runner.config import MatchSpec, ModelConfig, match_id
from truco import RAISE_NAMES, TALK_MAX_CHARS, TEAMS, TrucoMatch, canonical_json, team_of


class IsolationViolation(AssertionError):
  """A prompt contained a card the seat is not entitled to see."""


# ------------------------------------------------------------------ logging

class MatchLogger:
  """Writes ``transcript.jsonl``, ``engine_events.jsonl``, ``replay.txt``, and ``summary.json``."""

  def __init__(self, out_dir: str | None):
    self.out_dir = out_dir
    self._transcript: TextIO | None = None
    self._replay_lines: list[str] = []
    self._engine_cursor = 0
    self.transcript_events: list[dict[str, Any]] = []
    if out_dir:
      os.makedirs(out_dir, exist_ok=True)
      self._transcript = open(os.path.join(out_dir, "transcript.jsonl"), "w", encoding="utf-8")

  def event(self, event: dict[str, Any]) -> None:
    self.transcript_events.append(event)
    if self._transcript:
      self._transcript.write(canonical_json(event) + "\n")

  def replay(self, line: str = "") -> None:
    self._replay_lines.append(line)

  def flush_engine_events(self, engine: TrucoMatch) -> None:
    new = engine.events[self._engine_cursor:]
    self._engine_cursor = len(engine.events)
    for e in new:
      self.event({"source": "engine", **e})
      self._replay_engine_event(e)

  def close_transcript(self) -> None:
    if self._transcript:
      self._transcript.close()
      self._transcript = None

  def _replay_engine_event(self, e: dict[str, Any]) -> None:
    t = e["type"]
    if t == "hand_start":
      self.replay()
      self.replay(f"--- Hand #{e['hand'] + 1} ({e['hand_type']}) — dealer seat {e['dealer']}, "
                  f"mão seat {e['mao']}, vira {e['vira']} (manilha {e['manilha_rank']}), "
                  f"score A {e['scores']['A']} – B {e['scores']['B']}")
      for seat, cards in e["hands"].items():
        self.replay(f"    seat {seat} dealt: {' '.join(cards)}")
    elif t == "mao_de_onze":
      self.replay(f"    MÃO DE ONZE for Team {e['team']}; seat {e['decider']} decides")
    elif t == "mao_de_ferro":
      self.replay("    MÃO DE FERRO: blind hand for 1 point")
    elif t == "action":
      talk = f'  — says: "{e["talk"]}"' if e.get("talk") else ""
      self.replay(f"  seat {e['seat']}: {e['action']}{talk}")
    elif t == "talk_truncated":
      self.replay(f"    (talk from seat {e['seat']} truncated from {e['original_length']} chars)")
    elif t == "trick_result":
      plays = ", ".join(f"{p['seat']}:{p['card']}" for p in e["plays"])
      res = "PARDA" if e["winner_team"] is None else f"Team {e['winner_team']} (seat {e['winner_seat']})"
      self.replay(f"    trick {e['trick'] + 1} [{plays}] -> {res}")
    elif t == "raise_called":
      self.replay(f"    {e['name']} called by seat {e['seat']} (Team {e['team']}), "
                  f"seat {e['responder_seat']} to respond")
    elif t == "raise_accepted":
      self.replay(f"    accepted by seat {e['seat']}: stake {e['stake']}, raise right {e['raise_right']}")
    elif t == "raise_declined":
      self.replay(f"    declined by seat {e['seat']}: callers score {e['points']}")
    elif t == "hand_result":
      self.replay(f"    HAND RESULT: Team {e['winner_team']} +{e['points']} ({e['reason']}); "
                  f"score A {e['scores']['A']} – B {e['scores']['B']}")
    elif t == "match_end":
      self.replay()
      self.replay(f"=== MATCH OVER: Team {e['winner']} wins {e['scores']['A']}–{e['scores']['B']} "
                  f"after {e['hands_played']} hands ===")

  def close(self, engine: TrucoMatch, summary: dict[str, Any]) -> None:
    self.close_transcript()
    if not self.out_dir:
      return
    with open(os.path.join(self.out_dir, "engine_events.jsonl"), "w", encoding="utf-8") as f:
      f.write(engine.serialize_events())
    with open(os.path.join(self.out_dir, "replay.txt"), "w", encoding="utf-8") as f:
      f.write("\n".join(self._replay_lines) + "\n")
    with open(os.path.join(self.out_dir, "summary.json"), "w", encoding="utf-8") as f:
      json.dump(summary, f, indent=2, sort_keys=True, ensure_ascii=False)


# ------------------------------------------------------------------ replay

def load_events(path: str) -> list[dict[str, Any]]:
  with open(path, encoding="utf-8") as f:
    return [json.loads(line) for line in f if line.strip()]


def replay_events(events: list[dict[str, Any]]) -> tuple[TrucoMatch, bool]:
  """Rebuild the match from seed + logged actions; return ``(match, byte_identical)``."""
  start = next(e for e in events if e["type"] == "match_start")
  m = TrucoMatch(start["seed"], start["num_players"], target=start.get("target", 12),
                 initial_scores=start.get("scores"))
  pending_trunc: dict[str, Any] | None = None
  for e in events:
    if e["type"] == "talk_truncated":
      pending_trunc = e
    elif e["type"] == "action":
      talk = e.get("talk")
      if talk and pending_trunc and pending_trunc["seat"] == e["seat"]:
        talk = talk + "x" * (int(pending_trunc["original_length"]) - TALK_MAX_CHARS)
      pending_trunc = None
      m.apply_action(e["seat"], e["action"], talk)
  original = "".join(
      canonical_json({k: v for k, v in e.items() if k != "source"}) + "\n"
      for e in events if e.get("source", "engine") == "engine"
  )
  return m, m.serialize_events() == original


def replay_file(path: str) -> tuple[TrucoMatch, bool]:
  return replay_events(load_events(path))


# -------------------------------------------------------------- isolation & loop

def _new_stats() -> dict[str, Any]:
  return {
      "decisions": 0, "model_decisions": 0, "illegal_responses": 0, "fallbacks": 0,
      "folds": 0, "fold_opportunities": 0, "raise_calls": 0, "raise_opportunities": 0,
      "responses": 0, "accepts": 0, "declines": 0, "raise_backs": 0,
      "mao_play": 0, "mao_forfeit": 0, "talk_lines": 0,
      "requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
      "cost_usd": 0.0, "cost_responses": 0, "cost_known": True, "generation_secs": 0.0,
      "providers": collections.Counter(),
  }


def _tally(stats: dict[str, Any], action: str, legal: list[str], decision: truco_agents.Decision) -> None:
  stats["decisions"] += 1
  if decision.source in ("model", "fallback"):
    stats["model_decisions"] += 1
    stats["illegal_responses"] += len(decision.illegal)
    stats["fallbacks"] += int(decision.source == "fallback")
  if "FOLD" in legal:
    stats["fold_opportunities"] += 1
    stats["folds"] += int(action == "FOLD")
  if any(a in legal for a in RAISE_NAMES):
    stats["raise_opportunities"] += 1
    stats["raise_calls"] += int(action in RAISE_NAMES)
  if "ACCEPT" in legal:
    stats["responses"] += 1
    stats[{"ACCEPT": "accepts", "DECLINE": "declines", "RAISE": "raise_backs"}[action]] += 1
  if action == "MAO_PLAY":
    stats["mao_play"] += 1
  elif action == "MAO_FORFEIT":
    stats["mao_forfeit"] += 1
  if decision.talk:
    stats["talk_lines"] += 1
  for gr in decision.generate_returns:
    stats["requests"] += 1
    stats["prompt_tokens"] += gr.prompt_tokens or 0
    stats["completion_tokens"] += gr.generation_tokens or 0
    stats["reasoning_tokens"] += gr.reasoning_tokens or 0
    stats["generation_secs"] += gr.duration_success_only_secs or 0.0
    if (cost := truco_models.served_cost(gr)) is None:
      stats["cost_known"] = False
    else:
      stats["cost_responses"] += 1
      stats["cost_usd"] += cost
    if provider := truco_models.served_provider(gr):
      stats["providers"][provider] += 1


def redact_talk(text: str, talk: list[dict[str, Any]]) -> str:
  """Remove public table-talk text before grepping for hidden cards."""
  for entry in sorted(talk, key=lambda t: -len(t["text"])):
    if entry["text"]:
      text = text.replace(entry["text"], "<talk>")
  return text


def check_isolation(engine: TrucoMatch, seat: int, text: str,
                    talk: list[dict[str, Any]] | None = None,
                    quoted_generation: str | None = None) -> None:
  """Raise ``IsolationViolation`` if ``text`` names a card ``seat`` may not see."""
  scan = text.replace(quoted_generation, "<previous reply>") if quoted_generation else text
  scan = redact_talk(scan, talk or [])
  for card in engine.hidden_cards(seat):
    if card in scan:
      raise IsolationViolation(f"Prompt for seat {seat} contains hidden card {card}")


def play_match(
    spec: MatchSpec,
    agents: Mapping[int, truco_agents.Agent] | None = None,
    *,
    assert_isolation: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
  """Play one full match and return its summary dict."""
  logger: MatchLogger | None = None
  engine: TrucoMatch | None = None
  team_stats: dict[str, dict[str, Any]] = {}
  try:
    seat_configs = spec.seat_configs()
    if agents is None:
      by_cfg: dict[int, truco_agents.Agent] = {}
      agents = {s: by_cfg.setdefault(id(c), c.build_agent()) for s, c in seat_configs.items()}

    engine = TrucoMatch(spec.seed, spec.num_players)
    logger = MatchLogger(spec.out_dir)
    logger.event({
        "source": "runner", "type": "match_config", "match_id": spec.match_id,
        "seed": spec.seed, "num_players": spec.num_players, "swap": spec.swap,
        "seats": {str(s): {"team": team_of(s), "agent": agents[s].name, **c.to_dict()}
                  for s, c in seat_configs.items()},
        "system_instruction": truco_prompts.SYSTEM_INSTRUCTION,
        "code_version": truco_config.code_version(),
    })
    logger.replay(f"=== Match {spec.match_id} — seed {spec.seed}, N={spec.num_players}, swap={spec.swap} ===")
    for seat, cfg in seat_configs.items():
      logger.replay(f"seat {seat} (Team {team_of(seat)}): {cfg.display} provider={cfg.provider} "
                    f"options={cfg.model_options}")
    logger.flush_engine_events(engine)

    team_stats = {t: _new_stats() for t in TEAMS}
    seat_stats = {s: _new_stats() for s in range(spec.num_players)}

    while not engine.is_terminal():
      seat = engine.current_actor()
      obs, legal = engine.observation(seat), engine.legal_actions(seat)
      decision = agents[seat].decide(obs, legal, lambda s=seat: engine.random_legal_action(s))

      for i, prompt in enumerate(decision.prompts):
        if assert_isolation:
          check_isolation(engine, seat, prompt["prompt_text"], obs["talk"],
                          prompt.get("quoted_generation"))
        gr = decision.generate_returns[i] if i < len(decision.generate_returns) else None
        logger.event({
            "source": "runner", "type": "prompt", "seat": seat, "hand": engine.hand_index,
            "trick": engine.trick_index, "attempt": prompt["attempt"],
            "decision_type": truco_prompts.decision_type_for(obs),
            "model": seat_configs[seat].display, "prompt_text": prompt["prompt_text"],
            "legal_actions": legal, "quoted_generation": prompt.get("quoted_generation"),
        })
        if gr is not None:
          resp = {
              "source": "runner", "type": "response", "seat": seat, "hand": engine.hand_index,
              "trick": engine.trick_index, "attempt": prompt["attempt"],
              "model": seat_configs[seat].display,
              "main_response": gr.main_response,
              "main_response_and_thoughts": gr.main_response_and_thoughts,
              "extracted_action": prompt["extracted_action"],
              "matched_action": prompt["matched_action"],
              "served_provider": truco_models.served_provider(gr),
              "request_model": (gr.request_for_logging or {}).get("model"),
              "request_provider": (gr.request_for_logging or {}).get("provider"),
              "usage": {
                  "prompt_tokens": gr.prompt_tokens, "completion_tokens": gr.generation_tokens,
                  "reasoning_tokens": gr.reasoning_tokens, "total_tokens": gr.total_tokens,
                  "cost_usd": truco_models.served_cost(gr),
              },
              "duration_secs": gr.duration_success_only_secs,
          }
          if (answers := truco_models.served_answers(gr)) is not None:
            resp["answers"] = answers
          logger.event(resp)
      for rec in decision.illegal:
        logger.event({
            "source": "runner", "type": "illegal_action", "seat": seat, "hand": engine.hand_index,
            "trick": engine.trick_index, "attempt": rec["attempt"],
            "raw_response": rec["raw_response"], "extracted_action": rec["extracted_action"],
            "legal_actions": rec["legal_actions"],
        })
        logger.replay(f"    !! illegal reply from seat {seat} (attempt {rec['attempt']}): "
                      f"extracted={rec['extracted_action']!r}")
      if decision.source == "fallback":
        logger.event({
            "source": "runner", "type": "fallback_action", "seat": seat, "hand": engine.hand_index,
            "trick": engine.trick_index, "action": decision.action, "legal_actions": legal,
        })
        logger.replay(f"    !! random fallback action for seat {seat}: {decision.action}")
      logger.event({
          "source": "runner", "type": "decision", "seat": seat, "hand": engine.hand_index,
          "trick": engine.trick_index, "action": decision.action, "talk": decision.talk,
          "decision_source": decision.source,
      })
      _tally(team_stats[team_of(seat)], decision.action, legal, decision)
      _tally(seat_stats[seat], decision.action, legal, decision)

      engine.apply_action(seat, decision.action, decision.talk)
      logger.flush_engine_events(engine)
      if verbose:
        print(f"[{spec.match_id}] hand {engine.hand_index} seat {seat} -> {decision.action}"
              f" ({decision.source}) score {engine.scores}")

    summary = {
        "match_id": spec.match_id, "seed": spec.seed, "num_players": spec.num_players,
        "swap": spec.swap, "winner_team": engine.winner,
        "winner_config": spec.config_for_team(engine.winner).display,
        "scores": dict(engine.scores), "hands_played": len(engine.hand_history),
        "hand_history": engine.hand_history,
        "team_config": {t: spec.config_for_team(t).to_dict() for t in TEAMS},
        "team_stats": {t: {**s, "providers": dict(s["providers"])} for t, s in team_stats.items()},
        "seat_stats": {str(s): {**st, "providers": dict(st["providers"])} for s, st in seat_stats.items()},
        "engine_event_count": len(engine.events), "out_dir": spec.out_dir,
        "code_version": truco_config.code_version(),
    }
    logger.close(engine, summary)
    return summary
  except Exception as e:  # pylint: disable=broad-exception-caught
    e.cost_usd_so_far = sum((s["cost_usd"] for s in team_stats.values()), 0.0)
    if logger is not None:
      err = {"source": "runner", "type": "match_error", "match_id": spec.match_id,
             "error": f"{type(e).__name__}: {e}", "cost_usd_so_far": e.cost_usd_so_far}
      if engine is not None:
        err["hand"] = engine.hand_index
      try:
        logger.event(err)
      except Exception:  # pylint: disable=broad-exception-caught
        pass
    raise
  finally:
    if logger is not None:
      logger.close_transcript()


def make_spec(seed: int, team_a: ModelConfig, team_b: ModelConfig, *, num_players: int = 4,
              swap: bool = False, out_root: str | None = None) -> MatchSpec:
  mid = match_id(seed, swap)
  return MatchSpec(match_id=mid, seed=seed, num_players=num_players, team_a=team_a, team_b=team_b,
                   swap=swap, out_dir=os.path.join(out_root, mid) if out_root else None)
