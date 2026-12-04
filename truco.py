"""Standalone deterministic Truco Paulista engine (OpenSpiel-flavored API).

Pure Python (stdlib only). One ``TrucoMatch`` is one full match to ``target``
(12) points. All randomness flows from ``seed``:

* The deal of hand *k* comes from ``Random(f"truco:{seed}:hand:{k}")`` so deals
  never depend on how earlier hands went (duplicate matches).
* The uniformly random legal-action fallback comes from
  ``Random(f"truco:{seed}:fallback")``.

The event log has no timestamps; the same seed and action sequence produce a
byte-identical serialized log.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from typing import Any, Iterable, Sequence

# ----------------------------------------------------------------------- cards

# Cyclic rank order (§4.1) and ordinary strength order (§4.2): 4 < ... < 3.
RANKS: tuple[str, ...] = ("4", "5", "6", "7", "Q", "J", "K", "A", "2", "3")
# Suits in ascending manilha strength: ♦ < ♠ < ♥ < ♣ (§4.1).
SUITS: tuple[str, ...] = ("♦", "♠", "♥", "♣")
_MANILHA_BASE = 100


def make_deck() -> list[str]:
  """The 40-card deck in a fixed, deterministic order."""
  return [r + s for r in RANKS for s in SUITS]


def rank(card: str) -> str:
  return card[:-1]


def suit(card: str) -> str:
  return card[-1]


def is_card(text: str) -> bool:
  return len(text) == 2 and text[0] in RANKS and text[1] in SUITS


def manilha_rank(vira: str) -> str:
  """Rank immediately after the vira's rank in the cycle (§4.1)."""
  return RANKS[(RANKS.index(rank(vira)) + 1) % len(RANKS)]


def strength(card: str, vira: str) -> int:
  """Numeric strength of ``card`` given ``vira`` (higher is stronger)."""
  if rank(card) == manilha_rank(vira):
    return _MANILHA_BASE + SUITS.index(suit(card))
  return RANKS.index(rank(card))


def describe_strength_order(vira: str) -> str:
  """Human-readable full order for the hand, e.g. for prompts (§4.3)."""
  mr = manilha_rank(vira)
  return " > ".join([f"{mr} manilhas (suit order ♣ > ♥ > ♠ > ♦)"]
                    + [r for r in reversed(RANKS) if r != mr])


# --------------------------------------------------------------- match constants

TERMINAL_PLAYER = -4  # OpenSpiel's PlayerId.TERMINAL value.
TEAMS = ("A", "B")
LADDER = (1, 3, 6, 9, 12)
RAISE_NAME_BY_VALUE = {3: "TRUCO", 6: "SEIS", 9: "NOVE", 12: "DOZE"}
RAISE_VALUE_BY_NAME = {v: k for k, v in RAISE_NAME_BY_VALUE.items()}
RAISE_NAMES = tuple(RAISE_NAME_BY_VALUE.values())
TALK_MAX_CHARS = 200

PHASE_MAO_DE_ONZE = "MAO_DE_ONZE"
PHASE_PLAY = "PLAY"
PHASE_RAISE_RESPONSE = "RAISE_RESPONSE"
PHASE_TERMINAL = "TERMINAL"

HAND_NORMAL = "normal"
HAND_MAO_DE_ONZE = "mao_de_onze"
HAND_MAO_DE_FERRO = "mao_de_ferro"


class IllegalActionError(ValueError):
  """Raised when ``apply_action`` is given a seat/action that is not legal."""


def canonical_json(obj: Any) -> str:
  """Canonical JSON for logged events: sorted keys, raw UTF-8, no spaces."""
  return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def team_of(seat: int) -> str:
  return TEAMS[seat % 2]


def other_team(team: str) -> str:
  return "B" if team == "A" else "A"


def next_stake(stake: int) -> int | None:
  """Next ladder step above ``stake``, or None at 12."""
  idx = LADDER.index(stake)
  return None if idx + 1 >= len(LADDER) else LADDER[idx + 1]


@dataclasses.dataclass(frozen=True)
class Deal:
  """A scripted deal: ``hands[seat]`` is that seat's three cards, in order."""

  hands: tuple[tuple[str, str, str], ...]
  vira: str

  def validate(self, num_players: int) -> None:
    if len(self.hands) != num_players:
      raise ValueError(f"Deal has {len(self.hands)} hands, expected {num_players}")
    seen: set[str] = set()
    for hand in self.hands:
      if len(hand) != 3:
        raise ValueError("Each hand must have exactly 3 cards")
      for card in hand:
        if not is_card(card):
          raise ValueError(f"Invalid card {card!r}")
        if card in seen:
          raise ValueError(f"Duplicate card {card}")
        seen.add(card)
    if not is_card(self.vira) or self.vira in seen:
      raise ValueError(f"Invalid vira {self.vira!r}")


def resolve_trick(plays: Sequence[tuple[int, str]], vira: str) -> tuple[str | None, int | None]:
  """Resolve one trick (§5; same-team tie goes to earliest tied player); ``(None, None)`` for parda."""
  best = max(strength(card, vira) for _, card in plays)
  top = [(seat, card) for seat, card in plays if strength(card, vira) == best]
  if len({team_of(seat) for seat, _ in top}) > 1:
    return None, None
  return team_of(top[0][0]), top[0][0]


def hand_winner(results: Sequence[str | None], mao_team: str) -> str | None:
  """Winner of the hand given trick results so far, or None if undecided (§6)."""
  n = len(results)
  if n < 2:
    return None
  r0 = results[0]
  if r0 is None:
    return next((r for r in results[1:] if r is not None), mao_team if n == 3 else None)
  r1 = results[1]
  if r1 is None or r1 == r0:
    return r0
  return (results[2] or r0) if n == 3 else None


# ----------------------------------------------------------------------- match

class TrucoMatch:
  """One full Truco match (see module docstring)."""

  def __init__(
      self,
      seed: int,
      num_players: int = 4,
      *,
      target: int = 12,
      initial_scores: dict[str, int] | None = None,
      scripted_deals: Iterable[Deal] | None = None,
  ):
    if num_players not in (2, 4, 6):
      raise ValueError("num_players must be 2, 4 or 6")
    self.seed = int(seed)
    self.num_players = num_players
    self.target = target
    self.scores: dict[str, int] = {"A": 0, "B": 0}
    if initial_scores:
      self.scores.update({k: int(v) for k, v in initial_scores.items()})
    self._scripted_deals = list(scripted_deals or [])
    for d in self._scripted_deals:
      d.validate(num_players)
    self._fallback_rng = random.Random(f"truco:{self.seed}:fallback")

    self.events: list[dict[str, Any]] = []
    self.hand_history: list[dict[str, Any]] = []
    self.talk: list[dict[str, Any]] = []
    self.phase = PHASE_TERMINAL
    self.hand_index = -1
    self.dealer = num_players - 1  # Seat N-1 deals the first hand (§3).
    self.winner: str | None = None

    self.mao = 0
    self.vira = ""
    self.manilha_rank = ""
    self.hand_type = HAND_NORMAL
    self._dealt: dict[int, tuple[str, str, str]] = {}
    self._hands: dict[int, list[str]] = {}
    self._positions: dict[int, list[int]] = {}
    self.stake = 1
    self.raise_right: set[str] = {"A", "B"}
    self.pending_call: dict[str, Any] | None = None
    self.trick_index = 0
    self.trick_leader = 0
    self.trick_plays: list[tuple[int, str]] = []
    self.trick_results: list[dict[str, Any]] = []
    self.plays: list[dict[str, Any]] = []
    self.turn_seat = 0
    self.onze_team: str | None = None
    self.onze_decider: int | None = None
    self.onze_revealed: dict[int, tuple[str, ...]] = {}

    self._log("match_start", seed=self.seed, num_players=num_players,
              target=target, scores=dict(self.scores))
    self._maybe_end_match_or_deal()

  def _log(self, event_type: str, **fields: Any) -> None:
    self.events.append({"i": len(self.events), "type": event_type, "hand": self.hand_index, **fields})

  def serialize_events(self) -> str:
    """JSON Lines, deterministic key order."""
    return "".join(canonical_json(e) + "\n" for e in self.events)

  def _deal_for_hand(self, hand_index: int) -> Deal:
    if hand_index < len(self._scripted_deals):
      return self._scripted_deals[hand_index]
    rng = random.Random(f"truco:{self.seed}:hand:{hand_index}")
    deck = make_deck()
    rng.shuffle(deck)
    order = [(self.mao + i) % self.num_players for i in range(self.num_players)]
    by_seat = {seat: tuple(deck[3 * i : 3 * i + 3]) for i, seat in enumerate(order)}
    return Deal(hands=tuple(by_seat[s] for s in range(self.num_players)),  # type: ignore[arg-type]
                vira=deck[3 * self.num_players])

  def _maybe_end_match_or_deal(self) -> None:
    for team in TEAMS:
      if self.scores[team] >= self.target:
        self.winner = team
        self.phase = PHASE_TERMINAL
        self._log("match_end", winner=team, scores=dict(self.scores),
                  hands_played=len(self.hand_history))
        return
    self._start_hand()

  def _start_hand(self) -> None:
    n = self.num_players
    self.hand_index += 1
    if self.hand_index > 0:
      self.dealer = (self.dealer + 1) % n
    self.mao = (self.dealer + 1) % n
    deal = self._deal_for_hand(self.hand_index)
    self.vira = deal.vira
    self.manilha_rank = manilha_rank(self.vira)
    self._dealt = {s: tuple(deal.hands[s]) for s in range(n)}
    self._hands = {s: list(deal.hands[s]) for s in range(n)}
    self._positions = {s: [1, 2, 3] for s in range(n)}
    self.stake = 1
    self.raise_right = {"A", "B"}
    self.pending_call = None
    self.trick_index = 0
    self.trick_leader = self.mao
    self.trick_plays = []
    self.trick_results = []
    self.plays = []
    self.turn_seat = self.mao
    self.onze_team = None
    self.onze_decider = None
    self.onze_revealed = {}

    a11, b11 = self.scores["A"] == self.target - 1, self.scores["B"] == self.target - 1
    self.hand_type = (HAND_MAO_DE_FERRO if a11 and b11
                      else HAND_MAO_DE_ONZE if a11 or b11 else HAND_NORMAL)
    self._log(
        "hand_start", dealer=self.dealer, mao=self.mao, vira=self.vira,
        manilha_rank=self.manilha_rank,
        hands={str(s): list(self._dealt[s]) for s in range(n)},
        hand_type=self.hand_type, scores=dict(self.scores),
    )
    if self.hand_type == HAND_MAO_DE_FERRO:
      self.stake = 1
      self.phase = PHASE_PLAY
      self._log("mao_de_ferro", stake=1)
    elif self.hand_type == HAND_MAO_DE_ONZE:
      self.onze_team = "A" if a11 else "B"
      # Mão-side decider: first player of that team in play order from the mão.
      self.onze_decider = next(
          (self.mao + i) % n for i in range(n) if team_of((self.mao + i) % n) == self.onze_team)
      self.onze_revealed = {s: self._dealt[s] for s in range(n) if team_of(s) == self.onze_team}
      self.phase = PHASE_MAO_DE_ONZE
      self._log("mao_de_onze", team=self.onze_team, decider=self.onze_decider)
    else:
      self.phase = PHASE_PLAY

  @property
  def raises_allowed(self) -> bool:
    return self.hand_type == HAND_NORMAL and self.stake < LADDER[-1]

  def is_terminal(self) -> bool:
    return self.phase == PHASE_TERMINAL

  def current_actor(self) -> int:
    if self.phase == PHASE_TERMINAL:
      return TERMINAL_PLAYER
    if self.phase == PHASE_MAO_DE_ONZE:
      assert self.onze_decider is not None
      return self.onze_decider
    if self.phase == PHASE_RAISE_RESPONSE:
      assert self.pending_call is not None
      return int(self.pending_call["responder_seat"])
    return self.turn_seat

  def returns(self) -> dict[str, float]:
    if self.winner is None:
      return {"A": 0.0, "B": 0.0}
    return {t: (1.0 if t == self.winner else -1.0) for t in TEAMS}

  def legal_actions(self, seat: int) -> list[str]:
    """Exact action strings legal for ``seat`` right now (§13)."""
    if self.phase == PHASE_TERMINAL or seat != self.current_actor():
      return []
    if self.phase == PHASE_MAO_DE_ONZE:
      return ["MAO_PLAY", "MAO_FORFEIT"]
    if self.phase == PHASE_RAISE_RESPONSE:
      assert self.pending_call is not None
      actions = ["ACCEPT", "DECLINE"]
      if next_stake(int(self.pending_call["value"])) is not None:
        actions.append("RAISE")
      return actions
    items = self._positions[seat] if self.hand_type == HAND_MAO_DE_FERRO else self._hands[seat]
    actions = [f"PLAY {x}" for x in items]
    if self.raises_allowed and team_of(seat) in self.raise_right:
      if (nxt := next_stake(self.stake)) is not None:
        actions.append(RAISE_NAME_BY_VALUE[nxt])
    actions.append("FOLD")
    return actions

  def random_legal_action(self, seat: int) -> str:
    """Uniformly random legal action from the seed-derived fallback stream."""
    legal = self.legal_actions(seat)
    if not legal:
      raise IllegalActionError(f"Seat {seat} has no legal actions now")
    return self._fallback_rng.choice(legal)

  def apply_action(self, seat: int, action: str, talk: str | None = None) -> None:
    """Apply ``action`` for ``seat``; optional public table talk (§11)."""
    legal = self.legal_actions(seat)
    if action not in legal:
      raise IllegalActionError(
          f"Action {action!r} is not legal for seat {seat} "
          f"(actor={self.current_actor()}, legal={legal})")
    talk_text = self._record_talk(seat, talk)
    self._log("action", seat=seat, action=action, talk=talk_text,
              phase=self.phase, trick=self.trick_index)
    if self.phase == PHASE_MAO_DE_ONZE:
      self._apply_mao_de_onze(seat, action)
    elif self.phase == PHASE_RAISE_RESPONSE:
      self._apply_raise_response(seat, action)
    elif action == "FOLD":
      self._end_hand(other_team(team_of(seat)), self.stake, reason="fold", by_seat=seat)
    elif action in RAISE_VALUE_BY_NAME:
      self._call_raise(seat, RAISE_VALUE_BY_NAME[action])
    else:
      assert action.startswith("PLAY ")
      self._play(seat, action[5:])

  def _record_talk(self, seat: int, talk: str | None) -> str | None:
    text = "" if talk is None else str(talk).strip()
    if not text:
      return None
    if len(text) > TALK_MAX_CHARS:
      self._log("talk_truncated", seat=seat, original_length=len(text))
      text = text[:TALK_MAX_CHARS]
    self.talk.append({"hand": self.hand_index, "trick": self.trick_index,
                      "seat": seat, "text": text})
    return text

  def _apply_mao_de_onze(self, seat: int, action: str) -> None:
    assert self.onze_team is not None
    if action == "MAO_FORFEIT":
      self._log("mao_de_onze_decision", seat=seat, decision="forfeit")
      self._end_hand(other_team(self.onze_team), 1, reason="mao_de_onze_forfeit", by_seat=seat)
      return
    self._log("mao_de_onze_decision", seat=seat, decision="play")
    self.stake = 3
    self.phase = PHASE_PLAY

  def _call_raise(self, seat: int, value: int) -> None:
    team = team_of(seat)
    self.pending_call = {
        "name": RAISE_NAME_BY_VALUE[value], "value": value,
        "caller_seat": seat, "calling_team": team,
        "responder_seat": (seat + 1) % self.num_players, "pre_call_stake": self.stake,
    }
    self.phase = PHASE_RAISE_RESPONSE
    self._log("raise_called", seat=seat, team=team, name=self.pending_call["name"], value=value,
              pre_call_stake=self.stake, responder_seat=self.pending_call["responder_seat"])

  def _apply_raise_response(self, seat: int, action: str) -> None:
    assert self.pending_call is not None
    call = self.pending_call
    if action == "DECLINE":
      self._log("raise_declined", seat=seat, team=team_of(seat),
                name=call["name"], points=call["pre_call_stake"])
      self.pending_call = None
      self._end_hand(str(call["calling_team"]), int(call["pre_call_stake"]),
                     reason="decline", by_seat=seat)
      return
    # ACCEPT and RAISE both accept the pending call (§7.3).
    self.stake = int(call["value"])
    self.raise_right = {team_of(seat)}
    self._log("raise_accepted", seat=seat, team=team_of(seat),
              name=call["name"], stake=self.stake, raise_right=sorted(self.raise_right))
    self.pending_call = None
    if action == "ACCEPT":
      self.phase = PHASE_PLAY
      return
    nxt = next_stake(self.stake)
    assert nxt is not None
    self._call_raise(seat, nxt)

  def _play(self, seat: int, what: str) -> None:
    extra: dict[str, Any] = {}
    if self.hand_type == HAND_MAO_DE_FERRO:
      pos = int(what)
      self._positions[seat].remove(pos)
      card = self._dealt[seat][pos - 1]
      extra["position"] = pos
    else:
      card = what
    self._hands[seat].remove(card)
    self._log("card_played", seat=seat, card=card, trick=self.trick_index, **extra)
    self.plays.append({"trick": self.trick_index, "seat": seat, "card": card, **extra})
    self.trick_plays.append((seat, card))
    if len(self.trick_plays) == self.num_players:
      self._finish_trick()
    else:
      self.turn_seat = (seat + 1) % self.num_players

  def _finish_trick(self) -> None:
    winner_team, winner_seat = resolve_trick(self.trick_plays, self.vira)
    result = {
        "trick": self.trick_index, "leader": self.trick_leader,
        "plays": [{"seat": s, "card": c} for s, c in self.trick_plays],
        "winner_team": winner_team, "winner_seat": winner_seat,
    }
    self.trick_results.append(result)
    self._log("trick_result", **result)
    if (hw := hand_winner([r["winner_team"] for r in self.trick_results], team_of(self.mao))) is not None:
      self._end_hand(hw, self.stake, reason="tricks")
      return
    if self.trick_index == 2:
      raise AssertionError("Three tricks played without a decision")
    self.trick_index += 1
    if winner_seat is not None:
      self.trick_leader = winner_seat
    self.trick_plays = []
    self.turn_seat = self.trick_leader

  def _end_hand(self, winner_team: str, points: int, *, reason: str,
                by_seat: int | None = None) -> None:
    self.scores[winner_team] += points
    record = {
        "hand": self.hand_index, "hand_type": self.hand_type, "dealer": self.dealer,
        "mao": self.mao, "manilha_rank": self.manilha_rank, "winner_team": winner_team,
        "points": points, "reason": reason, "by_seat": by_seat, "final_stake": self.stake,
        "tricks": [r["winner_team"] for r in self.trick_results], "scores": dict(self.scores),
    }
    self.hand_history.append(record)
    self._log("hand_result", **{k: v for k, v in record.items() if k != "hand"})
    self.pending_call = None
    self._maybe_end_match_or_deal()

  def observation(self, seat: int) -> dict[str, Any]:
    """Everything ``seat`` may see right now per §12 — and nothing more."""
    if not 0 <= seat < self.num_players:
      raise ValueError(f"Bad seat {seat}")
    team = team_of(seat)
    obs: dict[str, Any] = {
        "seat": seat, "team": team, "num_players": self.num_players,
        "partner_seats": [s for s in range(self.num_players) if team_of(s) == team and s != seat],
        "phase": self.phase, "terminal": self.is_terminal(), "winner": self.winner,
        "scores": dict(self.scores), "target": self.target,
        "hand_index": self.hand_index, "hand_type": self.hand_type,
        "dealer": self.dealer, "mao": self.mao, "vira": self.vira,
        "manilha_rank": self.manilha_rank,
        "strength_order": describe_strength_order(self.vira) if self.vira else "",
        "stake": self.stake, "pending_call": copy.deepcopy(self.pending_call),
        "raise_right": sorted(self.raise_right), "raises_allowed": self.raises_allowed,
        "trick_index": self.trick_index, "trick_leader": self.trick_leader,
        "current_trick": [{"seat": s, "card": c} for s, c in self.trick_plays],
        "plays": copy.deepcopy(self.plays),
        "trick_results": copy.deepcopy(self.trick_results),
        "to_act": self.current_actor(),
        "talk": copy.deepcopy(self.talk),
        "hand_history": copy.deepcopy(self.hand_history),
        "legal_actions": self.legal_actions(seat),
        "hand": None, "blind_positions": None,
    }
    if self.is_terminal():
      return obs
    if self.hand_type == HAND_MAO_DE_FERRO:
      obs["blind_positions"] = list(self._positions[seat])
    else:
      obs["hand"] = list(self._hands[seat])
    if self.hand_type == HAND_MAO_DE_ONZE and team == self.onze_team:
      partner_cards = {str(s): list(c) for s, c in self.onze_revealed.items() if s != seat}
      if self.phase == PHASE_MAO_DE_ONZE:
        obs["partner_hand"] = partner_cards
        obs["mao_de_onze_decider"] = self.onze_decider
      else:
        obs["partner_hand_at_deal"] = partner_cards
    return obs

  def hidden_cards(self, seat: int) -> set[str]:
    """Cards that ``seat`` is NOT entitled to see right now."""
    if self.is_terminal():
      return set()
    dealt = {c for s in range(self.num_players) for c in self._dealt[s]} | {self.vira}
    visible = {self.vira} | {p["card"] for p in self.plays}
    if self.hand_type != HAND_MAO_DE_FERRO:
      visible.update(self._hands[seat])
    if self.hand_type == HAND_MAO_DE_ONZE and team_of(seat) == self.onze_team:
      for cards in self.onze_revealed.values():
        visible.update(cards)
    return (dealt - visible) | (set(make_deck()) - dealt)
