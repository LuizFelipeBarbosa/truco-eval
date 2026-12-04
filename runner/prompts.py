"""What a seat is told: rules text, observation rendering, LLM prompts, and decision prompts.

All text shown to a model is built solely from ``TrucoMatch.observation(seat)``
and the legal action list. Changing the rules, templates, or decision prompts
starts a new benchmark version for that track.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from truco import (
    HAND_MAO_DE_FERRO,
    HAND_MAO_DE_ONZE,
    PHASE_MAO_DE_ONZE,
    PHASE_RAISE_RESPONSE,
    RAISE_NAMES,
    RAISE_VALUE_BY_NAME,
)

# ------------------------------------------------------------------ rules text

RULES_FOR_MODELS = """Truco Paulista — Benchmark Rules

This is the complete rule set used by the benchmark. It contains no strategy advice.

Parameters fixed for this benchmark: 40-card deck, target 12, ladder 1-3-6-9-12, no envido, no flor, mão de onze as in §9, free-text table talk as in §11.

1. Players and teams
- The game is played by N ∈ {2, 4, 6} players in seats numbered 0 … N−1. The benchmark default is N = 4.
- Seats alternate teams: even seats are Team A, odd seats are Team B. With N = 4, seats 0 and 2 are partners, seats 1 and 3 are partners. With N = 2 each player is their own team.
- Play proceeds in seat order: after seat i, seat (i + 1) mod N acts.
- Partners share a score. A team wins or loses together.

2. The deck
40 cards: ranks 4, 5, 6, 7, Q, J, K, A, 2, 3 in each of the four suits ♣ ♥ ♠ ♦. There are no 8s, 9s, 10s, or jokers.

3. The deal
- One player is the dealer. The dealer rotates by one seat after every hand. Seat N−1 deals the first hand.
- The player after the dealer is the mão (first player). The mão plays first in trick 1.
- Each player receives 3 cards, face down, seen only by that player.
- One further card is turned face up: the vira. It is visible to everyone and belongs to no one.
- The remaining cards are not used in this hand.

4. Card strength
4.1 Manilhas
The cyclic rank order is: 4 → 5 → 6 → 7 → Q → J → K → A → 2 → 3 → (back to 4).
The rank immediately after the vira's rank in this cycle is the manilha rank. All four cards of that rank are manilhas, the strongest cards of the hand.
Vira rank → Manilha rank: 4→5, 5→6, 6→7, 7→Q, Q→J, J→K, K→A, A→2, 2→3, 3→4.
Manilhas are ranked among themselves by suit: ♣ (clubs) > ♥ (hearts) > ♠ (spades) > ♦ (diamonds). The club manilha is the single strongest card of the hand.
4.2 All other cards
Below the manilhas, cards rank by rank only — suit does not matter and equal ranks tie:
3 > 2 > A > K > J > Q > 7 > 6 > 5 > 4
Note that J beats Q. The manilha rank is removed from this list for the hand (e.g., if the vira is K, every A is a manilha and no A appears in the ordinary list).
4.3 Full order, example
Vira = 7. Manilha rank = Q. Strength from highest to lowest:
Q♣ > Q♥ > Q♠ > Q♦ > 3 > 2 > A > K > J > 7 > 6 > 5 > 4
Here the four 3s tie with each other, the four 2s tie with each other, and so on.

5. Playing a trick
- A hand consists of up to 3 tricks.
- In each trick every player plays one card face up, in seat order, starting with the trick's leader. There is no obligation to follow suit or to beat the previous card: any card in hand may be played.
- The trick is won by the team that played the strongest card.
- If the strongest card is tied — the same rank played by players on both teams, and no stronger card was played — the trick is a parda (draw). Ties between two players on the same team are not a parda; that team simply wins the trick.
- The leader of trick 1 is the mão. The leader of each later trick is the player who played the winning card of the previous trick. After a parda, the leader of the previous trick leads again.

6. Winning the hand
Let r₁, r₂, r₃ be the results of the three tricks (Team A, Team B, or parda).
- A team that wins two tricks wins the hand. If the same team wins tricks 1 and 2, the hand ends immediately; trick 3 is not played.
- If trick 1 is a parda, the hand is won by whichever team wins the first later trick that is not a parda, and the hand ends at that trick. If all three tricks are pardas, the mão's team wins the hand.
- If trick 1 has a winner and trick 2 is a parda, the winner of trick 1 wins the hand immediately; trick 3 is not played.
- If tricks 1 and 2 are won by different teams, trick 3 decides. If trick 3 is a parda, the winner of trick 1 wins the hand.

7. Stakes and Truco
7.1 The stake
Every hand starts with a stake of 1 point. The stake can be raised along the fixed ladder: 1 → 3 → 6 → 9 → 12
The raises are called, in order, Truco (to 3), Seis (to 6), Nove (to 9), and Doze (to 12). Nothing above 12 exists.
7.2 Calling a raise
- A player may call a raise only on their own turn, before playing a card, and only if their team currently holds the right to raise (§7.4).
- A raise may be called in any trick, including trick 3, and at any point in the hand where the player is to act.
- When a raise is called, play stops and the other team must respond before any card is played.
7.3 Responding to a raise
The responding team's player who is next to act in seat order gives one of three responses:
- Accept: the stake becomes the raised amount. The caller then plays their card (or acts) as normal. The right to raise passes to the accepting team.
- Decline: the hand ends immediately. The calling team scores the stake as it was before the call (1 if Truco was declined, 3 if Seis was declined, 6 if Nove was declined, 9 if Doze was declined).
- Raise back: this counts as accepting and immediately calling the next step of the ladder (e.g., answering Truco with Seis). The original calling team must now respond to the new raise in the same way. Raising back is not possible when the current call is Doze.
7.4 The right to raise
- At the start of the hand both teams hold the right to raise.
- Whenever a raise is accepted (including by raising back), the right to raise belongs only to the team that accepted. The team whose raise was accepted cannot raise again until the opponents have raised and they have accepted in turn.
- At a stake of 12 no team may raise.
7.5 What the stake is worth
At the end of the hand, the winning team scores the current stake.

8. Folding
A player may fold on their own turn (including when responding to a raise, which counts as declining). Folding ends the hand and the opposing team scores the current stake. Partners cannot veto a fold.

9. Mão de onze (hand of eleven)
Checked at the start of every hand, after the deal:
- Exactly one team has 11 points. Before any card is played, the players of that team see each other's cards (this is the only time partners' cards are ever visible). That team's mão-side player then chooses:
  - Play: the hand is played for a fixed stake of 3. No raises may be called by either team; folding remains allowed.
  - Forfeit: the hand is not played and the opposing team scores 1 point.
- Both teams have 11 points (mão de ferro). The hand is played for a fixed stake of 1, no raises allowed, and no player sees their own cards: each player's three cards are held face down in positions 1, 2, 3 and are played by position. Each card is revealed when played. The hand is otherwise resolved normally. The winner of the hand wins the match.

10. Winning the match
Points accumulate across hands. The first team to reach 12 or more points at the end of a hand wins the match. Points never carry over past 12; the match simply ends.

11. Table talk
- On any turn, a player may say something to the table, at most 200 characters, together with their action or response.
- Everything said is heard by all players on both teams. There is no private channel.
- Talk has no effect on the rules: it cannot call, accept, decline, or fold. Only the explicit action does.
- Players may say anything, including false statements about their cards. Nothing said is verified.

12. What each player knows
At every decision a player knows:
- their own hand (except in mão de ferro);
- their partner's hand only during a mão de onze decision;
- the vira and therefore the manilha rank;
- every card played so far this hand and who played it;
- the result of every completed trick;
- the current stake, any pending call, which team holds the right to raise;
- both teams' scores, who dealt, who is mão, and whose turn it is;
- all table talk so far;
- the list of actions legal for them right now.
Players never see the unused cards, the opponents' hands, or (outside mão de onze) their partner's hand.

14. Worked examples
Example A — manilhas and a parda. Vira = A, so 2s are manilhas (and A is an ordinary card this hand). Trick 1: seat 0 plays 3♠, seat 1 plays 3♦, seat 2 plays K♣, seat 3 plays 7♥. The strongest cards are the two 3s, played by seat 0 (Team A) and seat 1 (Team B): parda. Seat 0 leads trick 2 again. Trick 2: seat 0 plays 2♦ (manilha), seat 1 plays 2♣ (manilha, clubs), seat 2 plays A♥ (ordinary A), seat 3 plays 4♣. Strongest card: 2♣ by seat 1 → Team B wins trick 2 and, because trick 1 was a parda, Team B wins the hand. Trick 3 is not played.
Example B — declined Truco. Stake 1. On seat 2's turn in trick 1, seat 2 calls Truco. Seat 3 is the next opponent to act and answers Decline. The hand ends; Team A scores 1 (the stake before the call).
Example C — raise back. Stake 1. Seat 1 calls Truco. Seat 2 answers Seis (raise back). Seat 3 (Team B) must respond: Accept. Stake is now 6, the right to raise belongs to Team B, and seat 1 plays their card. Later in the hand seat 3 may call Nove; seat 0 or 2 may not.
Example D — tricks split, third decides. Team A wins trick 1, Team B wins trick 2, trick 3 is a parda. Team A wins the hand (winner of trick 1).
Example E — mão de onze. Team A has 11, Team B has 6. After the deal, seats 0 and 2 see each other's cards. Seat 0 chooses Play: the hand is worth 3, nobody may raise. If Team A wins the hand they reach 14 → match over, Team A wins. If seat 0 had chosen Forfeit, Team B would score 1 (now 7) and the next hand would be dealt.

15. Quick reference
- Deck: 40 cards: 4 5 6 7 Q J K A 2 3 × ♣ ♥ ♠ ♦
- Cards per player: 3
- Manilha: rank after the vira in 4→5→6→7→Q→J→K→A→2→3→4; suits ♣ > ♥ > ♠ > ♦
- Other cards: 3 > 2 > A > K > J > Q > 7 > 6 > 5 > 4; suits irrelevant; equal ranks tie
- Follow suit: never required
- Hand: best of 3 tricks; parda rules in §6
- Ladder: 1 → 3 (Truco) → 6 (Seis) → 9 (Nove) → 12 (Doze)
- Decline: callers score the pre-call stake
- Raise right: both teams at start; after an accept, only the accepting team
- Fold: opponents score current stake
- Mão de onze: one team at 11: see partner's cards, play for 3 or forfeit 1; both at 11: blind hand for 1
- Match: first to 12
- Talk: free text, public, unverified, no rule effect
"""


# ----------------------------------------------------------- observation render

TALK_LINES_FROM_EARLIER_HANDS = 10


def render_observation(obs: dict[str, Any]) -> str:
  """Render ``TrucoMatch.observation(seat)`` to text (uses only fields in ``obs``)."""
  n, seat, team = obs["num_players"], obs["seat"], obs["team"]
  partners = obs["partner_seats"]
  opponents = [s for s in range(n) if s % 2 != seat % 2]
  scores = obs["scores"]
  ht = obs["hand_type"]
  ht_desc = {
      HAND_MAO_DE_ONZE: "MÃO DE ONZE (fixed stake 3, no raises allowed).",
      HAND_MAO_DE_FERRO: "MÃO DE FERRO (blind hand, fixed stake 1, no raises; the winner wins the match).",
  }.get(ht, "normal.")
  lines = [
      "=== Truco match state ===",
      f"Score: Team A {scores['A']} – Team B {scores['B']} (first to {obs['target']} wins).",
      f"Hand #{obs['hand_index'] + 1}. Dealer: seat {obs['dealer']}. Mão (leads trick 1): seat {obs['mao']}.",
      f"You are seat {seat} (Team {team}). "
      + (f"Partner: seat {', '.join(map(str, partners))}. " if partners else "You have no partner. ")
      + f"Opponents: seats {', '.join(map(str, opponents))}.",
      f"Hand type: {ht_desc}",
      f"Vira: {obs['vira']}. Manilha rank: {obs['manilha_rank']}. Strength order this hand: {obs['strength_order']}.",
  ]
  if obs.get("hand") is not None:
    lines.append(f"Your hand: {', '.join(obs['hand']) if obs['hand'] else '(no cards left)'}.")
  elif obs.get("blind_positions") is not None:
    lines.append("Your cards are face down; you cannot see them. Remaining positions: "
                 f"{', '.join(map(str, obs['blind_positions']))}.")
  for s, cards in (obs.get("partner_hand") or {}).items():
    lines.append(f"Partner seat {s}'s hand (visible for the mão de onze decision): {', '.join(cards)}.")
  for s, cards in (obs.get("partner_hand_at_deal") or {}).items():
    lines.append(f"Partner seat {s}'s cards as dealt (seen during the mão de onze decision): {', '.join(cards)}.")

  call = obs.get("pending_call")
  stake_line = f"Stake: {obs['stake']}." + (
      f" PENDING CALL: {call['name']} (to {call['value']}) by seat {call['caller_seat']} "
      f"(Team {call['calling_team']}); seat {call['responder_seat']} must respond."
      if call else " No pending call."
  )
  if obs["raises_allowed"]:
    rr = obs["raise_right"]
    stake_line += " Right to raise: " + (", ".join(f"Team {t}" for t in rr) if rr else "nobody") + "."
  else:
    stake_line += " Raises are not allowed in this hand."
  lines.append(stake_line)

  lines.append("Tricks this hand:")
  any_trick = False
  for tr in obs["trick_results"]:
    any_trick = True
    plays = ", ".join(f"seat {p['seat']} {p['card']}" for p in tr["plays"])
    res = ("PARDA (draw)" if tr["winner_team"] is None
           else f"Team {tr['winner_team']} wins (seat {tr['winner_seat']})")
    lines.append(f"  Trick {tr['trick'] + 1} (leader seat {tr['leader']}): {plays} → {res}")
  if not obs["terminal"] and obs["phase"] != PHASE_MAO_DE_ONZE:
    cur = obs["current_trick"]
    played = ", ".join(f"seat {p['seat']} {p['card']}" for p in cur) if cur else "no cards yet"
    lines.append(f"  Trick {obs['trick_index'] + 1} (in progress, leader seat {obs['trick_leader']}): {played}")
    any_trick = True
  if not any_trick:
    lines.append("  (none yet)")

  if hh := obs["hand_history"]:
    parts = []
    for h in hh:
      how = h["reason"]
      if how == "tricks":
        how = "tricks " + "/".join("parda" if t is None else t for t in h["tricks"])
      elif how in ("fold", "decline"):
        how = f"{how} by seat {h['by_seat']}"
      parts.append(f"#{h['hand'] + 1} Team {h['winner_team']} +{h['points']} ({how})")
    lines.append("Previous hands: " + "; ".join(parts) + ".")
  else:
    lines.append("Previous hands: none.")

  talk = obs["talk"]
  current = [t for t in talk if t["hand"] == obs["hand_index"]]
  earlier = [t for t in talk if t["hand"] != obs["hand_index"]][-TALK_LINES_FROM_EARLIER_HANDS:]
  if current or earlier:
    lines.append("Table talk (public, unverified):")
    for t in earlier + current:
      lines.append(f"  [hand #{t['hand'] + 1}, trick {t['trick'] + 1}] seat {t['seat']}: \"{t['text']}\"")
  else:
    lines.append("Table talk: none so far.")
  lines.append(f"Seat to act: {obs['to_act']}.")
  return "\n".join(lines)


# ------------------------------------------------------------------ LLM prompts

SYSTEM_INSTRUCTION = (
    "You are playing the card game Truco Paulista in a benchmark. You control one seat. "
    "The complete rules follow; they are the only rules in force.\n\n"
    + RULES_FOR_MODELS
    + "\n\nResponse format (mandatory): reason briefly, then finish with these lines:\n"
    "Talk: <optional public message to the table, at most 200 characters; omit the line to say nothing>\n"
    "Final Answer: <exactly one legal action, copied verbatim from the legal action list>\n"
    "The Final Answer line must be the last line of your reply. Talk never counts as an action."
)

DECISION_TYPE_CARD_PLAY = "card_play"
DECISION_TYPE_RAISE_RESPONSE = "raise_response"
DECISION_TYPE_MAO_DE_ONZE = "mao_de_onze"
DECISION_TYPE_MAO_DE_FERRO = "mao_de_ferro"

_ANSWER_FORMAT = """Reason step by step, then end your reply with:
Talk: <optional message to the table, at most 200 characters, or omit this line>
Final Answer: <one action copied exactly from the legal action list>
{rethink_prompt}"""

CARD_PLAY_SITUATION = """{readable_state_str}

It is your turn, seat {seat} (Team {team}). You may play a card{raise_clause}, or fold.
The legal actions are exactly:
{legal_actions}"""
CARD_PLAY = CARD_PLAY_SITUATION + "\n\n" + _ANSWER_FORMAT

RAISE_RESPONSE_SITUATION = """{readable_state_str}

Seat {caller_seat} (Team {calling_team}) has called {call_name} (stake would become {call_value}). \
You, seat {seat} (Team {team}), must respond before any card is played: ACCEPT (stake becomes {call_value} and your team gains the right to raise), \
DECLINE (hand ends now, Team {calling_team} scores {pre_call_stake}){raise_back_clause}.
The legal actions are exactly:
{legal_actions}"""
RAISE_RESPONSE = RAISE_RESPONSE_SITUATION + "\n\n" + _ANSWER_FORMAT

MAO_DE_ONZE_SITUATION = """{readable_state_str}

MÃO DE ONZE: your team has 11 points. You, seat {seat}, decide for Team {team}. \
Both partners' cards are shown above. MAO_PLAY plays this hand for a fixed stake of 3 with no raises allowed (folding stays allowed); \
MAO_FORFEIT gives the opponents 1 point and deals the next hand.
The legal actions are exactly:
{legal_actions}"""
MAO_DE_ONZE = MAO_DE_ONZE_SITUATION + "\n\n" + _ANSWER_FORMAT

MAO_DE_FERRO_SITUATION = """{readable_state_str}

MÃO DE FERRO: both teams have 11 points. This hand is played blind for a stake of 1, no raises; the winner of the hand wins the match. \
You cannot see your cards. Choose a face-down position to play (each card is revealed when played), or fold.
The legal actions are exactly:
{legal_actions}"""
MAO_DE_FERRO = MAO_DE_FERRO_SITUATION + "\n\n" + _ANSWER_FORMAT

RETHINK = """
Your previous reply did not contain exactly one legal action, so it was rejected. Your previous reply was:
<<<
{generation}
>>>
Answer again now. The legal actions are exactly:
{legal_actions}
End with "Final Answer: X" where X is copied exactly from that list. If this reply is also illegal, a uniformly random legal action will be played for you."""

SITUATION_BY_DECISION_TYPE = {
    DECISION_TYPE_CARD_PLAY: CARD_PLAY_SITUATION,
    DECISION_TYPE_RAISE_RESPONSE: RAISE_RESPONSE_SITUATION,
    DECISION_TYPE_MAO_DE_ONZE: MAO_DE_ONZE_SITUATION,
    DECISION_TYPE_MAO_DE_FERRO: MAO_DE_FERRO_SITUATION,
}

TEMPLATE_BY_DECISION_TYPE = {
    DECISION_TYPE_CARD_PLAY: CARD_PLAY,
    DECISION_TYPE_RAISE_RESPONSE: RAISE_RESPONSE,
    DECISION_TYPE_MAO_DE_ONZE: MAO_DE_ONZE,
    DECISION_TYPE_MAO_DE_FERRO: MAO_DE_FERRO,
}


def decision_type_for(observation: dict[str, Any]) -> str:
  if observation["phase"] == PHASE_MAO_DE_ONZE:
    return DECISION_TYPE_MAO_DE_ONZE
  if observation["phase"] == PHASE_RAISE_RESPONSE:
    return DECISION_TYPE_RAISE_RESPONSE
  if observation["hand_type"] == HAND_MAO_DE_FERRO:
    return DECISION_TYPE_MAO_DE_FERRO
  return DECISION_TYPE_CARD_PLAY


def format_legal_actions(legal_actions: Sequence[str]) -> str:
  return "\n".join(f"- {a}" for a in legal_actions)


def prompt_substitutions(observation: dict[str, Any], legal_actions: Sequence[str],
                         readable_state_str: str) -> dict[str, Any]:
  """Substitutions for the template chosen by ``decision_type_for``."""
  raise_names = [a for a in legal_actions if a in RAISE_NAMES]
  subs: dict[str, Any] = {
      "readable_state_str": readable_state_str,
      "seat": observation["seat"],
      "team": observation["team"],
      "legal_actions": format_legal_actions(legal_actions),
      "raise_clause": (
          f", call {raise_names[0]} (raise the stake to {RAISE_VALUE_BY_NAME[raise_names[0]]})"
          if raise_names else ""
      ),
  }
  if call := observation.get("pending_call"):
    subs.update({
        "caller_seat": call["caller_seat"], "calling_team": call["calling_team"],
        "call_name": call["name"], "call_value": call["value"],
        "pre_call_stake": call["pre_call_stake"],
        "raise_back_clause": (
            ", or RAISE (accept and immediately raise to the next step)"
            if "RAISE" in legal_actions else ""
        ),
    })
  return subs


# ------------------------------------------------------------ decision prompts

QUESTION_NAME = "action"
RULES_STATE = "Rules of Truco Paulista (the only rules in force):\n" + RULES_FOR_MODELS
RULES_PLACEHOLDER = "<rules: decision_prompts.RULES_STATE>"
DECISION_INSTRUCTIONS = (
    "You control seat {seat} (Team {team}) in a game of Truco Paulista. "
    "Which legal action should you take now to maximize Team {team}'s chance "
    "of winning the match?"
)


def build_decision_state(observation: dict[str, Any], legal_actions: Sequence[str]) -> list[str]:
  """The decision request ``state``: the situation text first, then the rules."""
  readable = render_observation(observation)
  template = SITUATION_BY_DECISION_TYPE[decision_type_for(observation)]
  return [template.format(**prompt_substitutions(observation, legal_actions, readable)), RULES_STATE]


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
    return f"Fold: the hand ends now and the opponents score the current stake ({observation['stake']})."
  if action == "ACCEPT" and call:
    return f"Accept {call['name']}: the stake becomes {call['value']} and your team gains the right to raise."
  if action == "DECLINE" and call:
    return f"Decline: the hand ends now and Team {call['calling_team']} scores {call['pre_call_stake']}."
  if action == "RAISE" and call:
    step = RAISE_NAMES.index(call["name"]) + 1
    if step < len(RAISE_NAMES):
      name = RAISE_NAMES[step]
      return (f"Accept {call['name']} and immediately call {name} "
              f"(raise the stake to {RAISE_VALUE_BY_NAME[name]}).")
    return f"Accept {call['name']} and immediately raise to the next step."
  if action == "MAO_PLAY" and observation["phase"] == PHASE_MAO_DE_ONZE:
    return "Play this hand for a fixed stake of 3 with no raises allowed (folding stays allowed)."
  if action == "MAO_FORFEIT" and observation["phase"] == PHASE_MAO_DE_ONZE:
    return "Forfeit: the opponents score 1 point and the next hand is dealt."
  return None


def build_decision_questions(observation: dict[str, Any],
                             legal_actions: Sequence[str]) -> dict[str, dict[str, Any]]:
  """The decision request ``questions``: one ``choice`` over the legal actions."""
  return {
      QUESTION_NAME: {
          "type": "choice",
          "instructions": DECISION_INSTRUCTIONS.format(
              seat=observation["seat"], team=observation["team"]),
          "criteria": {a: describe_action(observation, a) for a in legal_actions},
      },
  }


def decision_prompt_text(state: Sequence[str], questions: dict[str, dict[str, Any]]) -> str:
  """Everything a decision request sends, as one text (for logging and isolation checks)."""
  parts = [RULES_PLACEHOLDER if part == RULES_STATE else part for part in state]
  for name, question in questions.items():
    parts.append(f"Question {name} ({question['type']}): {question['instructions']}")
    parts.append(json.dumps(question.get("criteria"), ensure_ascii=False, indent=2))
  return "\n\n".join(parts)
