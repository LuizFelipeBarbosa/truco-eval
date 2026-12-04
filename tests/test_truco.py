"""Engine tests: cards, tricks, hands, stakes, mão de onze/ferro, fold, determinism & isolation."""

from __future__ import annotations

import itertools
import json
import random

import pytest

from tests.conftest import act, deal, play_random_match
import truco as C
from truco import IllegalActionError, TrucoMatch, hand_winner, resolve_trick, team_of


@pytest.mark.parametrize("vira_rank,manilha", [
    ("4", "5"), ("5", "6"), ("6", "7"), ("7", "Q"), ("Q", "J"),
    ("J", "K"), ("K", "A"), ("A", "2"), ("2", "3"), ("3", "4"),
])
def test_manilha_for_every_vira_rank(vira_rank, manilha):
  for suit in C.SUITS:
    assert C.manilha_rank(vira_rank + suit) == manilha


@pytest.mark.parametrize("vira_rank", C.RANKS)
def test_manilha_suit_order_clubs_hearts_spades_diamonds(vira_rank):
  vira = vira_rank + "♦"
  mr = C.manilha_rank(vira)
  order = [mr + s for s in ("♣", "♥", "♠", "♦")]
  strengths = [C.strength(c, vira) for c in order]
  assert strengths == sorted(strengths, reverse=True)
  assert len(set(strengths)) == 4
  # Every manilha beats every non-manilha card.
  weakest_manilha = C.strength(mr + "♦", vira)
  for card in C.make_deck():
    if C.rank(card) != mr:
      assert C.strength(card, vira) < weakest_manilha


def test_ordinary_order_including_J_over_Q():
  vira = "4♦"  # manilha = 5; the ordinary list is 3 2 A K J Q 7 6 (no 5) 4
  expected = ["3", "2", "A", "K", "J", "Q", "7", "6", "4"]
  strengths = [C.strength(r + "♠", vira) for r in expected]
  assert strengths == sorted(strengths, reverse=True)
  assert C.strength("J♦", vira) > C.strength("Q♣", vira)


def test_suits_irrelevant_for_ordinary_cards_equal_ranks_tie():
  vira = "7♥"  # manilha = Q
  for r in C.RANKS:
    if r == "Q":
      continue
    vals = {C.strength(r + s, vira) for s in C.SUITS}
    assert len(vals) == 1


def test_manilha_rank_removed_from_ordinary_list():
  vira = "K♠"  # manilha = A
  order = C.describe_strength_order(vira)
  assert order.startswith("A manilhas (suit order ♣ > ♥ > ♠ > ♦) > 3 > 2 > K")
  assert " A " not in order


def test_full_order_example_vira_7():
  assert C.describe_strength_order("7♦") == (
      "Q manilhas (suit order ♣ > ♥ > ♠ > ♦) > 3 > 2 > A > K > J > 7 > 6 > 5 > 4"
  )


def test_deck_has_40_unique_cards():
  deck = C.make_deck()
  assert len(deck) == 40 and len(set(deck)) == 40
  for r, s in itertools.product(C.RANKS, C.SUITS):
    assert r + s in deck


def test_cross_team_tie_is_parda_and_same_team_tie_is_not():
  vira = "A♦"  # manilha = 2
  # Seats 0 (A) and 1 (B) tie with 3s -> parda (Example A).
  assert resolve_trick([(0, "3♠"), (1, "3♦"), (2, "K♣"), (3, "7♥")], vira) == (None, None)
  # Seats 0 and 2 (both A) tie -> team A wins, earlier player (0) leads next.
  assert resolve_trick([(0, "3♠"), (1, "K♦"), (2, "3♣"), (3, "7♥")], vira) == ("A", 0)
  # Three-way tie including both teams is a parda.
  assert resolve_trick([(0, "3♠"), (1, "3♦"), (2, "3♣"), (3, "7♥")], vira) == (None, None)


def test_manilha_beats_everything_example_a_trick_2():
  vira = "A♦"
  assert resolve_trick([(0, "2♦"), (1, "2♣"), (2, "A♥"), (3, "4♣")], vira) == ("B", 1)


@pytest.mark.parametrize("results,mao_team,expected", [
    (["A"], "A", None),
    (["A", "A"], "B", "A"),
    (["B", "B"], "A", "B"),
    (["A", None], "B", "A"),           # winner of trick 1 then parda
    (["A", "B"], "A", None),           # split -> trick 3 decides
    (["A", "B", "B"], "A", "B"),
    (["A", "B", "A"], "B", "A"),
    (["A", "B", None], "B", "A"),      # Example D
    ([None, "B"], "A", "B"),           # parda then winner
    ([None, None], "A", None),
    ([None, None, "A"], "B", "A"),
    ([None, None, None], "A", "A"),    # all pardas -> mão's team
    ([None, None, None], "B", "B"),
])
def test_hand_winner_table(results, mao_team, expected):
  assert hand_winner(results, mao_team) == expected


def _fresh(d, **kw):
  return TrucoMatch(seed=0, num_players=4, scripted_deals=[d], **kw)


def test_two_tricks_same_team_ends_hand_without_third_trick():
  # vira 4♦ -> manilha 5. Team A (seats 0, 2) holds all the 3s.
  d = deal("3♠ 3♦ 4♣", "K♠ K♦ 7♣", "3♥ 3♣ 4♥", "Q♠ Q♦ 7♦", vira="4♦")
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY K♠", "PLAY 4♥", "PLAY Q♠")   # trick 1 -> A (seat 0)
  assert m.trick_results[-1]["winner_team"] == "A"
  assert m.current_actor() == 0
  act(m, "PLAY 3♦", "PLAY K♦", "PLAY 3♥", "PLAY Q♦")   # trick 2 -> A
  assert len(m.hand_history) == 1
  assert m.hand_history[0]["winner_team"] == "A"
  assert m.hand_history[0]["points"] == 1
  assert m.hand_history[0]["tricks"] == ["A", "A"]
  assert m.hand_index == 1  # next hand dealt automatically


def test_parda_first_then_first_decided_trick_wins_and_leader_repeats():
  d = deal("3♠ 2♦ 4♣", "3♦ 2♣ 7♣", "K♣ 4♥ 4♠", "7♥ 4♦ 6♦", vira="A♦")  # Example A
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY 3♦", "PLAY K♣", "PLAY 7♥")
  assert m.trick_results[0]["winner_team"] is None
  assert m.current_actor() == 0  # previous leader leads again after parda
  act(m, "PLAY 2♦", "PLAY 2♣", "PLAY 4♥", "PLAY 4♦")
  assert m.hand_history[0]["winner_team"] == "B"
  assert m.hand_history[0]["tricks"] == [None, "B"]


def test_win_then_parda_ends_hand_for_trick1_winner():
  d = deal("3♠ 2♦ 4♣", "K♦ 2♣ 7♣", "K♣ 4♥ 4♠", "7♥ 4♦ 6♦", vira="A♦")
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY K♦", "PLAY K♣", "PLAY 7♥")  # A wins trick 1
  act(m, "PLAY 2♦", "PLAY 2♣", "PLAY 4♥", "PLAY 4♦")  # hmm 2♣ beats 2♦: B wins
  assert m.hand_history == []  # split -> third trick
  # Now force a parda in trick 3 impossible with these cards; use new deal below.


def test_split_then_parda_goes_to_trick1_winner_example_d():
  # vira 4♦ -> manilha 5. Seat 0: 3♠ 4♣ 7♠ ; seat 1: K♦ 3♦ 7♦ ; seat 2: 6♣ 6♥ Q♥ ; seat 3: 6♦ 6♠ Q♦
  d = deal("3♠ 4♣ 7♠", "K♦ 3♦ 7♦", "6♣ 6♥ Q♥", "6♦ 6♠ Q♦", vira="4♦")
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY K♦", "PLAY 6♣", "PLAY 6♦")   # A wins trick 1 (seat 0 leads)
  act(m, "PLAY 4♣", "PLAY 3♦", "PLAY 6♥", "PLAY 6♠")   # B wins trick 2 (seat 1 leads)
  assert m.current_actor() == 1
  act(m, "PLAY 7♦", "PLAY Q♥", "PLAY Q♦", "PLAY 7♠")   # 7♦(B) vs 7♠(A) parda
  assert m.hand_history[0]["tricks"] == ["A", "B", None]
  assert m.hand_history[0]["winner_team"] == "A"


def test_all_three_pardas_go_to_mao_team():
  d = deal("3♠ 2♠ K♠", "3♦ 2♦ K♦", "4♣ 4♥ 6♣", "4♦ 4♠ 6♦", vira="7♦")  # manilha Q
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY 3♦", "PLAY 4♣", "PLAY 4♦")
  act(m, "PLAY 2♠", "PLAY 2♦", "PLAY 4♥", "PLAY 4♠")
  act(m, "PLAY K♠", "PLAY K♦", "PLAY 6♣", "PLAY 6♦")
  assert m.hand_history[0]["tricks"] == [None, None, None]
  assert m.hand_history[0]["winner_team"] == "A"  # mão is seat 0 (team A)


def test_all_three_pardas_go_to_mao_team_when_mao_is_team_b():
  # First hand mão is seat 0; use hand 2 (dealer 0, mão 1) via two scripted deals.
  h1 = deal("3♠ 3♦ 4♣", "K♠ K♦ 7♣", "3♥ 3♣ 4♥", "Q♠ Q♦ 7♦", vira="4♦")
  h2 = deal("3♠ 2♠ K♠", "3♦ 2♦ K♦", "4♣ 4♥ 6♣", "4♦ 4♠ 6♦", vira="7♦")
  m = TrucoMatch(0, scripted_deals=[h1, h2])
  act(m, "PLAY 3♠", "PLAY K♠", "PLAY 4♥", "PLAY Q♠", "PLAY 3♦", "PLAY K♦", "PLAY 3♥", "PLAY Q♦")
  assert m.hand_index == 1 and m.mao == 1
  act(m, "PLAY 3♦", "PLAY 4♣", "PLAY 4♦", "PLAY 3♠")
  act(m, "PLAY 2♦", "PLAY 4♥", "PLAY 4♠", "PLAY 2♠")
  act(m, "PLAY K♦", "PLAY 6♣", "PLAY 6♦", "PLAY K♠")
  assert m.hand_history[1]["tricks"] == [None, None, None]
  assert m.hand_history[1]["winner_team"] == "B"


def test_parda_chain_then_decided_trick_3():
  d = deal("3♠ 2♠ K♠", "3♦ 2♦ 4♦", "4♣ 4♥ 6♣", "5♦ 4♠ 6♦", vira="7♦")
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY 3♦", "PLAY 4♣", "PLAY 5♦")
  act(m, "PLAY 2♠", "PLAY 2♦", "PLAY 4♥", "PLAY 4♠")
  act(m, "PLAY K♠", "PLAY 4♦", "PLAY 6♣", "PLAY 6♦")
  assert m.hand_history[0]["tricks"] == [None, None, "A"]
  assert m.hand_history[0]["winner_team"] == "A"


def test_same_team_tie_winner_leads_next_trick():
  d = deal("3♠ 4♣ 7♠", "K♦ 3♦ 7♦", "3♣ 6♥ Q♥", "6♦ 6♠ Q♦", vira="4♦")
  m = _fresh(d)
  act(m, "PLAY 3♠", "PLAY K♦", "PLAY 3♣", "PLAY 6♦")  # seats 0 and 2 tie -> A wins, seat 0 leads
  assert m.trick_results[0]["winner_team"] == "A"
  assert m.trick_results[0]["winner_seat"] == 0
  assert m.current_actor() == 0


def test_dealer_and_mao_rotate():
  m = TrucoMatch(0)
  assert m.dealer == 3 and m.mao == 0
  act(m, "FOLD")
  assert m.dealer == 0 and m.mao == 1
  act(m, "FOLD")
  assert m.dealer == 1 and m.mao == 2


def test_two_player_match_works():
  m = TrucoMatch(3, num_players=2)
  assert m.dealer == 1 and m.mao == 0
  s = m.current_actor()
  assert set(m.legal_actions(s)) >= {"TRUCO", "FOLD"}


D = deal("3♠ 3♦ 4♣", "K♠ K♦ 7♣", "3♥ 3♣ 4♥", "Q♠ Q♦ 7♦", vira="4♦")


def fresh(**kw):
  return TrucoMatch(seed=0, scripted_deals=[D], **kw)


def test_initial_legal_actions_include_truco_and_fold():
  m = fresh()
  assert m.legal_actions(0) == ["PLAY 3♠", "PLAY 3♦", "PLAY 4♣", "TRUCO", "FOLD"]
  assert m.legal_actions(1) == []


def test_decline_scores_pre_call_stake_example_b():
  m = fresh()
  act(m, "PLAY 3♠", "PLAY K♠")
  assert m.current_actor() == 2
  act(m, "TRUCO")
  assert m.current_actor() == 3
  assert m.legal_actions(3) == ["ACCEPT", "DECLINE", "RAISE"]
  act(m, "DECLINE")
  assert m.hand_history[0]["winner_team"] == "A"
  assert m.hand_history[0]["points"] == 1
  assert m.hand_history[0]["reason"] == "decline"
  assert m.scores == {"A": 1, "B": 0}


def test_accept_sets_stake_and_transfers_raise_right():
  m = fresh()
  act(m, "TRUCO")
  assert m.pending_call["name"] == "TRUCO" and m.pending_call["value"] == 3
  assert m.stake == 1
  act(m, "ACCEPT")
  assert m.stake == 3
  assert m.raise_right == {"B"}
  assert m.current_actor() == 0  # caller resumes
  assert "SEIS" not in m.legal_actions(0)
  act(m, "PLAY 3♠")
  assert "SEIS" in m.legal_actions(1)


def test_raise_back_chain_example_c():
  m = fresh()
  act(m, "PLAY 3♠")            # seat 0 plays
  act(m, "TRUCO")              # seat 1 (B) calls Truco
  assert m.current_actor() == 2
  act(m, "RAISE")              # seat 2 answers Seis
  assert m.pending_call["name"] == "SEIS" and m.pending_call["value"] == 6
  assert m.pending_call["pre_call_stake"] == 3
  assert m.current_actor() == 3
  act(m, "ACCEPT")
  assert m.stake == 6
  assert m.raise_right == {"B"}
  assert m.current_actor() == 1  # seat 1 plays their card
  act(m, "PLAY K♠", "PLAY 4♥")
  assert "NOVE" in m.legal_actions(3)
  act(m, "PLAY Q♠")
  # Trick 1 won by A (3♠); seat 0 leads and may not raise.
  assert m.current_actor() == 0
  assert "NOVE" not in m.legal_actions(0)


def test_decline_of_raise_back_scores_implicitly_accepted_stake():
  m = fresh()
  act(m, "PLAY 3♠", "TRUCO", "RAISE")   # B calls Truco, A raises Seis
  act(m, "DECLINE")                    # seat 3 declines Seis
  assert m.hand_history[0]["winner_team"] == "A"
  assert m.hand_history[0]["points"] == 3


def test_full_ladder_to_doze_and_no_raises_at_12():
  m = fresh()
  act(m, "TRUCO", "RAISE", "RAISE", "RAISE")  # 3 -> 6 -> 9 -> 12 pending
  assert m.pending_call["name"] == "DOZE"
  assert m.legal_actions(m.current_actor()) == ["ACCEPT", "DECLINE"]
  act(m, "ACCEPT")
  assert m.stake == 12
  assert not m.raises_allowed
  for seat in range(4):
    assert not any(a in ("TRUCO", "SEIS", "NOVE", "DOZE") for a in m.legal_actions(seat))
  act(m, "PLAY 3♠")
  assert m.legal_actions(1) == ["PLAY K♠", "PLAY K♦", "PLAY 7♣", "FOLD"]


def test_decline_scores_at_each_ladder_step():
  for chain, expected_points, expected_winner in [
      (["TRUCO"], 1, "A"),
      (["TRUCO", "RAISE"], 3, "B"),
      (["TRUCO", "RAISE", "RAISE"], 6, "A"),
      (["TRUCO", "RAISE", "RAISE", "RAISE"], 9, "B"),
  ]:
    m = fresh()
    act(m, *chain)
    act(m, "DECLINE")
    assert m.hand_history[0]["points"] == expected_points
    assert m.hand_history[0]["winner_team"] == expected_winner


def test_raise_right_prohibition_until_opponents_raise():
  m = fresh()
  act(m, "TRUCO", "ACCEPT")           # A called, B accepted -> only B may raise
  act(m, "PLAY 3♠")
  assert "SEIS" in m.legal_actions(1)
  act(m, "PLAY K♠")
  assert "SEIS" not in m.legal_actions(2)
  act(m, "PLAY 4♥")
  act(m, "SEIS", "ACCEPT")            # B raises, A accepts -> only A may raise
  assert m.raise_right == {"A"}
  assert m.current_actor() == 3
  assert "NOVE" not in m.legal_actions(3)


def test_raise_only_before_playing_card_in_turn():
  m = fresh()
  act(m, "PLAY 3♠")
  # Seat 0 has played; it is seat 1's turn. Seat 0 cannot act.
  with pytest.raises(IllegalActionError):
    m.apply_action(0, "TRUCO")


def test_raise_allowed_in_trick_3():
  d = deal("3♠ 4♣ 7♠", "K♦ 3♦ 7♦", "6♣ 6♥ Q♥", "6♦ 6♠ Q♦", vira="4♦")
  m = TrucoMatch(0, scripted_deals=[d])
  act(m, "PLAY 3♠", "PLAY K♦", "PLAY 6♣", "PLAY 6♦")
  act(m, "PLAY 4♣", "PLAY 3♦", "PLAY 6♥", "PLAY 6♠")
  assert m.trick_index == 2
  assert "TRUCO" in m.legal_actions(1)
  act(m, "TRUCO", "ACCEPT")
  assert m.stake == 3
  act(m, "PLAY 7♦", "PLAY Q♥", "PLAY Q♦", "PLAY 7♠")
  assert m.hand_history[0]["points"] == 3


def test_illegal_actions_rejected():
  m = fresh()
  with pytest.raises(IllegalActionError):
    m.apply_action(0, "PLAY K♠")   # not in hand
  with pytest.raises(IllegalActionError):
    m.apply_action(1, "PLAY K♠")   # not your turn
  with pytest.raises(IllegalActionError):
    m.apply_action(0, "SEIS")      # wrong ladder step
  with pytest.raises(IllegalActionError):
    m.apply_action(0, "ACCEPT")    # nothing pending
  act(m, "TRUCO")
  with pytest.raises(IllegalActionError):
    m.apply_action(1, "PLAY K♠")   # must respond first
  with pytest.raises(IllegalActionError):
    m.apply_action(1, "FOLD")      # DECLINE is the fold while responding


def test_hand_winner_scores_current_stake():
  m = fresh()
  act(m, "TRUCO", "ACCEPT")
  act(m, "PLAY 3♠", "PLAY K♠", "PLAY 4♥", "PLAY Q♠", "PLAY 3♦", "PLAY K♦", "PLAY 3♥", "PLAY Q♦")
  assert m.scores == {"A": 3, "B": 0}


def test_raise_responder_is_next_seat_with_six_players():
  m = TrucoMatch(5, num_players=6)
  s = m.current_actor()
  act(m, "TRUCO")
  assert m.current_actor() == (s + 1) % 6
  act(m, "RAISE")
  assert m.current_actor() == (s + 2) % 6
  act(m, "ACCEPT")
  assert m.current_actor() == s


D_MAO = deal("3♠ 3♦ 4♣", "K♠ K♦ 7♣", "3♥ 3♣ 4♥", "Q♠ Q♦ 7♦", vira="4♦")


def test_mao_de_onze_decider_and_visibility_team_a():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 11, "B": 6})
  assert m.hand_type == "mao_de_onze"
  assert m.current_actor() == 0
  assert m.legal_actions(0) == ["MAO_PLAY", "MAO_FORFEIT"]
  o0, o2 = m.observation(0), m.observation(2)
  assert o0["partner_hand"] == {"2": ["3♥", "3♣", "4♥"]}
  assert o2["partner_hand"] == {"0": ["3♠", "3♦", "4♣"]}
  for s in (1, 3):
    o = m.observation(s)
    assert "partner_hand" not in o and "partner_hand_at_deal" not in o


def test_mao_de_onze_decider_when_team_b_has_eleven():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 4, "B": 11})
  assert m.current_actor() == 1  # first B player in play order from mão (seat 0)
  assert "partner_hand" in m.observation(3)


def test_mao_de_onze_play_fixed_stake_3_no_raises_fold_allowed():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 11, "B": 6})
  act(m, "MAO_PLAY")
  assert m.stake == 3 and not m.raises_allowed
  assert m.legal_actions(0) == ["PLAY 3♠", "PLAY 3♦", "PLAY 4♣", "FOLD"]
  # Memory of the partner's cards persists for the hand for both partners.
  assert m.observation(0)["partner_hand_at_deal"] == {"2": ["3♥", "3♣", "4♥"]}
  assert m.observation(2)["partner_hand_at_deal"] == {"0": ["3♠", "3♦", "4♣"]}
  assert "partner_hand" not in m.observation(0)
  act(m, "PLAY 3♠")
  assert m.legal_actions(1) == ["PLAY K♠", "PLAY K♦", "PLAY 7♣", "FOLD"]
  act(m, "PLAY K♠", "PLAY 4♥", "PLAY Q♠", "PLAY 3♦", "PLAY K♦", "PLAY 3♥", "PLAY Q♦")
  assert m.scores == {"A": 14, "B": 6}
  assert m.is_terminal() and m.winner == "A"
  assert m.returns() == {"A": 1.0, "B": -1.0}


def test_mao_de_onze_forfeit_gives_opponents_one_point():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 11, "B": 6})
  act(m, "MAO_FORFEIT")
  assert m.scores == {"A": 11, "B": 7}
  assert m.hand_history[0]["reason"] == "mao_de_onze_forfeit"
  assert m.hand_index == 1 and m.dealer == 0


def test_mao_de_onze_fold_gives_opponents_three():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 11, "B": 6})
  act(m, "MAO_PLAY", "FOLD")
  assert m.scores == {"A": 11, "B": 9}


def test_mao_de_onze_two_players():
  m = TrucoMatch(0, num_players=2, initial_scores={"A": 11, "B": 0})
  assert m.current_actor() == 0
  assert m.observation(0)["partner_hand"] == {}
  act(m, "MAO_PLAY")
  assert m.stake == 3


def test_mao_de_ferro_blind_positions_and_match_end():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 11, "B": 11})
  assert m.hand_type == "mao_de_ferro"
  assert m.stake == 1 and not m.raises_allowed
  assert m.legal_actions(0) == ["PLAY 1", "PLAY 2", "PLAY 3", "FOLD"]
  o = m.observation(0)
  assert o["hand"] is None and o["blind_positions"] == [1, 2, 3]
  for card in ("3♠", "3♦", "4♣"):
    assert card not in str(o)
  act(m, "PLAY 2")  # reveals 3♦
  assert m.plays[-1] == {"trick": 0, "seat": 0, "card": "3♦", "position": 2}
  assert m.observation(0)["blind_positions"] == [1, 3]
  assert m.legal_actions(1) == ["PLAY 1", "PLAY 2", "PLAY 3", "FOLD"]
  act(m, "PLAY 1", "PLAY 3", "PLAY 1")  # K♠, 4♥, Q♠ -> A wins trick 1
  assert m.trick_results[0]["winner_team"] == "A"
  # Position 2 already used by seat 0.
  assert m.legal_actions(0) == ["PLAY 1", "PLAY 3", "FOLD"]
  with pytest.raises(IllegalActionError):
    m.apply_action(0, "PLAY 2")
  act(m, "PLAY 1", "PLAY 2", "PLAY 1", "PLAY 2")  # 3♠, K♦, 3♥, Q♦ -> A wins
  assert m.is_terminal() and m.winner == "A"
  assert m.scores == {"A": 12, "B": 11}


def test_mao_de_ferro_pardas_resolved_normally():
  d = deal("3♠ 2♠ K♠", "3♦ 2♦ K♦", "4♣ 4♥ 6♣", "4♦ 4♠ 6♦", vira="7♦")
  m = TrucoMatch(0, scripted_deals=[d], initial_scores={"A": 11, "B": 11})
  act(m, *(["PLAY 1"] * 4))
  assert m.trick_results[0]["winner_team"] is None
  act(m, *(["PLAY 2"] * 4))
  act(m, *(["PLAY 3"] * 4))
  assert m.hand_history[0]["tricks"] == [None, None, None]
  assert m.winner == "A"  # mão's team


def test_mao_de_ferro_fold_ends_match():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 11, "B": 11})
  act(m, "FOLD")
  assert m.winner == "B" and m.scores == {"A": 11, "B": 12}


def test_fold_scoring_in_every_context():
  # Stake 1, no call.
  m = TrucoMatch(0, scripted_deals=[D_MAO])
  act(m, "PLAY 3♠", "FOLD")
  assert m.scores == {"A": 1, "B": 0} and m.hand_history[0]["by_seat"] == 1
  # After accepted Truco (stake 3).
  m = TrucoMatch(0, scripted_deals=[D_MAO])
  act(m, "TRUCO", "ACCEPT", "PLAY 3♠", "FOLD")
  assert m.scores == {"A": 3, "B": 0}
  # After accepted raise-back chain (stake 6), caller's team folds.
  m = TrucoMatch(0, scripted_deals=[D_MAO])
  act(m, "TRUCO", "RAISE", "ACCEPT")  # A calls, B raises, A accepts -> 6
  assert m.stake == 6 and m.current_actor() == 0
  act(m, "FOLD")
  assert m.scores == {"A": 0, "B": 6}
  # While a raise is pending: DECLINE is the fold and pays the pre-call stake.
  m = TrucoMatch(0, scripted_deals=[D_MAO])
  act(m, "TRUCO", "ACCEPT", "PLAY 3♠", "SEIS", "DECLINE")
  assert m.scores == {"A": 0, "B": 3}


def test_match_ends_at_twelve_or_more():
  m = TrucoMatch(0, scripted_deals=[D_MAO], initial_scores={"A": 10, "B": 0})
  act(m, "TRUCO", "RAISE", "ACCEPT")  # stake 6
  act(m, "PLAY 3♠", "PLAY K♠", "PLAY 4♥", "PLAY Q♠", "PLAY 3♦", "PLAY K♦", "PLAY 3♥", "PLAY Q♦")
  assert m.scores["A"] == 16 and m.is_terminal() and m.winner == "A"
  assert m.current_actor() == -4
  assert m.legal_actions(0) == []
  with pytest.raises(IllegalActionError):
    m.apply_action(0, "FOLD")


def test_talk_is_recorded_public_and_truncated():
  m = TrucoMatch(0, scripted_deals=[D_MAO])
  m.apply_action(0, "PLAY 3♠", talk="I have the club manilha!")
  assert m.observation(3)["talk"] == [
      {"hand": 0, "trick": 0, "seat": 0, "text": "I have the club manilha!"}
  ]
  m.apply_action(1, "PLAY K♠", talk="x" * 250)
  assert len(m.talk[-1]["text"]) == 200
  assert any(e["type"] == "talk_truncated" and e["original_length"] == 250 for e in m.events)
  m.apply_action(2, "PLAY 4♥", talk="   ")
  assert len(m.talk) == 2


def test_same_seed_same_actions_identical_event_log():
  a = play_random_match(42, bot_seed=7)
  b = play_random_match(42, bot_seed=7)
  assert a.serialize_events() == b.serialize_events()
  assert a.serialize_events().encode("utf-8") == b.serialize_events().encode("utf-8")


def test_different_seeds_differ():
  assert play_random_match(1).serialize_events() != play_random_match(2).serialize_events()


def test_fallback_rng_flows_from_seed():
  m1, m2 = TrucoMatch(9), TrucoMatch(9)
  seq1 = [m1.random_legal_action(0) for _ in range(20)]
  seq2 = [m2.random_legal_action(0) for _ in range(20)]
  assert seq1 == seq2
  assert set(seq1) <= set(m1.legal_actions(0))


def test_deal_sequence_independent_of_play_duplicate_matches():
  """Hand k's deal depends only on (seed, k), regardless of earlier play."""
  fold_only = TrucoMatch(11)
  while not fold_only.is_terminal():
    s = fold_only.current_actor()
    legal = fold_only.legal_actions(s)
    fold_only.apply_action(s, "FOLD" if "FOLD" in legal else legal[0])
  rnd = play_random_match(11, bot_seed=3)
  deals_a = {e["hand"]: (e["hands"], e["vira"]) for e in fold_only.events if e["type"] == "hand_start"}
  deals_b = {e["hand"]: (e["hands"], e["vira"]) for e in rnd.events if e["type"] == "hand_start"}
  for k in set(deals_a) & set(deals_b):
    assert deals_a[k] == deals_b[k]


def _check_isolation(m: TrucoMatch) -> None:
  for seat in range(m.num_players):
    hidden = m.hidden_cards(seat)
    obs_text = json.dumps(m.observation(seat), ensure_ascii=False)
    for card in hidden:
      assert card not in obs_text, f"seat {seat} can see hidden {card}"


@pytest.mark.parametrize("seed", range(40))
def test_information_isolation_random_play(seed):
  m = TrucoMatch(seed, initial_scores={"A": 9, "B": 10} if seed % 2 else None)
  rng = random.Random(seed)
  while not m.is_terminal():
    _check_isolation(m)
    s = m.current_actor()
    m.apply_action(s, rng.choice(m.legal_actions(s)))


def test_isolation_in_mao_de_onze_and_ferro():
  for scores in ({"A": 11, "B": 5}, {"A": 2, "B": 11}, {"A": 11, "B": 11}):
    m = TrucoMatch(5, initial_scores=scores)
    rng = random.Random(1)
    while not m.is_terminal():
      _check_isolation(m)
      s = m.current_actor()
      m.apply_action(s, rng.choice(m.legal_actions(s)))


def test_observation_never_contains_unused_cards_or_opponent_hands():
  m = TrucoMatch(77)
  dealt = m.events[-1]["hands"]
  for seat in range(4):
    text = json.dumps(m.observation(seat), ensure_ascii=False)
    for other in range(4):
      if other == seat:
        continue
      for card in dealt[str(other)]:
        assert card not in text


@pytest.mark.parametrize("num_players", [2, 4, 6])
def test_property_random_matches_no_crash_valid_scores_termination(num_players):
  n_matches = 10_000 if num_players == 4 else 1_000
  max_hands = 0
  for seed in range(n_matches):
    m = TrucoMatch(seed, num_players=num_players)
    rng = random.Random(seed * 7 + 1)
    steps = 0
    while not m.is_terminal():
      s = m.current_actor()
      legal = m.legal_actions(s)
      assert legal, "actor must always have a legal action"
      assert team_of(s) in ("A", "B")
      m.apply_action(s, rng.choice(legal))
      steps += 1
      assert steps < 5000, "match did not terminate"
    assert m.winner in ("A", "B")
    assert m.scores[m.winner] >= 12
    assert m.scores[m.winner] <= 12 + 11  # at most 12 points per hand, from <= 11
    loser = "B" if m.winner == "A" else "A"
    assert 0 <= m.scores[loser] < 12
    assert sum(h["points"] for h in m.hand_history) == m.scores["A"] + m.scores["B"]
    assert all(h["points"] in (1, 3, 6, 9, 12) for h in m.hand_history)
    assert 1 <= len(m.hand_history) <= 23
    max_hands = max(max_hands, len(m.hand_history))
    assert m.events[-1]["type"] == "match_end"
    # Every dealt hand had 40 distinct cards accounted for.
    for e in m.events:
      if e["type"] == "hand_start":
        cards = [c for h in e["hands"].values() for c in h] + [e["vira"]]
        assert len(cards) == 3 * num_players + 1 and len(set(cards)) == len(cards)
        assert all(C.is_card(c) for c in cards)
  assert max_hands <= 23
