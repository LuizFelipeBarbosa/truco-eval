"""Round-robin tournament, resume checks, and Kaggle preflight/budget tests."""

from __future__ import annotations

import json
import os
import random
import runpy
import threading
import time
from types import SimpleNamespace

import pytest

from models import resolve_slug
from runner import cli, tournament
from runner.config import KIND_HEURISTIC, KIND_KBENCH, KIND_RANDOM, ModelConfig

BOTS = [ModelConfig(kind="random", label=f"bot{i}") for i in range(3)]


def test_resume_rejects_changed_team_settings_before_playing(tmp_path):
  from runner.match import play_match

  models = [ModelConfig(kind=KIND_RANDOM, label="a"), ModelConfig(kind=KIND_RANDOM, label="b")]
  tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                            progress=lambda m: None, play_fn=play_match)
  summary_path = tmp_path / "a__vs__b" / "seed0_orig" / "summary.json"
  old_summary = summary_path.read_bytes()
  calls = []
  changed = [models[0], ModelConfig(kind=KIND_RANDOM, label="b", max_reprompts=2)]
  with pytest.raises(ValueError) as caught:
    tournament.run_tournament(changed, seeds=[0], duplicate=False, out_root=str(tmp_path),
                              progress=lambda m: None, play_fn=lambda spec: calls.append(spec))
  message = str(caught.value)
  assert str(summary_path.parent) in message
  assert "max_reprompts" in message and "new output directory" in message
  assert "--no-resume" in message
  assert calls == [] and summary_path.read_bytes() == old_summary


def test_resume_rejects_changed_player_count_before_playing(tmp_path):
  from runner.match import play_match

  models = [ModelConfig(kind=KIND_RANDOM, label="a"), ModelConfig(kind=KIND_RANDOM, label="b")]
  tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                            num_players=4, progress=lambda m: None, play_fn=play_match)
  summary_path = tmp_path / "a__vs__b" / "seed0_orig" / "summary.json"
  old_summary = summary_path.read_bytes()
  calls = []
  with pytest.raises(ValueError) as caught:
    tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                              num_players=6, progress=lambda m: None,
                              play_fn=lambda spec: calls.append(spec))
  message = str(caught.value)
  assert str(summary_path.parent) in message
  assert "match num_players: old=4, new=6" in message
  assert "team A" not in message and "team B" not in message
  assert calls == [] and summary_path.read_bytes() == old_summary


def test_resume_reports_missing_match_field(tmp_path):
  from runner.match import play_match

  models = [ModelConfig(kind=KIND_RANDOM, label="a"), ModelConfig(kind=KIND_RANDOM, label="b")]
  tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                            progress=lambda m: None, play_fn=play_match)
  summary_path = tmp_path / "a__vs__b" / "seed0_orig" / "summary.json"
  summary = json.loads(summary_path.read_text())
  del summary["num_players"]
  summary_path.write_text(json.dumps(summary))
  calls = []
  with pytest.raises(ValueError, match="match num_players: old=<missing>, new=4"):
    tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                              progress=lambda m: None, play_fn=lambda spec: calls.append(spec))
  assert calls == []


def test_pairings_and_dirs(tmp_path):
  assert [(a.display, b.display) for a, b in tournament.pairings(BOTS)] == [
      ("bot0", "bot1"), ("bot0", "bot2"), ("bot1", "bot2")]
  specs = tournament.tournament_specs(BOTS, seeds=[0, 1], duplicate=True, out_root=str(tmp_path))
  assert len(specs) == 3 * 2 * 2
  assert specs[0].out_dir == os.path.join(str(tmp_path), "bot0__vs__bot1", "seed0_orig")


def test_run_tournament_report_and_resume(tmp_path):
  calls = []
  from runner.match import play_match
  def counting(spec):
    calls.append(spec.match_id)
    return play_match(spec)
  rep = tournament.run_tournament(BOTS, seeds=[0, 1], out_root=str(tmp_path), duplicate=True,
                                  parallel=2, progress=lambda m: None, play_fn=counting)
  assert rep["matches_played"] == 12 and len(calls) == 12
  assert {r["model"] for r in rep["standings"]} == {"bot0", "bot1", "bot2"}
  assert sum(r["wins"] for r in rep["standings"]) == 12
  h = rep["head_to_head"]
  assert h["bot0"]["bot1"]["matches"] == 4
  assert h["bot0"]["bot1"]["wins"] + h["bot1"]["bot0"]["wins"] == 4
  assert os.path.exists(os.path.join(str(tmp_path), "tournament.json"))
  with open(os.path.join(str(tmp_path), "tournament.json"), encoding="utf-8") as f:
    assert json.load(f)["code_version"] == rep["code_version"]
  assert len(rep["code_version"]["source_sha256"]) == 64
  assert "Head-to-head" in tournament.format_report(rep)
  assert "ratings" in rep and all("bt_elo" in r for r in rep["standings"])
  assert "BT Elo" in tournament.format_report(rep)
  # Resume: nothing is replayed, report is identical.
  calls.clear()
  rep2 = tournament.run_tournament(BOTS, seeds=[0, 1], out_root=str(tmp_path), duplicate=True,
                                   progress=lambda m: None, play_fn=counting)
  assert calls == [] and rep2["matches_played"] == 12
  assert rep2["head_to_head"] == rep["head_to_head"]
  # Adding a seed only plays the new matches.
  tournament.run_tournament(BOTS, seeds=[0, 1, 2], out_root=str(tmp_path), duplicate=True,
                            progress=lambda m: None, play_fn=counting)
  assert sorted(set(calls)) == ["seed2_dup", "seed2_orig"] and len(calls) == 6


def test_resume_accepts_missing_default_config_field(tmp_path):
  from runner.match import play_match

  models = [ModelConfig(kind=KIND_RANDOM, label="a"), ModelConfig(kind=KIND_RANDOM, label="b")]
  tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                            progress=lambda m: None, play_fn=play_match)
  summary_path = tmp_path / "a__vs__b" / "seed0_orig" / "summary.json"
  summary = json.loads(summary_path.read_text())
  del summary["team_config"]["A"]["max_reprompts"]
  summary_path.write_text(json.dumps(summary))
  calls = []
  report = tournament.run_tournament(
      models, seeds=[0], duplicate=False, out_root=str(tmp_path), progress=lambda m: None,
      play_fn=lambda spec: calls.append(spec))
  assert calls == [] and report["matches_played"] == 1


def test_budget_skip_is_reported_without_traceback(tmp_path, capsys):
  from runner.tournament import BudgetExhausted

  models = [ModelConfig(kind=KIND_RANDOM, label="a"), ModelConfig(kind=KIND_RANDOM, label="b")]

  def skip(spec):
    raise BudgetExhausted("budget cap")

  report = tournament.run_tournament(models, seeds=[0], duplicate=False, out_root=str(tmp_path),
                                     progress=lambda m: None, play_fn=skip)
  assert report["skipped"] == [{
      "pairing": "a__vs__b", "match_id": "seed0_orig", "reason": "budget cap"}]
  assert report["failures"] == []
  assert "Traceback" not in capsys.readouterr().err
  assert "1 match(es) skipped (not started) and are excluded." in tournament.format_report(report)

  def fail(spec):
    raise RuntimeError("boom")

  failed = tournament.run_tournament(models, seeds=[1], duplicate=False, out_root=str(tmp_path),
                                     progress=lambda m: None, play_fn=fail)
  assert failed["failures"] == [{
      "pairing": "a__vs__b", "match_id": "seed1_orig", "error": "RuntimeError: boom"}]


def test_run_tournament_interleaves_each_pair_before_next_pair(tmp_path):
  models = [ModelConfig(kind="random", label=f"bot{i}") for i in range(3)]
  calls = []

  def recording(spec):
    calls.append((spec.seed, spec.team_a.display, spec.team_b.display, spec.swap))
    return {
        "match_id": spec.match_id,
        "seed": spec.seed,
        "swap": spec.swap,
        "winner_team": "A",
        "team_config": {"A": spec.config_for_team("A").to_dict(),
                         "B": spec.config_for_team("B").to_dict()},
        "winner_config": spec.team_a.display,
        "scores": {"A": 12, "B": 0},
        "hands_played": 1,
        "team_stats": {"A": {"cost_usd": 0.0}, "B": {"cost_usd": 0.0}},
    }

  tournament.run_tournament(models, seeds=[1, 2], out_root=str(tmp_path), parallel=1,
                            progress=lambda m: None, play_fn=recording)
  assert calls == [
      (1, "bot0", "bot1", False), (1, "bot0", "bot1", True),
      (1, "bot0", "bot2", False), (1, "bot0", "bot2", True),
      (1, "bot1", "bot2", False), (1, "bot1", "bot2", True),
      (2, "bot0", "bot1", False), (2, "bot0", "bot1", True),
      (2, "bot0", "bot2", False), (2, "bot0", "bot2", True),
      (2, "bot1", "bot2", False), (2, "bot1", "bot2", True),
  ]


def test_run_tournament_parallel_starts_duplicate_after_its_original_finishes(tmp_path):
  models = [ModelConfig(kind="random", label=f"bot{i}") for i in range(4)]
  events = []
  lock = threading.Lock()

  def recording(spec):
    key = (spec.seed, spec.team_a.display, spec.team_b.display)
    with lock:
      events.append(("start", key, spec.swap))
    time.sleep(0.005 if spec.swap else 0.02)  # slow originals invite a racing duplicate
    with lock:
      events.append(("finish", key, spec.swap))
    return {
        "match_id": spec.match_id,
        "seed": spec.seed,
        "swap": spec.swap,
        "winner_team": "A",
        "team_config": {"A": spec.config_for_team("A").to_dict(),
                         "B": spec.config_for_team("B").to_dict()},
        "winner_config": spec.team_a.display,
        "scores": {"A": 12, "B": 0},
        "hands_played": 1,
        "team_stats": {"A": {"cost_usd": 0.0}, "B": {"cost_usd": 0.0}},
    }

  rep = tournament.run_tournament(models, seeds=[1, 2, 3], out_root=str(tmp_path), parallel=4,
                                  progress=lambda m: None, play_fn=recording)
  assert rep["matches_played"] == 6 * 3 * 2
  keys = {key for _, key, _ in events}
  assert len(keys) == 6 * 3
  for key in keys:
    orig_finish = events.index(("finish", key, False))
    dup_start = events.index(("start", key, True))
    assert orig_finish < dup_start, key


def test_heuristic_anchors_ratings(tmp_path):
  models = [ModelConfig(kind="heuristic"), ModelConfig(kind="random", label="r1"),
            ModelConfig(kind="random", label="r2")]
  rep = tournament.run_tournament(models, seeds=[0, 1, 2], out_root=str(tmp_path),
                                  duplicate=True, progress=lambda m: None)
  assert rep["ratings"]["anchor"] is None
  assert rep["ratings"]["anchor_candidate"] == "heuristic"
  assert rep["ratings"]["anchor_skipped"] is not None
  elo = {r["model"]: r["bt_elo"] for r in rep["standings"]}
  assert sum(elo.values()) == 0
  assert rep["standings"][0]["model"] == "heuristic"
  output = tournament.format_report(rep)
  assert "tier" in output.splitlines()[1]
  assert "zero-centred (mean of rated models)" in output
  assert "heuristic not used as anchor" in output
  assert "whole seeds across pairings" in output
  assert "Tiers (each tier ahead of the next in ≥95%" in output


def test_tournament_survives_failure(tmp_path):
  def flaky(spec):
    if spec.match_id == "seed0_dup":
      raise RuntimeError("boom")
    from runner.match import play_match
    return play_match(spec)
  rep = tournament.run_tournament(BOTS[:2], seeds=[0], out_root=str(tmp_path),
                                  progress=lambda m: None, play_fn=flaky)
  assert rep["matches_played"] == 1
  assert rep["failures"] == [{"pairing": "bot0__vs__bot1", "match_id": "seed0_dup", "error": "RuntimeError: boom"}]


def test_cli_tournament(tmp_path, capsys):
  mf = tmp_path / "models.json"
  mf.write_text(json.dumps([{"slug": "random", "label": "r1"}, {"slug": "random", "label": "r2"},
                            {"slug": "random", "label": "r3"}]))
  rc = cli.main(["tournament", "--models-file", str(mf), "--seeds", "1", "--out", str(tmp_path / "rr")])
  assert rc == 0
  out = capsys.readouterr().out
  assert "Standings" in out and "Head-to-head" in out
  assert os.path.exists(tmp_path / "rr" / "r1__vs__r2" / "seed0_dup" / "summary.json")


def test_exclude_pairing(tmp_path):
  specs = tournament.tournament_specs(BOTS, seeds=[0], duplicate=False, out_root=str(tmp_path),
                                      exclude=[("bot1", "bot0")])
  assert [os.path.basename(os.path.dirname(s.out_dir)) for s in specs] == ["bot0__vs__bot2", "bot1__vs__bot2"]


def test_cli_exclude_and_preflight(tmp_path, capsys, monkeypatch):
  mf = tmp_path / "models.json"
  mf.write_text(json.dumps([{"slug": "random", "label": "r1"}, {"slug": "random", "label": "r2"},
                            {"slug": "random", "label": "r3"}]))
  rc = cli.main(["tournament", "--models-file", str(mf), "--seeds", "1", "--no-duplicate",
                 "--exclude", "r1/r2", "--out", str(tmp_path / "rr")])
  assert rc == 0
  assert not os.path.exists(tmp_path / "rr" / "r1__vs__r2")
  assert os.path.exists(tmp_path / "rr" / "r1__vs__r3" / "seed0_orig" / "summary.json")
  # Preflight failure aborts before any match is played.
  monkeypatch.setattr(tournament, "preflight", lambda models: {"r2": "DoNotRetryError: HTTP 403"})
  rc = cli.main(["tournament", "--models-file", str(mf), "--seeds", "1", "--out", str(tmp_path / "rr2")])
  assert rc == 2 and not os.path.exists(tmp_path / "rr2" / "r1__vs__r2")
  assert "PREFLIGHT FAILED for r2" in capsys.readouterr().out


AVAILABLE = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "anthropic/claude-sonnet-5@default"]


@pytest.mark.parametrize("slug, key", [
    ("openai/gpt-oss-20b", "openai/gpt-oss-20b"),
    ("gpt-oss-20b", "openai/gpt-oss-20b"),
    ("claude-sonnet-5", "anthropic/claude-sonnet-5@default"),
    ("claude-sonnet-5-default", "anthropic/claude-sonnet-5@default"),
])
def test_resolve_slug(slug, key):
  assert resolve_slug(slug, AVAILABLE) == key


def test_resolve_slug_unknown():
  with pytest.raises(ValueError, match="not available"):
    resolve_slug("gpt-oss", AVAILABLE)


def test_budget_stops_new_matches_after_cap(tmp_path):
  def fake_play(spec):
    return {"team_stats": {"A": {"cost_usd": 0.4}, "B": {"cost_usd": 0.1}},
            "team_config": {"A": spec.team_a.to_dict(), "B": spec.team_b.to_dict()},
            "winner_config": spec.team_a.display, "scores": {"A": 12, "B": 0},
            "hands_played": 1}

  models = [ModelConfig(kind=KIND_RANDOM, label=l) for l in ("a", "b")]
  budget = tournament.Budget(1.0, play=fake_play)
  specs = tournament.tournament_specs(models, seeds=[1, 2, 3], duplicate=True,
                                      out_root=str(tmp_path))
  played, refused = 0, 0
  for spec in specs:
    try:
      budget.play_fn(spec)
      played += 1
    except tournament.BudgetExhausted:
      refused += 1
  assert (played, refused) == (2, 4)
  assert budget.spent_usd == pytest.approx(1.0)


def test_budget_counts_matches_in_flight():
  models = [ModelConfig(kind=KIND_RANDOM, label=l) for l in ("a", "b")]
  spec = tournament.tournament_specs(models, seeds=[1], duplicate=True,
                                     out_root="/tmp/truco-budget-test")[0]
  budget = tournament.Budget(1.0, initial_estimate_usd=0.3, paired=False)
  budget._in_flight = 3  # three matches running at the estimated $0.30 each
  with pytest.raises(tournament.BudgetExhausted):
    budget.play_fn(spec)
  budget._in_flight = 2
  budget._play = lambda spec: {"team_stats": {"A": {"cost_usd": 0.2}, "B": {"cost_usd": 0.1}}}
  budget.play_fn(spec)
  assert (budget.spent_usd, budget.finished, budget._in_flight) == (pytest.approx(0.3), 1, 2)


def _budget_summary(spec, cost=0.3):
  return {
      "match_id": spec.match_id, "seed": spec.seed, "swap": spec.swap,
      "winner_team": "A",
      "team_stats": {"A": {"cost_usd": cost / 2}, "B": {"cost_usd": cost / 2}},
      "team_config": {"A": spec.team_a.to_dict(), "B": spec.team_b.to_dict()},
      "winner_config": spec.team_a.display, "scores": {"A": 12, "B": 0},
      "hands_played": 1,
  }


def _budget_specs(tmp_path, *, seeds=(1,)):
  models = [ModelConfig(kind=KIND_RANDOM, label=l) for l in ("a", "b", "c")]
  return tournament.tournament_specs(models, seeds=seeds, duplicate=True,
                                     out_root=str(tmp_path))


def test_budget_refuses_original_when_only_one_match_is_affordable(tmp_path):
  spec = _budget_specs(tmp_path)[0]
  budget = tournament.Budget(1.0, initial_estimate_usd=0.6,
                              play=lambda spec: _budget_summary(spec, 0.6))
  with pytest.raises(tournament.BudgetExhausted):
    budget.play_fn(spec)


def test_budget_admits_reserved_duplicate_over_cap(tmp_path):
  orig, dup = _budget_specs(tmp_path)[0:2]
  budget = tournament.Budget(1.0, initial_estimate_usd=0.5,
                              play=lambda spec: _budget_summary(spec, 0.7))
  budget.play_fn(orig)
  assert budget.spent_usd == pytest.approx(0.7)
  budget.play_fn(dup)
  assert budget.spent_usd == pytest.approx(1.4)


def test_budget_reservation_counts_against_later_original(tmp_path):
  first_orig, first_dup, second_orig = _budget_specs(tmp_path)[0:3]
  budget = tournament.Budget(0.8, initial_estimate_usd=0.3,
                              play=lambda spec: _budget_summary(spec, 0.3))
  budget.play_fn(first_orig)
  with pytest.raises(tournament.BudgetExhausted):
    budget.play_fn(second_orig)
  budget.play_fn(first_dup)


def test_budget_charges_failed_matches_and_refuses_failed_duplicate(tmp_path):
  orig, dup = _budget_specs(tmp_path)[0:2]

  def fails_with_cost(spec):
    error = RuntimeError("failed")
    error.cost_usd_so_far = 0.7
    raise error

  budget = tournament.Budget(2.0, initial_estimate_usd=0.4, play=fails_with_cost)
  with pytest.raises(RuntimeError) as caught:
    budget.play_fn(orig)
  assert caught.value.cost_usd_so_far == pytest.approx(0.7)
  assert (budget.spent_usd, budget.finished, budget.failed) == (pytest.approx(0.7), 0, 1)
  assert budget.expected_match_usd() == pytest.approx(0.4)
  with pytest.raises(tournament.BudgetExhausted, match="original.*failed"):
    budget.play_fn(dup)

  def succeeds(spec):
    return _budget_summary(spec, 0.2)

  def fails_without_cost(spec):
    raise RuntimeError("failed")

  budget = tournament.Budget(2.0, paired=False, play=succeeds)
  budget.play_fn(orig)
  budget._play = fails_without_cost
  with pytest.raises(RuntimeError):
    budget.play_fn(dup)
  assert budget.spent_usd == pytest.approx(0.4)
  assert budget.expected_match_usd() == pytest.approx(0.2)

  budget = tournament.Budget(2.0, initial_estimate_usd=0.4, play=fails_without_cost)
  with pytest.raises(RuntimeError):
    budget.play_fn(orig)
  assert budget.spent_usd == pytest.approx(0.4)
  assert budget.expected_match_usd() == pytest.approx(0.4)


@pytest.mark.parametrize("cost_usd_so_far", [0.7, None])
def test_budget_failed_match_releases_in_flight_once(tmp_path, cost_usd_so_far):
  spec, following = _budget_specs(tmp_path)[0:2]

  def fails(spec):
    error = RuntimeError("failed")
    if cost_usd_so_far is not None:
      error.cost_usd_so_far = cost_usd_so_far
    raise error

  budget = tournament.Budget(1.0, initial_estimate_usd=0.6, paired=False,
                              play=fails)
  with pytest.raises(RuntimeError):
    budget.play_fn(spec)
  assert budget._in_flight == 0
  assert budget.failed == 1

  budget._play = lambda spec: _budget_summary(spec, 0.2)
  with pytest.raises(tournament.BudgetExhausted):
    budget.play_fn(following)


def test_budget_refused_original_blocks_its_duplicate(tmp_path):
  orig, dup = _budget_specs(tmp_path)[0:2]
  played = []

  def fake_play(spec):
    played.append(spec.match_id)
    return _budget_summary(spec, 0.6)

  budget = tournament.Budget(1.0, initial_estimate_usd=0.6, play=fake_play)
  with pytest.raises(tournament.BudgetExhausted):
    budget.play_fn(orig)
  with pytest.raises(tournament.BudgetExhausted, match="original.*not started"):
    budget.play_fn(dup)
  assert played == []
  assert (budget.spent_usd, budget.finished, budget.failed) == (0.0, 0, 0)


def test_is_cap_refusal_classifies_every_budget_refusal(tmp_path):
  orig, dup, second_orig, second_dup = _budget_specs(tmp_path)[0:4]
  messages = {}

  def fails(spec):
    raise RuntimeError("failed")

  budget = tournament.Budget(2.0, initial_estimate_usd=0.4, play=fails)
  with pytest.raises(RuntimeError):
    budget.play_fn(orig)
  with pytest.raises(tournament.BudgetExhausted) as caught:
    budget.play_fn(dup)
  messages["orig_failed"] = str(caught.value)
  budget = tournament.Budget(1.0, initial_estimate_usd=0.6, play=fails)
  with pytest.raises(tournament.BudgetExhausted) as caught:
    budget.play_fn(second_orig)
  messages["cap"] = str(caught.value)
  with pytest.raises(tournament.BudgetExhausted) as caught:
    budget.play_fn(second_dup)
  messages["orig_not_started"] = str(caught.value)

  assert "would exceed" in messages["cap"]
  assert "not started (budget)" in messages["orig_not_started"]
  assert "failed; duplicate" in messages["orig_failed"]
  for name, message in messages.items():
    expected = name != "orig_failed"
    assert tournament.is_cap_refusal(message) is expected
    # Legacy wheels report refusals as failures: "BudgetExhausted: <message>".
    assert tournament.is_cap_refusal(f"BudgetExhausted: {message}") is expected
  # The cap message of older wheels, before reservations were counted.
  assert tournament.is_cap_refusal(
      "BudgetExhausted: budget: $9.71 spent + 2 in flight would exceed $9.60")
  assert not tournament.is_cap_refusal("BudgetExhausted: budget cap")
  assert not tournament.is_cap_refusal("RuntimeError: boom")


def test_budget_admits_duplicate_whose_original_it_never_saw(tmp_path):
  dup = _budget_specs(tmp_path)[1]
  budget = tournament.Budget(1.0, initial_estimate_usd=0.6,
                              play=lambda spec: _budget_summary(spec, 0.6))
  budget.play_fn(dup)  # resume: the original's summary already exists
  assert budget.finished == 1


@pytest.mark.parametrize("estimate", [0.3, 0.7])
def test_budget_failed_match_charges_at_least_expected_cost(tmp_path, estimate):
  spec = _budget_specs(tmp_path)[0]

  def fails_without_tallied_cost(spec):
    error = RuntimeError("failed")
    error.cost_usd_so_far = 0.0
    raise error

  budget = tournament.Budget(2.0, initial_estimate_usd=estimate,
                              play=fails_without_tallied_cost)
  with pytest.raises(RuntimeError):
    budget.play_fn(spec)
  assert budget.spent_usd == pytest.approx(estimate)
  assert budget.expected_match_usd() == pytest.approx(estimate)


def test_budget_paired_false_keeps_one_match_admission(tmp_path):
  orig, dup = _budget_specs(tmp_path)[0:2]
  budget = tournament.Budget(1.0, initial_estimate_usd=0.6, paired=False,
                              play=lambda spec: _budget_summary(spec, 0.6))
  budget.play_fn(orig)
  with pytest.raises(tournament.BudgetExhausted):
    budget.play_fn(dup)


def test_budget_tournament_cutoff_keeps_played_pairs_complete(tmp_path):
  models = [ModelConfig(kind=KIND_RANDOM, label=l) for l in ("a", "b", "c")]
  played = []

  def fake_play(spec):
    played.append((spec.team_a.display, spec.team_b.display, spec.seed, spec.swap))
    return _budget_summary(spec, 0.5)

  budget = tournament.Budget(1.5, initial_estimate_usd=0.5, play=fake_play)
  tournament.run_tournament(models, seeds=[1, 2], out_root=str(tmp_path), parallel=1,
                            progress=lambda m: None, play_fn=budget.play_fn)
  origs = {(a, b, seed) for a, b, seed, swap in played if not swap}
  dups = {(a, b, seed) for a, b, seed, swap in played if swap}
  assert origs <= dups


def test_budget_parallel_tournament_cutoff_leaves_no_orphans(tmp_path):
  models = [ModelConfig(kind=KIND_RANDOM, label=l) for l in ("a", "b", "c")]
  for i in range(5):
    rng = random.Random(i)
    played = []
    lock = threading.Lock()

    def fake_play(spec):
      with lock:
        delay = rng.uniform(0.0, 0.01)
      time.sleep(delay)
      with lock:
        played.append((spec.team_a.display, spec.team_b.display, spec.seed, spec.swap))
      return _budget_summary(spec, 0.5)

    budget = tournament.Budget(3.5, initial_estimate_usd=0.5, play=fake_play)
    tournament.run_tournament(models, seeds=[1, 2, 3], out_root=str(tmp_path / str(i)),
                              parallel=4, progress=lambda m: None, play_fn=budget.play_fn)
    origs = {(a, b, seed) for a, b, seed, swap in played if not swap}
    dups = {(a, b, seed) for a, b, seed, swap in played if swap}
    assert 0 < len(played) < 18  # the cap cuts the run part-way
    assert origs == dups


def test_quick_preflight_skips_non_proxy_models():
  assert tournament.quick_preflight([ModelConfig(kind=KIND_RANDOM, label="r"),
                                     ModelConfig(kind=KIND_HEURISTIC)]) == {}


def test_quick_preflight_retries_single_requests_then_reports(monkeypatch):
  calls = []

  class Flaky:
    def generate_text_once(self, prompt_text):
      calls.append(prompt_text)
      if len(calls) < 2:
        raise RuntimeError("heavy load")

  class Down:
    def generate_text_once(self, prompt_text):
      raise RuntimeError("still down")

  models = {"flaky": Flaky(), "down": Down()}
  monkeypatch.setattr(ModelConfig, "build_model", lambda self: models[self.label])
  errors = tournament.quick_preflight(
      [ModelConfig(kind=KIND_KBENCH, slug="s", label=label) for label in models],
      attempts=2, wait_secs=0)
  assert errors == {"down": "RuntimeError: still down"}
  assert calls == [tournament._PROBE] * 2


@pytest.mark.parametrize("dry_run", [False, True])
def test_cheap_task_keeps_heuristic_and_returns_ratings(monkeypatch, dry_run):
  import kaggle_benchmarks as kbench

  calls = []

  def task(**kwargs):
    def decorate(fn):
      fn.run = lambda llm: calls.append(llm)
      return fn
    return decorate

  monkeypatch.setattr(kbench, "task", task)
  monkeypatch.setenv("TRUCO_DRY_RUN", "1" if dry_run else "0")
  monkeypatch.setattr(tournament, "quick_preflight", lambda models: {})
  report = {"ratings": {"anchor": "heuristic"}, "standings": [],
            "head_to_head": {}, "failures": [], "skipped": [], "matches_played": 0}
  monkeypatch.setattr(tournament, "run_tournament", lambda *args, **kwargs: report)
  monkeypatch.setattr(tournament, "format_report", lambda report: "test report")
  monkeypatch.setattr(kbench, "assertions", SimpleNamespace(
      assert_true=lambda value, **kwargs: pytest.fail("roster unavailable") if not value else None,
      assert_empty=lambda value, **kwargs: pytest.fail("match failures") if value else None))
  path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "kaggle_task", "truco_cheap_rr.py")
  namespace = runpy.run_path(path)
  models = namespace["MODELS"]
  assert len(calls) == 1
  assert len(models) == 6
  assert [(m.kind, m.display) for m in models if m.kind == KIND_HEURISTIC] == [
      (KIND_HEURISTIC, "heuristic")]
  expected = KIND_RANDOM if dry_run else KIND_KBENCH
  assert sum(m.kind == expected for m in models) == 5
  result = namespace["truco_cheap_round_robin"](None)
  assert result["ratings"] is report["ratings"]


def test_cheap_task_reports_budget_skips_from_current_or_legacy_report(monkeypatch):
  import kaggle_benchmarks as kbench

  def task(**kwargs):
    def decorate(fn):
      fn.run = lambda llm: None
      return fn
    return decorate

  monkeypatch.setattr(kbench, "task", task)
  monkeypatch.setenv("TRUCO_DRY_RUN", "1")
  monkeypatch.setattr(tournament, "quick_preflight", lambda models: {})
  report = {
      "ratings": {}, "standings": [], "head_to_head": {}, "matches_played": 0,
      "failures": [], "skipped": [{"match_id": "seed0_orig", "reason": "budget"}],
  }
  reports_seen = []
  monkeypatch.setattr(tournament, "run_tournament", lambda *args, **kwargs: report)
  monkeypatch.setattr(tournament, "format_report", lambda report: "test report")
  monkeypatch.setattr(kbench, "assertions", SimpleNamespace(
      assert_true=lambda value, **kwargs: None,
      assert_empty=lambda value, **kwargs: reports_seen.append(value)))
  path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "kaggle_task", "truco_cheap_rr.py")
  namespace = runpy.run_path(path)
  current_failures = report["failures"]
  current = namespace["truco_cheap_round_robin"](None)
  assert current["skipped_for_budget"] == 1
  assert current["failures"] is current_failures and reports_seen[-1] is current_failures

  report.pop("skipped")
  report["failures"] = [{"error": "BudgetExhausted: budget cap"}]
  legacy = namespace["truco_cheap_round_robin"](None)
  assert legacy["skipped_for_budget"] == 1
  assert legacy["failures"] == [] and reports_seen[-1] == []


class _FailingLLM:
  def __init__(self, error):
    self._error = error

  def respond(self, **kwargs):
    raise self._error


def _kbench_model_raising(error):
  import kaggle_benchmarks as kbench

  from models import KbenchModel

  model = KbenchModel.__new__(KbenchModel)  # skip the Model Proxy lookup
  model._model_name = "fake/model"
  model._model_options = {}
  model._kbench = kbench
  model._llm = _FailingLLM(error)
  return model


def _status_error(code):
  import httpx
  import openai

  response = httpx.Response(code, request=httpx.Request("POST", "https://proxy.invalid"))
  return openai.APIStatusError("boom", response=response, body=None)


@pytest.mark.parametrize("code, expected", [(401, "DoNotRetryError"), (429, "APIStatusError")])
def test_proxy_errors_propagate_in_kaggle_batch_mode(monkeypatch, code, expected):
  """Kaggle batch runs swallow exceptions inside kbench chat contexts; ours must surface."""
  import concurrent.futures

  from kaggle_benchmarks._config import config

  monkeypatch.setattr(config, "continue_with_exceptions", True)
  model = _kbench_model_raising(_status_error(code))
  with concurrent.futures.ThreadPoolExecutor(1) as ex:  # worker thread = root context
    future = ex.submit(model.generate_text_once, "prompt")
    with pytest.raises(Exception) as info:
      future.result()
  assert type(info.value).__name__ == expected
