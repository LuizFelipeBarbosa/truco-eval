"""Resumable round-robin tournaments, reporting, and Kaggle preflight/budget guards."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import itertools
import json
import os
import re
import threading
import time
import traceback
from typing import Any, Callable, Sequence

from runner import config as truco_config
from runner import match as truco_match
from runner import stats as truco_stats
from runner.config import (
    BOT_KINDS,
    KIND_DECISION,
    KIND_HEURISTIC,
    KIND_KBENCH,
    MatchSpec,
    ModelConfig,
)
from truco import TEAMS

_MISSING = object()
_PROBE = "Reply with exactly: Final Answer: FOLD"

PREFLIGHT_DECISION_QUESTIONS = {
    "action": {"type": "choice", "instructions": "Pick FOLD.",
               "criteria": {"FOLD": "Fold.", "ACCEPT": "Accept."}},
}


class MatchSkipped(RuntimeError):
  """Raised by a ``play_fn`` to decline a match without it being a failure."""


class BudgetExhausted(MatchSkipped):
  """Raised by ``Budget.play_fn`` when a match or pair cannot be admitted."""


_CAP_REFUSALS = (
    re.compile(r"budget: \$\d+(?:\.\d+)? spent \+ .* would exceed \$\d+(?:\.\d+)?"),
    re.compile(r"budget: original for .+ seed -?\d+ was not started \(budget\); "
               r"duplicate is not started"),
)


def is_cap_refusal(message: str) -> bool:
  """Whether a ``BudgetExhausted`` message is a refusal due to the budget cap."""
  msg = message.removeprefix("BudgetExhausted: ")
  return any(p.fullmatch(msg) for p in _CAP_REFUSALS)


# --------------------------------------------------------------- preflight & budget

def preflight(models: Sequence[ModelConfig]) -> dict[str, str]:
  """One tiny request per non-bot model; returns ``{label: error}`` for failures."""
  from game_arena.harness import model_generation  # pylint: disable=import-outside-toplevel

  errors: dict[str, str] = {}
  for m in models:
    if m.kind in BOT_KINDS:
      continue
    try:
      if m.kind == KIND_DECISION:
        m.build_model().decide_once("Preflight check.", PREFLIGHT_DECISION_QUESTIONS)
      else:
        m.build_model().generate_with_text_input(model_generation.ModelTextInput(prompt_text=_PROBE))
    except Exception as e:  # pylint: disable=broad-exception-caught
      errors[m.display] = f"{type(e).__name__}: {str(e)[:300]}"
  return errors


def quick_preflight(models: Sequence[ModelConfig], *, attempts: int = 4,
                    wait_secs: float = 20.0) -> dict[str, str]:
  """Short parallel probe for Kaggle Model Proxy models; returns ``{label: error}``."""
  from game_arena.harness import model_generation  # pylint: disable=import-outside-toplevel

  def probe(m: ModelConfig) -> str | None:
    try:
      model = m.build_model()
    except Exception as e:  # pylint: disable=broad-exception-caught
      return f"{type(e).__name__}: {str(e)[:3000]}"
    last: Exception | None = None
    for attempt in range(attempts):
      try:
        model.generate_text_once(_PROBE)
        return None
      except model_generation.DoNotRetryError as e:
        return f"{type(e).__name__}: {str(e)[:300]}"
      except Exception as e:  # pylint: disable=broad-exception-caught
        last = e
        if attempt + 1 < attempts:
          time.sleep(wait_secs)
    return f"{type(last).__name__}: {str(last)[:300]}"

  kbench_models = [m for m in models if m.kind == KIND_KBENCH]
  if not kbench_models:
    return {}
  with concurrent.futures.ThreadPoolExecutor(max_workers=len(kbench_models)) as ex:
    results = list(ex.map(probe, kbench_models))
  return {m.display: err for m, err in zip(kbench_models, results) if err is not None}


class Budget:
  """Admit matches against a USD cap, reserving each orig/dup pair atomically by default."""

  def __init__(self, cap_usd: float, *, initial_estimate_usd: float = 0.0, paired: bool = True,
               play: Callable[[MatchSpec], dict[str, Any]] = truco_match.play_match):
    self.cap_usd = cap_usd
    self.spent_usd = 0.0
    self.finished = 0
    self.failed = 0
    self._completed_spend_usd = 0.0
    self._initial_estimate = initial_estimate_usd
    self._paired = paired
    self._in_flight = 0
    self._reserved: set[tuple[str, str, int]] = set()
    self._orig_failed: set[tuple[str, str, int]] = set()
    self._blocked: set[tuple[str, str, int]] = set()
    self._play = play
    self._lock = threading.Lock()

  def expected_match_usd(self) -> float:
    return self._completed_spend_usd / self.finished if self.finished else self._initial_estimate

  def play_fn(self, spec: MatchSpec) -> dict[str, Any]:
    key = (spec.team_a.display, spec.team_b.display, spec.seed)
    with self._lock:
      if self._paired and spec.swap and key in self._reserved:
        self._reserved.remove(key)
      elif self._paired and spec.swap and key in self._orig_failed:
        raise BudgetExhausted(
            f"budget: original for {key[0]} vs {key[1]} seed {key[2]} failed; duplicate is not started")
      elif self._paired and spec.swap and key in self._blocked:
        raise BudgetExhausted(
            f"budget: original for {key[0]} vs {key[1]} seed {key[2]} was not started (budget); "
            "duplicate is not started")
      else:
        need = 2 if self._paired and not spec.swap else 1
        committed = self.spent_usd + (self._in_flight + len(self._reserved) + need) * self.expected_match_usd()
        if self.spent_usd >= self.cap_usd or committed > self.cap_usd:
          if self._paired and not spec.swap:
            self._blocked.add(key)
          raise BudgetExhausted(
              f"budget: ${self.spent_usd:.2f} spent + {self._in_flight} in flight + "
              f"{len(self._reserved)} reserved + {need} needed would exceed ${self.cap_usd:.2f}")
        if self._paired and not spec.swap:
          self._reserved.add(key)
          self._blocked.discard(key)
      self._in_flight += 1
    try:
      summary = self._play(spec)
    except Exception as e:  # pylint: disable=broad-exception-caught
      with self._lock:
        self.spent_usd += max(getattr(e, "cost_usd_so_far", None) or 0.0, self.expected_match_usd())
        self.failed += 1
        if self._paired and not spec.swap:
          self._reserved.discard(key)
          self._orig_failed.add(key)
      raise
    else:
      cost = sum(t.get("cost_usd") or 0.0 for t in summary["team_stats"].values())
      with self._lock:
        self.spent_usd += cost
        self._completed_spend_usd += cost
        self.finished += 1
      return summary
    finally:
      with self._lock:
        self._in_flight -= 1


# --------------------------------------------------------------- round-robin

def _config_mismatches(prior: dict[str, Any], expected: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
  fields = {f.name: f for f in dataclasses.fields(ModelConfig)}
  mismatches: dict[str, tuple[Any, Any]] = {}
  for key, new_val in expected.items():
    if key in prior:
      old_val = prior[key]
    elif key == "display":
      old_val = _MISSING
    else:
      f = fields[key]
      old_val = (f.default if f.default is not dataclasses.MISSING
                 else f.default_factory() if f.default_factory is not dataclasses.MISSING
                 else _MISSING)
    if old_val is _MISSING or old_val != new_val:
      mismatches[key] = (old_val, new_val)
  return mismatches


def _prior_mismatches(spec: MatchSpec, prior: dict[str, Any]) -> dict[str, dict[str, tuple[Any, Any]]]:
  mismatches: dict[str, dict[str, tuple[Any, Any]]] = {}
  expected_match = {"num_players": spec.num_players, "seed": spec.seed,
                    "swap": spec.swap, "match_id": spec.match_id}
  if diff := {k: (prior.get(k, _MISSING), v) for k, v in expected_match.items()
              if prior.get(k, _MISSING) != v}:
    mismatches["match"] = diff
  prior_teams = prior.get("team_config", {})
  for team in TEAMS:
    old = prior_teams.get(team, {}) if isinstance(prior_teams, dict) else {}
    if diff := _config_mismatches(old if isinstance(old, dict) else {},
                                  spec.config_for_team(team).to_dict()):
      mismatches[f"team {team}"] = diff
  return mismatches


def _slug(label: str) -> str:
  return re.sub(r"[^A-Za-z0-9_.-]+", "_", label)


def pairings(models: Sequence[ModelConfig]) -> list[tuple[ModelConfig, ModelConfig]]:
  labels = [m.display for m in models]
  if len(set(labels)) != len(labels):
    raise ValueError(f"Model labels must be unique: {labels}")
  return list(itertools.combinations(models, 2))


def pairing_dir(out_root: str, a: ModelConfig, b: ModelConfig) -> str:
  return os.path.join(out_root, f"{_slug(a.display)}__vs__{_slug(b.display)}")


def tournament_specs(models: Sequence[ModelConfig], *, seeds: Sequence[int], duplicate: bool,
                     out_root: str, num_players: int = 4,
                     exclude: Sequence[tuple[str, str]] = ()) -> list[MatchSpec]:
  excluded = {frozenset(pair) for pair in exclude}
  return [
      truco_match.make_spec(seed, a, b, num_players=num_players, swap=swap,
                            out_root=pairing_dir(out_root, a, b))
      for a, b in pairings(models) if frozenset((a.display, b.display)) not in excluded
      for seed in seeds for swap in ((False, True) if duplicate else (False,))
  ]


def _load_summary(spec: MatchSpec) -> dict[str, Any] | None:
  path = os.path.join(spec.out_dir, "summary.json")
  if not os.path.exists(path):
    return None
  with open(path, encoding="utf-8") as f:
    return json.load(f)


def run_tournament(
    models: Sequence[ModelConfig], *, seeds: Sequence[int], out_root: str,
    duplicate: bool = True, parallel: int = 1, num_players: int = 4, resume: bool = True,
    exclude: Sequence[tuple[str, str]] = (), progress: Callable[[str], None] = print,
    play_fn: Callable[..., dict[str, Any]] = truco_match.play_match,
) -> dict[str, Any]:
  """Play every pairing; skip matches whose ``summary.json`` already exists."""
  os.makedirs(out_root, exist_ok=True)
  specs = tournament_specs(models, seeds=seeds, duplicate=duplicate, out_root=out_root,
                           num_players=num_players, exclude=exclude)
  summaries: list[dict[str, Any]] = []
  todo: list[MatchSpec] = []
  resume_mismatches: list[str] = []
  fmt_old = lambda v: "<missing>" if v is _MISSING else repr(v)
  for spec in specs:
    prior = _load_summary(spec) if resume else None
    if prior is None:
      todo.append(spec)
    elif mismatches := _prior_mismatches(spec, prior):
      details = [f"{scope} {k}: old={fmt_old(o)}, new={fmt_old(n)}"
                 for scope, diffs in mismatches.items() for k, (o, n) in diffs.items()]
      resume_mismatches.append(f"{spec.out_dir}: " + "; ".join(details))
    else:
      summaries.append(prior)
  if resume_mismatches:
    raise ValueError(
        "Existing match summaries do not match the current match or team settings:\n"
        + "\n".join(f"  {m}" for m in resume_mismatches)
        + "\nUse a new output directory (or --no-resume) to run with different settings.")

  progress(f"Tournament: {len(models)} models, {len(pairings(models))} pairings, "
           f"{len(specs)} matches total, {len(summaries)} already done, {len(todo)} to play "
           f"(parallel={parallel}) -> {out_root}")
  failures: list[dict[str, str]] = []
  skipped: list[dict[str, str]] = []
  done = [len(summaries)]
  lock = threading.Lock()

  def _play(spec: MatchSpec):
    pairing = os.path.basename(os.path.dirname(spec.out_dir))
    try:
      s = play_fn(spec)
    except MatchSkipped as e:
      with lock:
        skipped.append({"pairing": pairing, "match_id": spec.match_id, "reason": str(e)})
      progress(f"  [{pairing}] {spec.match_id}: SKIPPED ({str(e)[:160]})")
      return None
    except Exception as e:  # pylint: disable=broad-exception-caught
      traceback.print_exc()
      with lock:
        failures.append({"pairing": pairing, "match_id": spec.match_id, "error": f"{type(e).__name__}: {e}"})
      progress(f"  [{pairing}] {spec.match_id}: FAILED ({type(e).__name__}: {str(e)[:160]})")
      return None
    with lock:
      done[0] += 1
      completed = done[0]
    progress(f"  [{pairing}] {spec.match_id}: {s['winner_config']} wins "
             f"{s['scores']['A']}-{s['scores']['B']} in {s['hands_played']} hands ({completed}/{len(specs)} done)")
    return s

  pair_key = lambda sp: (sp.seed, sp.team_a.display, sp.team_b.display)
  todo.sort(key=lambda sp: (*pair_key(sp), sp.swap))
  units = [list(g) for _, g in itertools.groupby(todo, key=pair_key)]
  if parallel > 1 and units:
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as ex:
      results = [r for rs in ex.map(lambda u: [_play(sp) for sp in u], units) for r in rs]
  else:
    results = [_play(sp) for u in units for sp in u]
  summaries.extend(r for r in results if r is not None)
  report = build_report(models, summaries, failures, skipped)
  report["code_version"] = truco_config.code_version()
  with open(os.path.join(out_root, "tournament.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False)
  return report


def build_report(models: Sequence[ModelConfig], summaries: list[dict[str, Any]],
                 failures: list[dict[str, str]] | None = None,
                 skipped: list[dict[str, str]] | None = None) -> dict[str, Any]:
  labels = [m.display for m in models]
  labels.extend(sorted({s["team_config"][t]["display"] for s in summaries for t in TEAMS} - set(labels)))
  anchor = next((m.display for m in models if m.kind == KIND_HEURISTIC), None)
  rat = truco_stats.compute_ratings(summaries, labels, anchor=anchor)
  by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
  for s in summaries:
    by_pair.setdefault(tuple(sorted((s["team_config"]["A"]["display"], s["team_config"]["B"]["display"]))), []).append(s)
  head_to_head: dict[str, dict[str, Any]] = {l: {} for l in labels}
  pairing_stats: dict[str, Any] = {}
  for (x, y), ss in by_pair.items():
    wx, n = sum(1 for s in ss if s["winner_config"] == x), len(ss)
    head_to_head[x][y] = {"wins": wx, "matches": n, "win_rate": wx / n, **rat["head_to_head"].get(x, {}).get(y, {})}
    head_to_head[y][x] = {"wins": n - wx, "matches": n, "win_rate": (n - wx) / n, **rat["head_to_head"].get(y, {}).get(x, {})}
    pairing_stats[f"{x} vs {y}"] = truco_stats.aggregate(ss)
  overall = truco_stats.aggregate(summaries)
  standings = []
  for l in labels:
    cfg, rm = overall["configs"].get(l), rat["models"].get(l, {})
    standings.append({
        **{k: rm.get(k) for k in ("bt_elo", "bt_elo_ci", "margin_strength",
                                  "margin_strength_ci", "win_rate_ci", "tier")},
        "model": l, "matches": cfg["matches"] if cfg else 0, "wins": cfg["wins"] if cfg else 0,
        "win_rate": cfg["match_win_rate"] if cfg else None,
        "net_points_per_hand": cfg["net_points_per_hand"] if cfg else None,
        "illegal_action_rate": cfg["illegal_action_rate"] if cfg else None,
        "cost_coverage": cfg["cost_coverage"] if cfg else None,
        "cost_per_match_usd": cfg["estimated_cost_per_match_usd"] if cfg else None,
    })
  standings.sort(key=lambda r: (r["bt_elo"] is None, -(r["bt_elo"] or 0), -(r["win_rate"] or 0)))
  return {
      "ratings": rat, "models": [m.to_dict() for m in models], "matches_played": len(summaries),
      "standings": standings, "head_to_head": head_to_head, "pairings": pairing_stats,
      "overall": overall, "failures": failures or [], "skipped": skipped or [],
  }


def format_report(report: dict[str, Any]) -> str:
  labels = [r["model"] for r in report["standings"]]
  w = max([len(l) for l in labels] + [8])
  f = lambda v, fmt: "n/a" if v is None else fmt.format(v)
  ci = lambda v, fmt: "n/a" if v is None else f"[{fmt.format(v[0])}, {fmt.format(v[1])}]"
  lines = [
      "Standings (all matches):",
      f"  {'tier':>4}  {'model':<{w}}  matches  wins  win rate  win-rate 95% CI  BT Elo  BT 95% CI"
      "          margin/pair  net/hand  illegal  $/match  priced",
  ]
  for r in report["standings"]:
    tier = "n/a" if r.get("tier") is None else str(r["tier"])
    lines.append(f"  {tier:>4}  {r['model']:<{w}}  {r['matches']:>7}  {r['wins']:>4}  {f(r['win_rate'], '{:8.3f}')}  "
                 f"{ci(r.get('win_rate_ci'), '{:.2f}'):>14}  {f(r.get('bt_elo'), '{:+.0f}'):>6}  "
                 f"{ci(r.get('bt_elo_ci'), '{:+.0f}'):>16}  {f(r.get('margin_strength'), '{:+.1f}'):>11}  "
                 f"{f(r['net_points_per_hand'], '{:+7.3f}')}  {f(r['illegal_action_rate'], '{:7.3f}')}  "
                 f"{f(r['cost_per_match_usd'], '{:7.3f}')}  {f(r['cost_coverage'], '{:.0%}')}")
  if rat := report.get("ratings"):
    status = rat.get("fit_status", "converged" if rat["connected"] else "disconnected")
    if status == "converged":
      anchor_text = (f"anchor: {rat['anchor']}" if rat.get("anchor") is not None
                     else "zero-centred (mean of rated models)")
      if rat.get("anchor_skipped"):
        anchor_text += f"; {rat['anchor_candidate']} not used as anchor: {rat['anchor_skipped']}"
      lines.append(
          f"Ratings: Bradley–Terry Elo ({anchor_text}, +{rat['prior_pseudo_wins']} pseudo-wins per side per pairing); "
          f"95% CIs from {rat['bootstrap']['resamples']} bootstrap resamples of whole seeds across pairings; "
          f"margin = points per duplicate pair; {rat['unpaired_matches']} unpaired match(es) excluded from margin.")
      if rat["bootstrap"].get("bt_failed_resamples", 0):
        lines.append(f"BT confidence intervals unavailable: {rat['bootstrap']['bt_failed_resamples']} "
                     "bootstrap fit(s) did not converge.")
      if rat.get("tiers") is not None:
        tier_text = " | ".join(f"{i}: {', '.join(t)}" for i, t in enumerate(rat["tiers"], start=1))
        lines.append("Tiers (each tier ahead of the next in ≥95% of bootstrap resamples; "
                     f"order within a tier is not significant): {tier_text}")
    else:
      lines.append({
          "no_matches": "Ratings unavailable: no matches.",
          "not_converged": "Ratings unavailable: Bradley–Terry solver did not converge.",
      }.get(status, "Ratings unavailable: comparison graph is disconnected."))
    if rat.get("bootstrap", {}).get("ms_failed_resamples", 0):
      lines.append(f"Margin confidence intervals unavailable: {rat['bootstrap']['ms_failed_resamples']} "
                   "bootstrap fit(s) did not converge or were disconnected.")
  cw = max(w, 12)
  lines.extend(["", "Head-to-head win rate (row beats column), matches in parentheses:",
                f"  {'':<{w}}  " + "  ".join(f"{l[:cw]:>{cw}}" for l in labels)])
  for a in labels:
    cells = [
        f"{'—':>{cw}}" if a == b else
        (f"{'n/a':>{cw}}" if (h := report["head_to_head"].get(a, {}).get(b)) is None
         else f"{h['win_rate']:.2f} ({h['matches']})".rjust(cw))
        for b in labels
    ]
    lines.append(f"  {a:<{w}}  " + "  ".join(cells))
  if report["failures"]:
    lines.append(f"\n{len(report['failures'])} match(es) failed and are excluded.")
  if report.get("skipped"):
    lines.append(f"\n{len(report['skipped'])} match(es) skipped (not started) and are excluded.")
  return "\n".join(lines)
