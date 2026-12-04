"""Aggregate match statistics and schedule-adjusted Bradley–Terry / margin ratings.

Ratings fit:
* Bradley–Terry Elo (``400·log10``) on match wins with ``PRIOR_PSEUDO_WINS`` per
  side per played pairing via safeguarded Newton iteration.
* Margin strength: least-squares ``pair_margin ≈ s_x - s_y`` over complete
  duplicate pairs (points per duplicate pair).
* Anchor: fixed at 0 only when the candidate has >= ``MIN_ANCHOR_PAIRS`` complete
  pairs against every other rated model; otherwise mean-zero.
* 95% CIs and tiers (≥ ``TIER_CONFIDENCE`` separation): whole-seed cluster
  bootstrap with fixed RNG seed, redrawing up to ``MAX_BOOTSTRAP_REDRAWS`` when a
  sample omits a model or disconnects an otherwise connected graph.
"""

from __future__ import annotations

import collections
import math
import random
from typing import Any, Iterable, Sequence

from truco import TEAMS, other_team

# ------------------------------------------------------------------ aggregate

_SUM_KEYS = (
    "decisions", "model_decisions", "illegal_responses", "fallbacks", "folds",
    "fold_opportunities", "raise_calls", "raise_opportunities", "responses",
    "accepts", "declines", "raise_backs", "mao_play", "mao_forfeit", "talk_lines",
    "requests", "cost_responses", "prompt_tokens", "completion_tokens", "reasoning_tokens",
    "cost_usd", "generation_secs",
)


def _rate(num: float, den: float) -> float | None:
  return None if not den else num / den


def aggregate(summaries: Iterable[dict[str, Any]]) -> dict[str, Any]:
  """Aggregate match counters and rates per model configuration."""
  per: dict[str, dict[str, Any]] = {}
  matches = 0
  for s in summaries:
    matches += 1
    for team in TEAMS:
      label = s["team_config"][team]["display"]
      agg = per.setdefault(label, {
          "matches": 0, "wins": 0, "points": 0, "net_points": 0, "hands": 0,
          "providers": collections.Counter(), **{k: 0 for k in _SUM_KEYS},
      })
      agg["matches"] += 1
      agg["wins"] += int(s["winner_team"] == team)
      agg["points"] += s["scores"][team]
      agg["net_points"] += s["scores"][team] - s["scores"][other_team(team)]
      agg["hands"] += s["hands_played"]
      ts = s["team_stats"][team]
      for k in _SUM_KEYS:
        if k not in ("cost_responses", "cost_usd"):
          agg[k] += ts.get(k, 0) or 0
      if "cost_responses" in ts:
        cost_responses = ts.get("cost_responses", 0) or 0
        agg["cost_usd"] += ts.get("cost_usd", 0) or 0
      elif ts.get("cost_known", True):
        cost_responses = ts.get("requests", 0) or 0
        agg["cost_usd"] += ts.get("cost_usd", 0) or 0
      else:
        cost_responses = 0
      agg["cost_responses"] += cost_responses
      agg["providers"].update(ts.get("providers", {}))

  configs: dict[str, Any] = {}
  for label, a in per.items():
    cpr = _rate(a["cost_usd"], a["cost_responses"])
    configs[label] = {
        "matches": a["matches"], "wins": a["wins"],
        "match_win_rate": _rate(a["wins"], a["matches"]),
        "points_per_hand": _rate(a["points"], a["hands"]),
        "net_points_per_hand": _rate(a["net_points"], a["hands"]),
        "hands_per_match": _rate(a["hands"], a["matches"]),
        "illegal_action_rate": _rate(a["illegal_responses"], a["model_decisions"]),
        "fallback_rate": _rate(a["fallbacks"], a["model_decisions"]),
        "fold_rate": _rate(a["folds"], a["fold_opportunities"]),
        "raise_call_rate": _rate(a["raise_calls"], a["raise_opportunities"]),
        "accept_rate": _rate(a["accepts"], a["responses"]),
        "decline_rate": _rate(a["declines"], a["responses"]),
        "raise_back_rate": _rate(a["raise_backs"], a["responses"]),
        "mao_forfeit_rate": _rate(a["mao_forfeit"], a["mao_play"] + a["mao_forfeit"]),
        "talk_rate": _rate(a["talk_lines"], a["decisions"]),
        "prompt_tokens_per_match": _rate(a["prompt_tokens"], a["matches"]),
        "completion_tokens_per_match": _rate(a["completion_tokens"], a["matches"]),
        "reasoning_tokens_per_match": _rate(a["reasoning_tokens"], a["matches"]),
        "requests_per_match": _rate(a["requests"], a["matches"]),
        "cost_coverage": _rate(a["cost_responses"], a["requests"]),
        "cost_per_request_usd": cpr,
        "estimated_cost_per_match_usd": None if cpr is None else _rate(cpr * a["requests"], a["matches"]),
        "total_cost_usd": a["cost_usd"] if a["cost_responses"] else None,
        "generation_secs_per_match": _rate(a["generation_secs"], a["matches"]),
        "providers": dict(a["providers"]),
        "totals": {k: a[k] for k in _SUM_KEYS},
    }
  return {"matches": matches, "configs": configs}


def _fmt(v: Any) -> str:
  if v is None:
    return "n/a"
  return (f"{v:.3f}" if abs(v) < 100 else f"{v:,.0f}") if isinstance(v, float) else str(v)


def format_table(agg: dict[str, Any]) -> str:
  rows = [
      ("matches", "matches"), ("match win rate", "match_win_rate"),
      ("net points per hand", "net_points_per_hand"), ("hands per match", "hands_per_match"),
      ("illegal-action rate", "illegal_action_rate"), ("fallback rate", "fallback_rate"),
      ("fold rate", "fold_rate"), ("raise call rate", "raise_call_rate"),
      ("accept rate", "accept_rate"), ("decline rate", "decline_rate"),
      ("raise-back rate", "raise_back_rate"), ("mão de onze forfeit rate", "mao_forfeit_rate"),
      ("talk rate", "talk_rate"), ("requests / match", "requests_per_match"),
      ("prompt tokens / match", "prompt_tokens_per_match"),
      ("completion tokens / match", "completion_tokens_per_match"),
      ("reasoning tokens / match", "reasoning_tokens_per_match"),
      ("priced responses", "cost_coverage"),
      ("est. cost / match (USD)", "estimated_cost_per_match_usd"),
      ("known cost (USD)", "total_cost_usd"),
  ]
  labels = list(agg["configs"])
  width = max([len(r[0]) for r in rows] + [10])
  col = max([len(l) for l in labels] + [12])
  lines = [f"{'':<{width}}  " + "  ".join(f"{l:>{col}}" for l in labels)]
  lines.extend(f"{name:<{width}}  " + "  ".join(f"{_fmt(agg['configs'][l][key]):>{col}}" for l in labels)
               for name, key in rows)
  lines.extend(f"providers for {l}: {agg['configs'][l]['providers']}"
               for l in labels if agg["configs"][l]["providers"])
  return "\n".join(lines)


# ------------------------------------------------------------------ ratings

PRIOR_PSEUDO_WINS = 0.5
ELO_PER_LOG = 400.0 / math.log(10.0)
DEFAULT_RESAMPLES = 1000
DEFAULT_BOOTSTRAP_SEED = 0
MIN_ANCHOR_PAIRS = 20
MAX_BOOTSTRAP_REDRAWS = 100
TIER_CONFIDENCE = 0.95

Pair = tuple[str, str]


def _team_of(summary: dict[str, Any], label: str) -> str:
  teams = [t for t in TEAMS if summary["team_config"][t]["display"] == label]
  if len(teams) != 1:
    raise ValueError(f"label {label!r} must fill exactly one team in match {summary.get('match_id')!r}")
  return teams[0]


def build_units(summaries: Iterable[dict[str, Any]]) -> dict[Pair, list[dict[str, Any]]]:
  """Group matches into ``(pairing, seed)`` units keyed by the sorted label pair."""
  grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = collections.defaultdict(list)
  for s in summaries:
    x, y = sorted(s["team_config"][t]["display"] for t in TEAMS)
    if x == y:
      raise ValueError(f"both teams have label {x!r} in match {s.get('match_id')!r}")
    tx, ty = _team_of(s, x), _team_of(s, y)
    grouped[(x, y, int(s["seed"]))].append({
        "swap": bool(s["swap"]), "x_won": s["winner_config"] == x,
        "margin_x": int(s["scores"][tx]) - int(s["scores"][ty]),
    })
  units: dict[Pair, list[dict[str, Any]]] = collections.defaultdict(list)
  for x, y, seed in sorted(grouped):
    matches = sorted(grouped[(x, y, seed)], key=lambda m: m["swap"])
    complete = [m["swap"] for m in matches] == [False, True]
    units[(x, y)].append({
        "seed": seed, "matches": matches, "complete": complete,
        "pair_margin_x": sum(m["margin_x"] for m in matches) if complete else None,
    })
  return dict(units)


def _tally(units_by_pair: dict[Pair, list[dict[str, Any]]]):
  wins: dict[Pair, float] = collections.defaultdict(float)
  record: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
  margins: list[tuple[str, str, float]] = []
  for (x, y), units in units_by_pair.items():
    for u in units:
      for m in u["matches"]:
        winner, loser = (x, y) if m["x_won"] else (y, x)
        wins[(winner, loser)] += 1
        record[winner][0] += 1
        record[x][1] += 1
        record[y][1] += 1
      if u["complete"]:
        margins.append((x, y, float(u["pair_margin_x"])))
  return wins, record, margins


def _connected(nodes: Sequence[str], edges: Iterable[Pair]) -> bool:
  if not nodes:
    return False
  adj: dict[str, set[str]] = {n: set() for n in nodes}
  for a, b in edges:
    adj[a].add(b)
    adj[b].add(a)
  seen, stack = {nodes[0]}, [nodes[0]]
  while stack:
    for nb in adj[stack.pop()]:
      if nb not in seen:
        seen.add(nb)
        stack.append(nb)
  return len(seen) == len(nodes)


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
  """Gaussian elimination with partial pivoting (small dense systems)."""
  n = len(b)
  m = [row[:] + [b[i]] for i, row in enumerate(a)]
  for c in range(n):
    piv = max(range(c, n), key=lambda r: abs(m[r][c]))
    if abs(m[piv][c]) < 1e-12:
      raise ValueError("singular system")
    m[c], m[piv] = m[piv], m[c]
    for r in range(c + 1, n):
      f = m[r][c] / m[c][c]
      for k in range(c, n + 1):
        m[r][k] -= f * m[c][k]
  x = [0.0] * n
  for r in range(n - 1, -1, -1):
    x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
  return x


def fit_bradley_terry(
    wins: dict[Pair, float], *, prior: float = PRIOR_PSEUDO_WINS,
    init: dict[str, float] | None = None, tol: float = 1e-9, max_iter: int = 5000,
) -> dict[str, float] | None:
  """Bradley–Terry log-strengths (natural log, mean zero) from pairwise win counts."""
  pairs = {tuple(sorted(k)) for k, v in wins.items() if v > 0}
  players = sorted({p for pair in pairs for p in pair})
  if not players or not _connected(players, pairs):
    return None
  games: dict[str, list[tuple[str, float]]] = {p: [] for p in players}
  for i, j in sorted(pairs):
    n = wins.get((i, j), 0.0) + wins.get((j, i), 0.0) + 2 * prior
    games[i].append((j, n))
    games[j].append((i, n))
  idx = {p: i for i, p in enumerate(players)}
  logp = {p: (init or {}).get(p, 0.0) for p in players}
  if not all(math.isfinite(v) for v in logp.values()):
    return None
  shift = logp[players[0]]
  logp = {p: v - shift for p, v in logp.items()}

  def state(values):
    loss = 0.0
    grad = [0.0] * len(players)
    hess = [[0.0] * len(players) for _ in players]
    for i, player in enumerate(players):
      for opp, n in games[player]:
        j = idx[opp]
        d = values[player] - values[opp]
        q = math.exp(-abs(d))
        p, comp = (1 / (1 + q), q / (1 + q)) if d >= 0 else (q / (1 + q), 1 / (1 + q))
        w_ij, w_ji = wins.get((player, opp), 0.0) + prior, wins.get((opp, player), 0.0) + prior
        grad[i] += w_ij * comp - w_ji * p
        curv = n * q / (1 + q) ** 2
        hess[i][i] += curv
        hess[i][j] -= curv
        if i < j:
          loss += w_ij * max(-d, 0) + w_ji * max(d, 0) + n * math.log1p(q)
    return loss, grad, hess

  for _ in range(max_iter):
    loss, grad, hess = state(logp)
    try:
      step = [0.0] + _solve([row[1:] for row in hess[1:]], grad[1:])
    except ValueError:
      return None
    if not math.isfinite(loss) or not all(math.isfinite(v) for v in step):
      return None
    if max(abs(v) for v in step) < tol:
      mean = sum(logp.values()) / len(logp)
      return {p: v - mean for p, v in logp.items()}
    improvement = sum(g * s for g, s in zip(grad, step))
    rate = 1.0
    for _ in range(50):
      cand = {p: logp[p] + rate * step[i] for i, p in enumerate(players)}
      if state(cand)[0] <= loss - 1e-4 * rate * improvement + 1e-12 * max(1.0, loss):
        logp = cand
        break
      rate *= 0.5
    else:
      return None
  return None


def fit_margin_strength(margins: Sequence[tuple[str, str, float]]) -> dict[str, float] | None:
  """Least-squares strengths (mean zero) with ``margin ≈ s_x − s_y``; None if disconnected."""
  players = sorted({p for x, y, _ in margins for p in (x, y)})
  if not players or not _connected(players, [(x, y) for x, y, _ in margins]):
    return None
  idx, n = {p: k for k, p in enumerate(players)}, len(players)
  lap, rhs = [[0.0] * n for _ in range(n)], [0.0] * n
  for x, y, m in margins:
    i, j = idx[x], idx[y]
    lap[i][i] += 1; lap[j][j] += 1; lap[i][j] -= 1; lap[j][i] -= 1
    rhs[i] += m; rhs[j] -= m
  sol = [0.0] + (_solve([row[1:] for row in lap[1:]], rhs[1:]) if n > 1 else [])
  mean = sum(sol) / n
  return {p: sol[idx[p]] - mean for p in players}


def _anchored(values: dict[str, float] | None, anchor: str | None,
              scale: float = 1.0) -> dict[str, float] | None:
  if values is None:
    return None
  shift = values[anchor] if anchor in values else 0.0
  return {k: (v - shift) * scale for k, v in values.items()}


def _ci(samples: list[float]) -> list[float] | None:
  if not samples:
    return None
  s = sorted(samples)
  def pct(q: float) -> float:
    pos = q * (len(s) - 1)
    lo = math.floor(pos)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo)
  return [pct(0.025), pct(0.975)]


def _pairing_stats(units_by_pair: dict[Pair, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
  out: dict[str, dict[str, Any]] = collections.defaultdict(dict)
  for (x, y), units in units_by_pair.items():
    complete = [u for u in units if u["complete"]]
    won = sum(1 for u in complete if all(m["x_won"] for m in u["matches"]))
    lost = sum(1 for u in complete if not any(m["x_won"] for m in u["matches"]))
    mean = (sum(u["pair_margin_x"] for u in complete) / len(complete)) if complete else None
    out[x][y] = {"pairs": len(complete), "pair_margin_mean": mean,
                 "pair_record": {"won": won, "split": len(complete) - won - lost, "lost": lost}}
    out[y][x] = {"pairs": len(complete), "pair_margin_mean": None if mean is None else -mean,
                 "pair_record": {"won": lost, "split": len(complete) - won - lost, "lost": won}}
  return dict(out)


def compute_ratings(
    summaries: Iterable[dict[str, Any]], labels: Sequence[str] = (), *,
    anchor: str | None = None, min_anchor_pairs: int = MIN_ANCHOR_PAIRS,
    resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
  """BT Elo, margin strength, win rate, 95% cluster-bootstrap CIs, and tiers."""
  units_by_pair = build_units(summaries)
  seen = sorted({p for pair in units_by_pair for p in pair})
  all_labels = list(dict.fromkeys([*labels, *seen]))
  wins, record, margins = _tally(units_by_pair)
  connected = _connected(seen, units_by_pair)
  logp = fit_bradley_terry(wins)
  fit_status = ("converged" if logp is not None else "no_matches" if not seen
                else "disconnected" if not connected else "not_converged")

  used_anchor, anchor_skipped = None, None
  if anchor is not None:
    if anchor not in seen:
      anchor_skipped = "no matches"
    else:
      pair_counts = [
          (sum(1 for u in units_by_pair.get(tuple(sorted((anchor, opp))), ()) if u["complete"]), opp)
          for opp in seen if opp != anchor
      ]
      if not pair_counts:
        anchor_skipped = "no matches"
      else:
        fewest, opp = min(pair_counts)
        if fewest < min_anchor_pairs:
          anchor_skipped = f"fewer than {min_anchor_pairs} complete pairs vs {opp} ({fewest})"
        else:
          used_anchor = anchor

  bt = _anchored(logp, used_anchor, ELO_PER_LOG)
  ms = _anchored(fit_margin_strength(margins), used_anchor)

  bt_s: dict[str, list[float]] = collections.defaultdict(list)
  ms_s: dict[str, list[float]] = collections.defaultdict(list)
  wr_s: dict[str, list[float]] = collections.defaultdict(list)
  bt_replicates: list[dict[str, float]] = []
  rng = random.Random(seed)
  bt_failed = ms_failed = redraws = 0
  ms_nodes = sorted({p for x, y, _ in margins for p in (x, y)})
  ms_connected = _connected(ms_nodes, [(x, y) for x, y, _ in margins])

  all_seeds = sorted({u["seed"] for us in units_by_pair.values() for u in us})
  units_by_seed: dict[int, list[tuple[Pair, dict[str, Any]]]] = collections.defaultdict(list)
  for pair, us in units_by_pair.items():
    for u in us:
      units_by_seed[u["seed"]].append((pair, u))

  def draw_sample() -> dict[Pair, list[dict[str, Any]]]:
    if not all_seeds:
      return {}
    sample: dict[Pair, list[dict[str, Any]]] = collections.defaultdict(list)
    for _ in all_seeds:
      for pair, u in units_by_seed[rng.choice(all_seeds)]:
        sample[pair].append(u)
    return dict(sample)

  for _ in range(resamples):
    sample = draw_sample()
    for _ in range(MAX_BOOTSTRAP_REDRAWS + 1):
      s_seen = {l for pair, us in sample.items() if us for l in pair}
      valid = (set(seen).issubset(s_seen)
               and (not connected or _connected(seen, [p for p, us in sample.items() if us]))
               and (not ms_connected or _connected(
                   ms_nodes, [p for p, us in sample.items() if any(u["complete"] for u in us)])))
      if valid:
        break
      sample = draw_sample()
      redraws += 1
    else:
      redraws -= 1  # last draw hit cap without checking again
    w, rec, mg = _tally(sample)
    if logp is not None:
      s_fit = fit_bradley_terry(w, init=logp, tol=1e-7)
      if s_fit is None or not set(logp) <= set(s_fit):
        bt_failed += 1
      s_bt = _anchored(s_fit, used_anchor, ELO_PER_LOG)
      if s_bt is not None:
        bt_replicates.append(s_bt)
        for k, v in s_bt.items():
          bt_s[k].append(v)
    s_ms = _anchored(fit_margin_strength(mg), used_anchor)
    if ms is not None and (s_ms is None or not set(ms) <= set(s_ms)):
      ms_failed += 1
    for k, v in (s_ms or {}).items():
      ms_s[k].append(v)
    for k, (wn, n) in rec.items():
      wr_s[k].append(wn / n)

  complete_pairs = collections.Counter(
      p for (x, y), us in units_by_pair.items() for u in us if u["complete"] for p in (x, y))

  tier_order = sorted(bt or {}, key=lambda l: (-(bt or {})[l], l))
  tier_separation: list[dict[str, Any]] | None = None
  tiers: list[list[str]] | None = None
  if bt is not None and bt_failed == 0:
    tier_separation, boundaries = [], set()
    for cut in range(1, len(tier_order)):
      top, rest = set(tier_order[:cut]), set(tier_order[cut:])
      sep = sum(
          all(l in rep for l in tier_order)
          and min(rep[l] for l in top) > max(rep[l] for l in rest)
          for rep in bt_replicates
      ) / len(bt_replicates) if bt_replicates else 0.0
      tier_separation.append({"after": tier_order[cut - 1], "separation": sep})
      if sep >= TIER_CONFIDENCE:
        boundaries.add(cut)
    tiers, start = [], 0
    for end in sorted((*boundaries, len(tier_order))):
      tiers.append(tier_order[start:end])
      start = end

  tier_by_model = {l: i for i, grp in enumerate(tiers or (), start=1) for l in grp}
  models = {
      l: {
          "matches": record[l][1] if l in record else 0,
          "complete_pairs": complete_pairs[l],
          "win_rate": (record[l][0] / record[l][1]) if record.get(l) and record[l][1] else None,
          "win_rate_ci": _ci(wr_s.get(l, [])),
          "bt_elo": None if bt is None else bt.get(l),
          "bt_elo_ci": _ci(bt_s.get(l, [])) if bt is not None and l in bt and bt_failed == 0 else None,
          "margin_strength": None if ms is None else ms.get(l),
          "margin_strength_ci": _ci(ms_s.get(l, [])) if ms is not None and l in ms and ms_failed == 0 else None,
          "tier": tier_by_model.get(l),
      }
      for l in all_labels
  }
  return {
      "method": "bradley_terry", "scale": "elo",
      "anchor": used_anchor, "anchor_candidate": anchor,
      "anchor_min_pairs": min_anchor_pairs, "anchor_skipped": anchor_skipped,
      "prior_pseudo_wins": PRIOR_PSEUDO_WINS, "connected": connected, "fit_status": fit_status,
      "unpaired_matches": sum(len(u["matches"]) for us in units_by_pair.values() for u in us if not u["complete"]),
      "bootstrap": {"resamples": resamples, "unit": "seed", "strata": None, "seed": seed,
                    "bt_failed_resamples": bt_failed, "ms_failed_resamples": ms_failed, "redraws": redraws},
      "tier_confidence": TIER_CONFIDENCE, "tiers": tiers, "tier_separation": tier_separation,
      "models": models, "head_to_head": _pairing_stats(units_by_pair),
  }
