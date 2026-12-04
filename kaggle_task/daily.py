"""Daily driver for the cheap-model Kaggle round-robin (run by launchd every 30 min).

Each invocation:
1. If a pushed run has finished, downloads outputs to ``runs/kaggle_cheap_rr_v<N>/``,
   updates ``retry_queue`` and ``next_seed``, and rebuilds the merged leaderboard.
2. If no run is pending and the rolling daily quota has refilled, renders
   ``truco_cheap_rr.py`` with queued seeds plus fresh seeds and pushes it.

  uv run python kaggle_task/daily.py            # one invocation
  uv run python kaggle_task/daily.py --dry-run  # report what it would do
  uv run python kaggle_task/daily.py --merge    # only rebuild the leaderboard
"""

from __future__ import annotations

import argparse
import collections
import datetime
import fcntl
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Any

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK = "truco-cheap-round-robin"
TASK_FILE = os.path.join(REPO, "kaggle_task", "truco_cheap_rr.py")
DATASET = "lfpmb1/truco-eval-wheels"
KERNEL = "lfpmb1/new-benchmark-task-2cbca"
STATE_DIR = os.path.join(REPO, "runs", "kaggle_daily")
STATE_FILE = os.path.join(STATE_DIR, "state.json")
RUNS = os.path.join(REPO, "runs")
SEEDS_PER_RUN = 7
REFILLED_BELOW_USD = 0.5
MAX_CONSECUTIVE_FAILURES = 2
MAX_SEED_ATTEMPTS = 2
KAGGLE = os.path.join(os.path.dirname(sys.executable), "kaggle")


def log(msg: str) -> None:
  print(f"{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}", flush=True)


def now_iso() -> str:
  return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def load_state() -> dict[str, Any]:
  if os.path.exists(STATE_FILE):
    with open(STATE_FILE, encoding="utf-8") as f:
      return json.load(f)
  return {"next_seed": 11, "next_label": 4, "pending": None, "consecutive_failures": 0,
          "paused": False, "history": []}


def save_state(state: dict[str, Any]) -> None:
  os.makedirs(STATE_DIR, exist_ok=True)
  tmp = STATE_FILE + ".tmp"
  with open(tmp, "w", encoding="utf-8") as f:
    json.dump(state, f, indent=2)
  os.replace(tmp, STATE_FILE)


def kaggle(*args: str, timeout: int = 600) -> str:
  out = subprocess.run([KAGGLE, *args], cwd=REPO, capture_output=True, text=True, timeout=timeout)
  if out.returncode != 0:
    raise RuntimeError(f"kaggle {' '.join(args)} failed ({out.returncode}): "
                       f"{(out.stderr or out.stdout)[-1000:]}")
  return out.stdout


def daily_quota() -> dict[str, Any]:
  from kaggle.api.kaggle_api_extended import KaggleApi  # pylint: disable=import-outside-toplevel

  api = KaggleApi()
  api.authenticate()
  with api.build_kaggle_client() as k:
    balances = k.models.model_proxy_api_client.get_model_proxy_quotas().to_dict()["quotaBalances"]
  daily = next(b for b in balances if b.get("refillPeriod") == "DAILY")
  monthly = next((b for b in balances if b.get("refillPeriod") == "MONTHLY"), {})
  return {"used": float(daily.get("quotaUsed", 0.0)), "allowed": float(daily["totalQuotaAllowed"]),
          "refill": daily.get("refillTime"), "monthly_used": float(monthly.get("quotaUsed", 0.0)),
          "monthly_allowed": float(monthly.get("totalQuotaAllowed", 0.0))}


def task_status() -> tuple[int | None, str | None]:
  text = kaggle("b", "t", "status", TASK)
  ver, st = re.search(r"^Version:\s+(\d+)", text, re.M), re.search(r"^Status:\s+(\w+)", text, re.M)
  return (int(ver.group(1)) if ver else None, st.group(1) if st else None)


def render_task(seeds: list[int], label: str) -> str:
  with open(TASK_FILE, encoding="utf-8") as f:
    src = f.read()
  src, n = re.subn(r"^SEEDS = .*$", f"SEEDS = {seeds}  # rendered by kaggle_task/daily.py ({label})",
                   src, count=1, flags=re.M)
  if n != 1:
    raise RuntimeError(f"no 'SEEDS = ...' line in {TASK_FILE}")
  path = os.path.join(STATE_DIR, f"truco_cheap_rr_{label}.py")
  os.makedirs(STATE_DIR, exist_ok=True)
  with open(path, "w", encoding="utf-8") as f:
    f.write(src)
  return path


def run_dir(label: str) -> str:
  return os.path.join(RUNS, f"kaggle_cheap_rr_{label}")


def played_seeds(directory: str) -> set[int]:
  """Seeds with a complete ``orig``+``dup`` pair in at least one pairing directory."""
  from runner.config import parse_match_id  # pylint: disable=import-outside-toplevel

  halves: dict[tuple[str, int], set[bool]] = {}
  for f in glob.glob(os.path.join(directory, "truco_runs", "*", "*", "summary.json")):
    match_dir = os.path.dirname(f)
    if parsed := parse_match_id(os.path.basename(match_dir)):
      halves.setdefault((os.path.basename(os.path.dirname(match_dir)), parsed[0]), set()).add(parsed[1])
  return {seed for (_, seed), swaps in halves.items() if swaps == {False, True}}


def load_report(directory: str) -> dict[str, Any] | None:
  path = os.path.join(directory, "truco_runs", "tournament.json")
  if not os.path.exists(path):
    return None
  with open(path, encoding="utf-8") as f:
    return json.load(f)


def classify_seeds(directory: str, report: dict[str, Any] | None,
                   seeds: list[int]) -> dict[int, str]:
  """Classify each seed as ``complete``, ``untouched``, or ``attempted``."""
  from runner import tournament  # pylint: disable=import-outside-toplevel
  from runner.config import parse_match_id  # pylint: disable=import-outside-toplevel

  played = played_seeds(directory)
  cap_refused: set[int] = set()
  other_failed: set[int] = set()
  if report is not None:
    entries = ([(e, e.get("reason", "")) for e in report.get("skipped") or []]
               + [(e, e.get("error", "")) for e in report.get("failures") or []])
    for entry, msg in entries:
      if parsed := parse_match_id(str(entry.get("match_id", ""))):
        (cap_refused if tournament.is_cap_refusal(str(msg)) else other_failed).add(parsed[0])
  started = {
      parsed[0] for d in glob.glob(os.path.join(directory, "truco_runs", "*", "seed*_*"))
      if os.path.isdir(d) and (parsed := parse_match_id(os.path.basename(d)))
  }
  return {
      s: ("complete" if s in played and s not in cap_refused
          else "untouched" if s not in started and s not in other_failed else "attempted")
      for s in seeds
  }


def migrate_retry_queue(state: dict[str, Any], runs_root: str) -> list[int]:
  """Initialize ``state["retry_queue"]`` once from history for pre-queue states."""
  history = state.get("history") or []
  pending_seeds = set((state.get("pending") or {}).get("seeds") or [])
  queued: set[int] = set()
  for i, entry in enumerate(history):
    directory = os.path.join(runs_root, f"kaggle_cheap_rr_{entry['label']}")
    if not os.path.isdir(directory):
      log(f"WARNING: migration: no run directory {directory} for {entry['label']}; skipped")
      continue
    later = {s for newer in history[i + 1:] for s in newer["seeds"]}
    cands = [s for s in entry["seeds"] if s < state["next_seed"] and s not in later and s not in pending_seeds]
    kinds = classify_seeds(directory, load_report(directory), cands)
    queued.update(s for s in cands if kinds[s] != "complete")
  state["retry_queue"] = [{"seed": s, "attempts": 1} for s in sorted(queued)]
  log(f"migration: retry queue {sorted(queued)} (1 attempt each)")
  return sorted(queued)


def collect(state: dict[str, Any], dry_run: bool) -> None:
  pending = state["pending"]
  version, status = task_status()
  if version != pending["task_version"]:
    log(f"pending {pending['label']} expects task version {pending['task_version']}, "
        f"Kaggle shows {version} ({status}); waiting")
    return
  if status not in ("Completed", "Errored", "Failed", "Cancelled"):
    log(f"{pending['label']} (task v{version}) still {status}")
    return
  out = run_dir(pending["label"])
  log(f"{pending['label']} finished ({status}); downloading outputs to {out}")
  if dry_run:
    return
  if os.path.exists(out):
    shutil.rmtree(out)
  os.makedirs(out)
  kaggle("kernels", "output", KERNEL, "-p", out, timeout=1800)
  seeds = played_seeds(out)
  report = load_report(out)
  matches = report["matches_played"] if report is not None else 0
  state["history"].append({**pending, "status": status, "matches": matches,
                           "seeds_played": sorted(seeds), "collected_at": now_iso()})
  state["pending"] = None
  if seeds & set(pending["seeds"]):
    queue = {item["seed"]: item["attempts"] for item in state["retry_queue"]}
    retried = {s: queue.pop(s) for s in pending["seeds"] if s in queue}
    fresh = [s for s in pending["seeds"] if s not in retried]
    kinds = classify_seeds(out, report, pending["seeds"])
    complete, requeued, dropped = [], [], []
    for seed in pending["seeds"]:
      if kinds[seed] == "complete":
        complete.append(seed)
        continue
      attempts = retried.get(seed, 0) + (kinds[seed] == "attempted")
      if attempts < MAX_SEED_ATTEMPTS:
        queue[seed] = attempts
        requeued.append((seed, attempts))
      else:
        dropped.append(seed)
        log(f"WARNING: {pending['label']}: seed {seed} is still incomplete after {attempts} attempts; dropped")
    state["retry_queue"] = [{"seed": s, "attempts": a} for s, a in sorted(queue.items())]
    if fresh:
      state["next_seed"] = max(state["next_seed"], max(fresh) + 1)
    state["consecutive_failures"] = 0
    log(f"{pending['label']}: {matches} matches; complete {complete}, requeued {requeued}, "
        f"dropped {dropped}; next seed {state['next_seed']}")
    merge_all()
  else:
    state["consecutive_failures"] += 1
    log(f"{pending['label']}: no matches for its seeds {pending['seeds']} (status {status}); "
        f"failure {state['consecutive_failures']}/{MAX_CONSECUTIVE_FAILURES}. Kernel log is in {out}")
    if state["consecutive_failures"] >= MAX_CONSECUTIVE_FAILURES:
      state["paused"] = True
      log(f"PAUSED after {MAX_CONSECUTIVE_FAILURES} consecutive failures; set \"paused\": false "
          f"in {STATE_FILE} once fixed")


def launch(state: dict[str, Any], dry_run: bool) -> None:
  quota = daily_quota()
  if quota["used"] >= REFILLED_BELOW_USD:
    log(f"daily quota ${quota['used']:.2f}/${quota['allowed']:.0f} used, refills {quota['refill']}; nothing to do")
    return
  if quota["monthly_allowed"] and quota["monthly_allowed"] - quota["monthly_used"] < quota["allowed"]:
    log(f"monthly quota ${quota['monthly_used']:.2f}/${quota['monthly_allowed']:.0f}: less than a full day left; not launching")
    return
  label = f"v{state['next_label']}"
  retries = [item["seed"] for item in state["retry_queue"]][:SEEDS_PER_RUN]
  seeds = retries + list(range(state["next_seed"], state["next_seed"] + SEEDS_PER_RUN - len(retries)))
  log(f"daily quota refilled (${quota['used']:.2f} used); launching {label} with seeds {seeds} (retrying {retries})")
  if dry_run:
    return
  path = render_task(seeds, label)
  before, _ = task_status()
  expected = (before or 0) + 1
  push_error = None
  try:
    kaggle("b", "t", "push", TASK, "-f", path, "-d", DATASET)
  except RuntimeError as e:
    push_error = e
  after, status = before, None
  for _ in range(18):
    after, status = task_status()
    if after is not None and after >= expected:
      break
    time.sleep(10)
  if after is None or after < expected:
    raise RuntimeError(f"push did not create task version {expected} (Kaggle shows {after}): {push_error}")
  state["pending"] = {"label": label, "seeds": seeds, "task_version": after, "pushed_at": now_iso()}
  state["next_label"] += 1
  log(f"pushed {label} as task version {after} ({status})"
      + (f"; the CLI reported {push_error}" if push_error else ""))


def merge_all(runs_root: str | None = None) -> dict[str, Any]:
  """Merge runs; later copies win, only complete pairs count, and exclusions are reported."""
  from runner import tournament  # pylint: disable=import-outside-toplevel
  from runner.config import ModelConfig, parse_match_id  # pylint: disable=import-outside-toplevel

  root = RUNS if runs_root is None else runs_root
  order = lambda d: int(m.group(1) or 1) if (m := re.search(r"kaggle_cheap_rr(?:_v(\d+))?$", d)) else 0
  dirs = sorted((d for d in glob.glob(os.path.join(root, "kaggle_cheap_rr*")) if os.path.isdir(d)), key=order)
  merged: dict[tuple[str, str], dict[str, Any]] = {}
  sources: dict[tuple[str, str], str] = {}
  superseded, run_versions = [], []
  models: dict[str, dict[str, Any]] = {}
  for d in dirs:
    run_name = os.path.basename(d)
    report_path = os.path.join(d, "truco_runs", "tournament.json")
    if os.path.exists(report_path):
      with open(report_path, encoding="utf-8") as f:
        tj = json.load(f)
      run_versions.append({"run": run_name, "code_version": tj.get("code_version")})
      for m in tj.get("models", []):
        models[m["display"]] = m
    else:
      run_versions.append({"run": run_name, "code_version": None})
    for p in glob.glob(os.path.join(d, "truco_runs", "*", "*", "summary.json")):
      key = (os.path.basename(os.path.dirname(os.path.dirname(p))), os.path.basename(os.path.dirname(p)))
      if key in merged:
        superseded.append({"pairing": key[0], "match_id": key[1], "kept": run_name, "dropped": sources[key]})
      with open(p, encoding="utf-8") as f:
        merged[key] = json.load(f)
      sources[key] = run_name

  seeds = {k: parse_match_id(k[1]) for k in merged}
  halves: dict[tuple[str, int], set[bool]] = collections.defaultdict(set)
  for (pairing, _), parsed in seeds.items():
    if parsed:
      halves[(pairing, parsed[0])].add(parsed[1])
  paired = lambda k: seeds[k] is not None and halves[(k[0], seeds[k][0])] == {False, True}

  balanced = [s for k, s in merged.items() if paired(k)]
  unpaired_excluded = sorted(
      [{"pairing": p, "match_id": mid, "run": sources[(p, mid)]} for p, mid in merged if not paired((p, mid))],
      key=lambda item: (item["pairing"], item["match_id"], item["run"]))
  superseded.sort(key=lambda item: (item["pairing"], item["match_id"], item["dropped"]))
  report = tournament.build_report([ModelConfig.from_entry(m) for m in models.values()], balanced)
  report.update({"superseded": superseded, "unpaired_excluded": unpaired_excluded, "runs": run_versions})
  with open(os.path.join(root, "kaggle_cheap_rr_merged_tournament.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, sort_keys=True, ensure_ascii=False)

  lines = [
      f"Merged Kaggle cheap round-robin, {now_iso()}: {len(balanced)} matches in complete "
      f"orig+dup pairs ({len(unpaired_excluded)} unpaired excluded, {len(superseded)} "
      f"superseded by later runs), runs: {', '.join(os.path.basename(d) for d in dirs)}",
      "", tournament.format_report(report), "",
      "Bootstrap 95% CIs (resampling whole seeds across pairings):",
  ]
  for r in report["standings"]:
    if n := r["matches"]:
      wr_lo, wr_hi = r["win_rate_ci"] or (float("nan"), float("nan"))
      line = f"  {r['model']:<22} {r['wins']}/{n} = {r['wins'] / n:.3f}  [{wr_lo:.2f}, {wr_hi:.2f}]"
      if r["bt_elo"] is not None and r["bt_elo_ci"]:
        line += f"   BT Elo {r['bt_elo']:+.0f} [{r['bt_elo_ci'][0]:+.0f}, {r['bt_elo_ci'][1]:+.0f}]"
      lines.append(line)
  if superseded:
    lines += ["", "Superseded (later run kept):"] + [
        f"  {s['pairing']} {s['match_id']}: kept {s['kept']}, dropped {s['dropped']}" for s in superseded]
  if unpaired_excluded:
    lines += ["", "Unpaired, excluded:"] + [
        f"  {u['pairing']} {u['match_id']} ({u['run']})" for u in unpaired_excluded]
  lb_path = os.path.join(root, "kaggle_cheap_rr_leaderboard.txt")
  with open(lb_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
  log(f"merged leaderboard: {len(balanced)} matches, {len(superseded)} superseded -> {lb_path}")
  return report


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--dry-run", action="store_true")
  parser.add_argument("--merge", action="store_true")
  args = parser.parse_args()
  if args.merge:
    merge_all()
    return 0
  os.makedirs(STATE_DIR, exist_ok=True)
  with open(os.path.join(STATE_DIR, "daily.lock"), "w", encoding="utf-8") as lock:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      log("another invocation is running; exiting")
      return 0
    state = load_state()
    if state.get("paused"):
      log(f"paused (see {STATE_FILE}); exiting")
      return 0
    try:
      if "retry_queue" not in state:
        migrate_retry_queue(state, RUNS)
      if state["pending"]:
        collect(state, args.dry_run)
      if not state["pending"] and not state.get("paused"):
        launch(state, args.dry_run)
    except Exception as e:  # pylint: disable=broad-exception-caught
      log(f"ERROR {type(e).__name__}: {e}")
      return 1
    finally:
      if not args.dry_run:
        save_state(state)
  return 0


if __name__ == "__main__":
  sys.exit(main())
