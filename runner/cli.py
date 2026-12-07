"""Match runner CLI (``run``, ``tournament``, ``replay``)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import traceback
from typing import Any

from runner import match as truco_match
from runner import stats as truco_stats
from runner import tournament as truco_tournament
from runner.config import ModelConfig


def _json_arg(text: str | None) -> dict[str, Any] | None:
  if text is None:
    return None
  if os.path.exists(text):
    with open(text, encoding="utf-8") as f:
      return json.load(f)
  return json.loads(text)


def model_config_from_args(slug: str, options: str | None, provider: str | None,
                           label: str | None, base_url: str | None,
                           max_reprompts: int, api_options: str | None) -> ModelConfig:
  """Build one team's config from the ``run`` flags (JSON flags may be file paths)."""
  return ModelConfig.from_entry({
      "slug": slug, "label": label, "base_url": base_url, "provider": _json_arg(provider),
      "model_options": _json_arg(options), "api_options": _json_arg(api_options),
  }, max_reprompts=max_reprompts)


def build_parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(prog="runner.cli", description="Truco LLM benchmark runner")
  sub = p.add_subparsers(dest="command", required=True)

  def add_common(sp: argparse.ArgumentParser, default_seeds: int) -> None:
    sp.add_argument("--seeds", type=int, default=default_seeds)
    sp.add_argument("--start-seed", type=int, default=0)
    sp.add_argument("--duplicate", action=argparse.BooleanOptionalAction, default=True,
                    help="also play each seed with teams swapped across seats")
    sp.add_argument("--num-players", type=int, default=4, choices=(2, 4, 6))
    sp.add_argument("--out", required=True, help="output directory")
    sp.add_argument("--parallel", type=int, default=1, help="matches to play concurrently")
    sp.add_argument("--max-reprompts", type=int, default=1)

  run = sub.add_parser("run", help="play seeded matches between two model configurations")
  for t in ("a", "b"):
    run.add_argument(f"--team-{t}", required=True,
                     help="OpenRouter slug, 'openai:<m>', 'anthropic:<m>', 'deepseek:<m>', "
                          "'kimi:<m>', 'decision:<slug>', 'random', or 'heuristic'")
    run.add_argument(f"--team-{t}-options", help="JSON dict or path: temperature, max_tokens, reasoning, ...")
    run.add_argument(f"--team-{t}-provider", help='JSON dict or path, e.g. {"order":["DeepInfra"],"allow_fallbacks":false}')
    run.add_argument(f"--team-{t}-label", help="display label for aggregate stats")
    run.add_argument(f"--team-{t}-api-options", help="JSON dict or path: timeout, referer, title, include_usage")
  add_common(run, default_seeds=1)
  run.add_argument("--base-url", help="override the chat-completions or decisions URL (self-hosted endpoints)")
  run.add_argument("--verbose", action="store_true")
  run.add_argument("--no-isolation-check", action="store_true",
                   help="skip the runtime hidden-card check on every prompt")

  tr = sub.add_parser("tournament", help="round-robin: every pairing of the given models")
  tr.add_argument("--models-file", required=True,
                  help='JSON list of {"slug","label","kind","provider","model_options","api_options","base_url"}')
  add_common(tr, default_seeds=100)
  tr.add_argument("--no-resume", action="store_true", help="replay matches that already have a summary")
  tr.add_argument("--exclude", action="append", default=[], metavar="LABEL_A/LABEL_B",
                  help="skip this pairing (repeatable)")
  tr.add_argument("--no-preflight", action="store_true", help="skip the one-request-per-model check")

  rp = sub.add_parser("replay", help="re-drive an engine_events.jsonl and verify byte-identity")
  rp.add_argument("path")
  rp.add_argument("--print", action="store_true", help="print the rebuilt replay events")
  return p


def cmd_run(args: argparse.Namespace) -> int:
  team_a = model_config_from_args(args.team_a, args.team_a_options, args.team_a_provider,
                                  args.team_a_label, args.base_url, args.max_reprompts,
                                  args.team_a_api_options)
  team_b = model_config_from_args(args.team_b, args.team_b_options, args.team_b_provider,
                                  args.team_b_label, args.base_url, args.max_reprompts,
                                  args.team_b_api_options)
  if team_a.display == team_b.display:
    team_a = ModelConfig(**{**team_a.to_dict_no_display(), "label": team_a.display + "#A"})
    team_b = ModelConfig(**{**team_b.to_dict_no_display(), "label": team_b.display + "#B"})
  os.makedirs(args.out, exist_ok=True)
  specs = [
      truco_match.make_spec(seed, team_a, team_b, num_players=args.num_players,
                            swap=swap, out_root=args.out)
      for seed in range(args.start_seed, args.start_seed + args.seeds)
      for swap in ((False, True) if args.duplicate else (False,))
  ]
  print(f"Playing {len(specs)} match(es): {team_a.display} vs {team_b.display} "
        f"(N={args.num_players}, duplicate={args.duplicate}) -> {args.out}")
  failures: list[dict[str, str]] = []
  lock = threading.Lock()

  def _play(spec):
    try:
      s = truco_match.play_match(spec, assert_isolation=not args.no_isolation_check, verbose=args.verbose)
    except Exception as e:  # pylint: disable=broad-exception-caught
      traceback.print_exc()
      with lock:
        failures.append({"match_id": spec.match_id, "error": f"{type(e).__name__}: {e}"})
      print(f"  {spec.match_id}: FAILED ({type(e).__name__}: {str(e)[:200]})", flush=True)
      return None
    print(f"  {spec.match_id}: Team {s['winner_team']} ({s['winner_config']}) wins "
          f"{s['scores']['A']}-{s['scores']['B']} in {s['hands_played']} hands", flush=True)
    return s

  if args.parallel > 1:
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
      results = list(ex.map(_play, specs))
  else:
    results = [_play(s) for s in specs]
  summaries = [r for r in results if r is not None]
  agg = truco_stats.aggregate(summaries)
  with open(os.path.join(args.out, "aggregate.json"), "w", encoding="utf-8") as f:
    json.dump({"aggregate": agg, "matches": summaries, "failures": failures}, f,
              indent=2, sort_keys=True, ensure_ascii=False)
  print()
  print(truco_stats.format_table(agg))
  if failures:
    print(f"\n{len(failures)} match(es) FAILED and are excluded from the aggregate:")
    for fail in failures:
      print(f"  {fail['match_id']}: {fail['error'][:300]}")
  print(f"\nWrote {os.path.join(args.out, 'aggregate.json')}")
  return 1 if failures else 0


def cmd_tournament(args: argparse.Namespace) -> int:
  with open(args.models_file, encoding="utf-8") as f:
    models = [ModelConfig.from_entry(e, max_reprompts=args.max_reprompts) for e in json.load(f)]
  exclude = []
  for item in args.exclude:
    if "/" not in item:
      raise SystemExit(f"--exclude expects LABEL_A/LABEL_B, got {item!r}")
    exclude.append(tuple(item.split("/", 1)))
  if not args.no_preflight:
    if errors := truco_tournament.preflight(models):
      for label, err in errors.items():
        print(f"PREFLIGHT FAILED for {label}: {err}", flush=True)
      return 2
    print("Preflight OK: every model answered one request.", flush=True)
  report = truco_tournament.run_tournament(
      models, seeds=range(args.start_seed, args.start_seed + args.seeds), out_root=args.out,
      duplicate=args.duplicate, parallel=args.parallel, num_players=args.num_players,
      resume=not args.no_resume, exclude=exclude, progress=lambda m: print(m, flush=True))
  print()
  print(truco_tournament.format_report(report))
  print(f"\nWrote {os.path.join(args.out, 'tournament.json')}")
  return 1 if report["failures"] else 0


def cmd_replay(args: argparse.Namespace) -> int:
  m, identical = truco_match.replay_file(args.path)
  print(f"Rebuilt match: winner Team {m.winner}, scores {m.scores}, "
        f"{len(m.hand_history)} hands, {len(m.events)} events")
  print("Event log byte-identical to the file: " + ("YES" if identical else "NO"))
  if args.print:
    sys.stdout.write(m.serialize_events())
  return 0 if identical else 1


def main(argv: list[str] | None = None) -> int:
  args = build_parser().parse_args(argv)
  return {"run": cmd_run, "tournament": cmd_tournament, "replay": cmd_replay}[args.command](args)


if __name__ == "__main__":
  sys.exit(main())
