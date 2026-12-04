"""Executable architectural, convention, and benchmark-invariant checks.

Replaces prose guidelines in AGENTS.md with fast static and behavioral tests so
layer boundaries, coding conventions, model-kind wiring, and benchmark-defining
surfaces are enforced automatically.
"""

from __future__ import annotations

import ast
import dataclasses
import glob
import hashlib
import inspect
import json
import os
import re
import sys
import tokenize
from typing import get_args

import models as truco_models
from runner import agents as truco_agents
from runner import cli as truco_cli
from runner import config as truco_config
from runner import match as truco_match
from runner import prompts as truco_prompts
from runner import stats as truco_stats
from runner import tournament as truco_tournament
import truco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPTIONAL_SDKS = frozenset({"requests", "anthropic", "kaggle_benchmarks", "openai"})

# Golden hashes for benchmark-defining surfaces. Changing any of these starts a
# new benchmark version: old and new results must not be merged into one leaderboard.
_SYSTEM_INSTRUCTION_SHA256 = "19362cd86192ee94733b380ecb36193559130e3713d2fb3b77ced50ecdb3e8ff"
_LLM_TEMPLATES_SHA256 = "ecc48aaaf38422800cdc8e275f78a0b20d3bf1468c8a49d4088b14348d603ba3"
_HEURISTIC_SEED0_EVENTS_SHA256 = "ca2ae4c2854348f1b2e35e8f938e92e2520b8f673e3e5f8779e275ee47934373"


def _source_files() -> list[str]:
  return (
      [os.path.join(ROOT, "truco.py"), os.path.join(ROOT, "models.py")]
      + sorted(glob.glob(os.path.join(ROOT, "runner", "*.py")))
      + sorted(glob.glob(os.path.join(ROOT, "kaggle_task", "*.py")))
  )


def _all_python_files() -> list[str]:
  return _source_files() + sorted(glob.glob(os.path.join(ROOT, "tests", "*.py")))


def _parse(path: str) -> ast.Module:
  with open(path, encoding="utf-8") as f:
    return ast.parse(f.read(), filename=path)


def _imported_roots(node: ast.AST, *, top_level_only: bool = False) -> set[str]:
  roots: set[str] = set()
  nodes = node.body if top_level_only and isinstance(node, ast.Module) else ast.walk(node)
  for item in nodes:
    if isinstance(item, ast.Import):
      for alias in item.names:
        roots.add(alias.name.split(".", 1)[0])
    elif isinstance(item, ast.ImportFrom) and item.module:
      roots.add(item.module.split(".", 1)[0])
  return roots


def test_layer_import_boundaries():
  # Layer 1: truco.py must use stdlib only (no runner, models, harness, or network SDKs).
  truco_imports = _imported_roots(_parse(os.path.join(ROOT, "truco.py")))
  non_stdlib = truco_imports - sys.stdlib_module_names
  assert non_stdlib == set(), f"truco.py must import stdlib only, found: {sorted(non_stdlib)}"

  # Layer 2: models.py may not import downward-breaking layers or eager optional SDKs.
  models_tree = _parse(os.path.join(ROOT, "models.py"))
  models_all = _imported_roots(models_tree)
  assert not (models_all & {"runner", "kaggle_task"}), (
      f"models.py must not import runner/kaggle_task: {sorted(models_all)}"
  )
  models_top = _imported_roots(models_tree, top_level_only=True)
  assert not (models_top & OPTIONAL_SDKS), (
      f"models.py must lazy-import optional SDKs inside functions: {sorted(models_top & OPTIONAL_SDKS)}"
  )

  # Layer 3: runner/*.py may not import kaggle_task or eager optional SDKs.
  for path in sorted(glob.glob(os.path.join(ROOT, "runner", "*.py"))):
    tree = _parse(path)
    all_imp = _imported_roots(tree)
    assert "kaggle_task" not in all_imp, f"{path} must not import kaggle_task"
    top_imp = _imported_roots(tree, top_level_only=True)
    leaked = top_imp & OPTIONAL_SDKS
    assert not leaked, f"{path} must lazy-import optional SDKs: {sorted(leaked)}"


def test_model_kind_exhaustiveness():
  declared = {
      getattr(truco_config, name)
      for name in dir(truco_config)
      if name.startswith("KIND_") and isinstance(getattr(truco_config, name), str)
  }
  assert declared == set(truco_config.ALL_KINDS), "ALL_KINDS must match every KIND_* constant"
  assert declared == set(get_args(truco_config.ModelKind)), "ModelKind Literal must match KIND_*"
  assert not (set(truco_config.BOT_KINDS) & set(truco_config.LLM_KINDS))
  assert truco_config.KIND_DECISION not in truco_config.BOT_KINDS
  assert truco_config.KIND_DECISION not in truco_config.LLM_KINDS
  assert set(truco_config.DIRECT_CHAT_KINDS) == set(truco_models.DIRECT_PROVIDERS)

  for kind in truco_config.SLUG_PREFIX_KINDS:
    cfg = truco_config.ModelConfig.from_entry({"slug": f"{kind}:test-model"})
    assert cfg.kind == kind and cfg.slug == "test-model"


def test_open_calls_specify_utf8_encoding():
  missing: list[str] = []
  for path in _source_files():
    tree = _parse(path)
    for node in ast.walk(tree):
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
        mode = None
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
          mode = node.args[1].value
        for kw in node.keywords:
          if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
            mode = kw.value.value
        if isinstance(mode, str) and "b" in mode:
          continue
        enc_kw = next((kw for kw in node.keywords if kw.arg == "encoding"), None)
        if enc_kw is None or not (
            isinstance(enc_kw.value, ast.Constant) and enc_kw.value.value == "utf-8"
        ):
          missing.append(f"{os.path.relpath(path, ROOT)}:{node.lineno}")
  assert missing == [], f'Text-mode open() must pass encoding="utf-8": {missing}'


def test_match_ids_use_helpers_not_hand_formatting():
  pattern = re.compile(r"seed\{[^}]+\}_(?:orig|dup)|seed\d+_(?:orig|dup)")
  offenders: list[str] = []
  for path in (
      sorted(glob.glob(os.path.join(ROOT, "runner", "*.py")))
      + sorted(glob.glob(os.path.join(ROOT, "kaggle_task", "*.py")))
  ):
    if os.path.basename(path) == "config.py":
      continue
    with open(path, encoding="utf-8") as f:
      for lineno, line in enumerate(f, 1):
        if pattern.search(line):
          offenders.append(f"{os.path.relpath(path, ROOT)}:{lineno}")
  assert offenders == [], (
      f"Use runner.config.match_id/parse_match_id instead of hand-formatting match ids: {offenders}"
  )


def test_per_match_stats_keys_covered_by_aggregate():
  stat_keys = set(truco_match._new_stats())  # pylint: disable=protected-access
  non_summed = {"cost_known", "providers"}
  assert stat_keys - non_summed == set(truco_stats._SUM_KEYS), (  # pylint: disable=protected-access
      "Every numeric key in runner.match._new_stats() must appear in runner.stats._SUM_KEYS"
  )


def test_two_space_indentation():
  bad: list[str] = []
  for path in _all_python_files():
    stack = [0]
    with open(path, "rb") as f:
      for tok in tokenize.tokenize(f.readline):
        if tok.type == tokenize.INDENT:
          step = len(tok.string) - stack[-1]
          if step != 2:
            bad.append(f"{os.path.relpath(path, ROOT)}:{tok.start[0]} (step={step})")
          stack.append(len(tok.string))
        elif tok.type == tokenize.DEDENT:
          stack.pop()
  assert bad == [], f"Use 2-space block indentation: {bad}"


def test_config_and_value_dataclasses_are_frozen_kw_only():
  for cls in (
      truco_config.ModelConfig,
      truco_config.MatchSpec,
      truco_agents.Decision,
      truco_agents.IllegalActionRecord,
  ):
    params = cls.__dataclass_params__
    assert params.frozen and params.kw_only, f"{cls.__name__} must be frozen=True, kw_only=True"
  assert truco.Deal.__dataclass_params__.frozen
  assert dataclasses.is_dataclass(truco.Deal)


def test_isolation_and_reprompt_defaults_cannot_be_weakened():
  parser = truco_cli.build_parser()
  run_args = parser.parse_args(["run", "--team-a", "random", "--team-b", "random", "--out", "/tmp/x"])
  assert run_args.no_isolation_check is False
  assert run_args.max_reprompts == 1
  assert inspect.signature(truco_match.play_match).parameters["assert_isolation"].default is True
  assert truco_config.ModelConfig().max_reprompts == 1
  assert inspect.signature(truco_agents.TrucoSampler.__init__).parameters["max_reprompts"].default == 1
  assert inspect.signature(truco_agents.DecisionAgent.__init__).parameters["max_reprompts"].default == 1


def test_domain_exceptions_subclass_builtins():
  assert issubclass(truco.IllegalActionError, ValueError)
  assert issubclass(truco_match.IsolationViolation, AssertionError)
  assert issubclass(truco_tournament.BudgetExhausted, RuntimeError)


def test_benchmark_defining_golden_hashes():
  sys_sha = hashlib.sha256(truco_prompts.SYSTEM_INSTRUCTION.encode("utf-8")).hexdigest()
  assert sys_sha == _SYSTEM_INSTRUCTION_SHA256, (
      "SYSTEM_INSTRUCTION changed — this starts a new benchmark version. "
      "Update the golden hash deliberately and note the version bump."
  )
  tpl_payload = json.dumps(
      {"templates": truco_prompts.TEMPLATE_BY_DECISION_TYPE, "rethink": truco_prompts.RETHINK},
      sort_keys=True,
  ).encode("utf-8")
  tpl_sha = hashlib.sha256(tpl_payload).hexdigest()
  assert tpl_sha == _LLM_TEMPLATES_SHA256, (
      "LLM prompt templates changed — this starts a new benchmark version. "
      "Update the golden hash deliberately and note the version bump."
  )
  match = truco.TrucoMatch(0, 4)
  bot = truco_agents.HeuristicBotAgent()
  while not match.is_terminal():
    seat = match.current_actor()
    dec = bot.decide(
        match.observation(seat), match.legal_actions(seat), lambda s=seat: match.random_legal_action(s)
    )
    match.apply_action(seat, dec.action, dec.talk)
  events_sha = hashlib.sha256(match.serialize_events().encode("utf-8")).hexdigest()
  assert events_sha == _HEURISTIC_SEED0_EVENTS_SHA256, (
      "Engine events or HeuristicBotAgent anchor changed — this breaks replay or starts a new "
      "benchmark version. Update the golden hash deliberately and note the version bump."
  )


def test_tests_do_not_depend_on_repo_runs_directory():
  offenders: list[str] = []
  for path in sorted(glob.glob(os.path.join(ROOT, "tests", "*.py"))):
    if os.path.basename(path) == "test_repo_conventions.py":
      continue
    tree = _parse(path)
    for node in ast.walk(tree):
      if isinstance(node, ast.Constant) and isinstance(node.value, str):
        if node.value.startswith("runs/") or "/runs/" in node.value:
          offenders.append(f"{os.path.relpath(path, ROOT)}:{node.lineno}")
  assert offenders == [], f"Tests must not depend on the git-ignored runs/ directory: {offenders}"


def test_markdown_docs_do_not_reference_missing_repo_paths():
  path_re = re.compile(
      r"`((?:truco|models|runner|kaggle_task|tests|docs)/[A-Za-z0-9_./-]+"
      r"|(?:truco|models)\.py|pyproject\.toml|(?:AGENTS|CLAUDE|AMBIGUITIES|README)\.md"
      r"|truco/)`",
  )
  missing: list[str] = []
  for doc in sorted(glob.glob(os.path.join(ROOT, "*.md"))):
    with open(doc, encoding="utf-8") as f:
      text = f.read()
    for match in path_re.finditer(text):
      raw = match.group(1).split(":", 1)[0]
      if any(ch in raw for ch in ("*", "<", ">")):
        continue
      target = os.path.join(ROOT, raw.rstrip("/"))
      if not os.path.exists(target):
        missing.append(f"{os.path.basename(doc)}: `{raw}`")
  assert missing == [], f"Markdown docs reference missing repo paths: {missing}"
