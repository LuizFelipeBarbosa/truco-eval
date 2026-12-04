"""Configuration, match ids, and code-version stamping tests."""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from types import SimpleNamespace

import pytest

from models import OpenRouterModel
from runner import cli, tournament
from runner import config as truco_config
from runner.config import (
  KIND_HEURISTIC,
  KIND_KBENCH,
  KIND_OPENROUTER,
  KIND_RANDOM,
  ModelConfig,
  _code_version,
  code_version,
  match_id,
  parse_match_id,
  source_sha256,
)


@pytest.mark.parametrize("slug, kind", [("random", KIND_RANDOM), ("Heuristic", KIND_HEURISTIC)])
def test_from_entry_bot_slug_keeps_only_label_and_reprompts(slug, kind):
  cfg = ModelConfig.from_entry({"slug": slug, "model_options": {"temperature": 1.0},
                                "provider": {"order": ["X"]}}, max_reprompts=2)
  assert cfg == ModelConfig(kind=kind, label=kind, max_reprompts=2)
  assert ModelConfig.from_entry({"slug": slug, "label": "bot"}).label == "bot"


def test_from_entry_openrouter_defaults_and_none_values():
  cfg = ModelConfig.from_entry({"slug": "openai/gpt-5-mini", "label": None,
                                "model_options": None, "provider": None})
  assert cfg == ModelConfig(kind=KIND_OPENROUTER, slug="openai/gpt-5-mini")
  assert cfg.display == "openai/gpt-5-mini"


def test_from_entry_round_trips_to_dict_and_ignores_display():
  cfg = ModelConfig(kind=KIND_KBENCH, slug="gpt-oss-20b", label="oss", max_reprompts=0,
                    model_options={"reasoning": {"effort": "low"}}, api_options={"timeout": 5})
  assert ModelConfig.from_entry(cfg.to_dict()) == cfg
  bot = ModelConfig(kind=KIND_HEURISTIC, label="heuristic")
  assert ModelConfig.from_entry(bot.to_dict()) == bot


def test_from_entry_max_reprompts_argument_overrides_entry():
  entry = {"slug": "x/y", "max_reprompts": 3}
  assert ModelConfig.from_entry(entry).max_reprompts == 3
  assert ModelConfig.from_entry(entry, max_reprompts=0).max_reprompts == 0
  assert ModelConfig.from_entry({"slug": "x/y"}).max_reprompts == 1


def test_cli_run_and_models_file_build_the_same_config():
  from_flags = cli.model_config_from_args("x/y", '{"temperature": 0.5}', '{"order": ["A"]}',
                                          "lbl", "http://localhost:1/v1", 2, '{"timeout": 9}')
  from_file = ModelConfig.from_entry(
      {"slug": "x/y", "label": "lbl", "model_options": {"temperature": 0.5},
       "provider": {"order": ["A"]}, "api_options": {"timeout": 9},
       "base_url": "http://localhost:1/v1"}, max_reprompts=2)
  assert from_flags == from_file


def test_build_model_merges_provider_and_base_url(monkeypatch):
  monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
  cfg = ModelConfig(slug="x/y", provider={"order": ["A"]}, model_options={"temperature": 0.1},
                    base_url="http://localhost:1/v1")
  model = cfg.build_model()
  assert isinstance(model, OpenRouterModel)
  assert model.base_url == "http://localhost:1/v1"
  assert model.build_request([])["provider"] == {"order": ["A"]}
  assert cfg.build_agent().name == "x/y"


@pytest.mark.parametrize("kind", [KIND_RANDOM, KIND_HEURISTIC, "bogus"])
def test_build_model_rejects_kinds_without_a_model(kind):
  with pytest.raises(ValueError):
    ModelConfig(kind=kind, label="b").build_model()


def test_preflight_probes_the_built_model(monkeypatch):
  prompts = []

  class Probe:
    def generate_with_text_input(self, model_input):
      prompts.append(model_input.prompt_text)

  monkeypatch.setattr(ModelConfig, "build_model", lambda self: Probe())
  models = [ModelConfig(slug="x/y"), ModelConfig(kind=KIND_RANDOM)]
  assert tournament.preflight(models) == {}
  assert prompts == ["Reply with exactly: Final Answer: FOLD"]


@pytest.mark.parametrize("seed, swap, text", [(0, False, "seed0_orig"), (17, True, "seed17_dup")])
def test_match_id_round_trips(seed, swap, text):
  assert match_id(seed, swap) == text
  assert parse_match_id(text) == (seed, swap)


@pytest.mark.parametrize("text", ["seed1", "seed1_orig.json", "x_seed1_dup", "seedA_orig", ""])
def test_parse_match_id_rejects_other_names(text):
  assert parse_match_id(text) is None


def _write(root: str, relative: str, text: str) -> None:
  """Write ``text`` beneath ``root``, creating parent directories."""
  filename = os.path.join(root, relative)
  os.makedirs(os.path.dirname(filename), exist_ok=True)
  with open(filename, "w", encoding="utf-8") as f:
    f.write(text)


def test_source_sha256_is_deterministic_and_independent_of_creation_order(tmp_path):
  files = [
      ("runner/z.py", "z = 1\n"),
      ("runner/nested/a.py", "a = 1\n"),
      ("truco.py", "match = 1\n"),
      ("models.py", "model = 1\n"),
  ]
  roots = [str(tmp_path / name) for name in ("first", "second")]
  for root, ordered in zip(roots, (files, list(reversed(files)))):
    for relative, text in ordered:
      _write(root, relative, text)
  assert source_sha256(roots[0]) == source_sha256(roots[0])
  assert source_sha256(roots[0]) == source_sha256(roots[1])


def test_source_sha256_changes_when_python_content_changes(tmp_path):
  root = str(tmp_path)
  _write(root, "runner/agent.py", "answer = 1\n")
  before = source_sha256(root)
  _write(root, "runner/agent.py", "answer = 2\n")
  assert source_sha256(root) != before


def test_source_sha256_ignores_pycache_and_non_python_files(tmp_path):
  root = str(tmp_path)
  _write(root, "runner/agent.py", "answer = 1\n")
  before = source_sha256(root)
  _write(root, "runner/__pycache__/cached.py", "cached = 1\n")
  _write(root, "runner/nested/__pycache__/cached.py", "cached = 2\n")
  _write(root, "runner/notes.txt", "not source\n")
  _write(root, "tests/test_agent.py", "not packaged\n")
  assert source_sha256(root) == before


@pytest.mark.parametrize("git_file", [False, True])
def test_code_version_without_git_directory_never_uses_parent_repo(tmp_path, monkeypatch, git_file):
  os.mkdir(os.path.join(tmp_path, ".git"))
  root = os.path.join(tmp_path, "installed")
  os.mkdir(root)
  if git_file:
    _write(root, ".git", "gitdir: ../.git\n")
  calls = []

  def run(*args, **kwargs):
    calls.append(args)
    raise AssertionError("Git must not run without a .git directory at the root")

  monkeypatch.setattr(truco_config.subprocess, "run", run)
  record = _code_version(root)
  assert record["git_commit"] is None and record["git_dirty"] is None
  assert calls == []


@pytest.mark.parametrize("status", ["", " M runner/agents.py\n"])
def test_code_version_records_git_commit_and_scoped_dirty_state(tmp_path, monkeypatch, status):
  os.mkdir(os.path.join(tmp_path, ".git"))
  calls = []

  def run(command, **kwargs):
    calls.append(command)
    assert kwargs == {
        "cwd": str(tmp_path), "timeout": 5, "capture_output": True, "text": True,
    }
    return subprocess.CompletedProcess(command, 0, "abc123\n" if command[1] == "rev-parse" else status)

  monkeypatch.setattr(truco_config.subprocess, "run", run)
  record = _code_version(str(tmp_path))
  assert record["git_commit"] == "abc123"
  assert record["git_dirty"] is bool(status)
  assert calls == [
      ["git", "rev-parse", "HEAD"],
      ["git", "status", "--porcelain", "--", "truco.py", "models.py", "runner"],
  ]


@pytest.mark.parametrize("failed_command", ["rev-parse", "status"])
@pytest.mark.parametrize("timeout", [False, True])
def test_git_failures_preserve_other_version_fields(tmp_path, monkeypatch, failed_command, timeout):
  os.mkdir(os.path.join(tmp_path, ".git"))

  def run(command, **kwargs):
    if command[1] == failed_command:
      if timeout:
        raise subprocess.TimeoutExpired(command, 5)
      return subprocess.CompletedProcess(command, 1, "error")
    return subprocess.CompletedProcess(command, 0, "abc123\n" if command[1] == "rev-parse" else "")

  monkeypatch.setattr(truco_config.subprocess, "run", run)
  record = _code_version(str(tmp_path))
  assert record["git_commit"] == (None if failed_command == "rev-parse" else "abc123")
  assert record["git_dirty"] is (None if failed_command == "status" else False)
  assert record["source_sha256"] == source_sha256(str(tmp_path))


@pytest.mark.parametrize("direct_url, commit", [
    ('{"vcs_info": {"commit_id": "harness123"}}', "harness123"),
    (None, None),
    ("not JSON", None),
    ('{"vcs_info": null}', None),
])
def test_metadata_failures_preserve_available_fields(tmp_path, monkeypatch, direct_url, commit):
  def unavailable_source(root):
    raise OSError("Cannot read source")

  def package_version(package):
    if package == "kaggle-benchmarks":
      raise truco_config.importlib.metadata.PackageNotFoundError(package)
    return "1.0"

  def distribution(package):
    assert package == "game-arena"
    return SimpleNamespace(read_text=lambda filename: direct_url)

  monkeypatch.setattr(truco_config, "source_sha256", unavailable_source)
  monkeypatch.setattr(truco_config.importlib.metadata, "version", package_version)
  monkeypatch.setattr(truco_config.importlib.metadata, "distribution", distribution)
  record = _code_version(str(tmp_path))
  assert record["source_sha256"] is None
  assert record["packages"] == {
      "truco-eval": "1.0", "kaggle-benchmarks": None, "game-arena": "1.0",
  }
  assert record["game_arena_commit"] == commit


def test_code_version_has_repo_source_hash_and_package_version():
  record = code_version()
  assert re.fullmatch(r"[0-9a-f]{64}", record["source_sha256"])
  assert record["packages"]["truco-eval"] is not None


def test_package_files_match_the_wheel_contents():
  root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  with open(os.path.join(root, "pyproject.toml"), "rb") as f:
    wheel = tomllib.load(f)["tool"]["hatch"]["build"]["targets"]["wheel"]
  assert tuple(wheel["only-include"]) == truco_config.PACKAGE_FILES
