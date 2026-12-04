"""Model/match configuration dataclasses, match-id helpers, and code-version stamping."""

from __future__ import annotations

import dataclasses
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
from typing import Any, Literal, Mapping

from game_arena.harness import model_generation

import runner
from truco import TEAMS, team_of

KIND_OPENROUTER = "openrouter"
KIND_OPENAI = "openai"       # OpenAI Chat Completions API (OPENAI_API_KEY)
KIND_DEEPSEEK = "deepseek"   # DeepSeek API (DEEPSEEK_API_KEY)
KIND_KIMI = "kimi"           # Moonshot / Kimi API (KIMI_API_KEY or MOONSHOT_API_KEY)
KIND_RANDOM = "random"
KIND_HEURISTIC = "heuristic"
KIND_KBENCH = "kbench"       # Kaggle Model Proxy, only inside kaggle_benchmarks
KIND_DECISION = "decision"   # OpenRouter Decisions API (Jev, Clef, pplx-decider, ...)
KIND_ANTHROPIC = "anthropic"  # Claude through the Anthropic Messages API
DIRECT_CHAT_KINDS = (KIND_OPENAI, KIND_DEEPSEEK, KIND_KIMI)
BOT_KINDS = (KIND_RANDOM, KIND_HEURISTIC)
LLM_KINDS = (KIND_OPENROUTER, KIND_KBENCH, KIND_ANTHROPIC, *DIRECT_CHAT_KINDS)
SLUG_PREFIX_KINDS = (KIND_DECISION, KIND_ANTHROPIC, *DIRECT_CHAT_KINDS)
ALL_KINDS = (*BOT_KINDS, *LLM_KINDS, KIND_DECISION)

ModelKind = Literal[
    "openrouter", "openai", "deepseek", "kimi", "random", "heuristic",
    "kbench", "decision", "anthropic",
]

PACKAGE_FILES = ("truco.py", "models.py", "runner")
_MATCH_ID = re.compile(r"seed(-?\d+)_(orig|dup)")


def match_id(seed: int, swap: bool) -> str:
  """The id of a match: ``seed{N}_orig``, or ``seed{N}_dup`` for the duplicate."""
  return f"seed{seed}_{'dup' if swap else 'orig'}"


def parse_match_id(text: str) -> tuple[int, bool] | None:
  """Return ``(seed, swap)`` for a match id, or ``None`` if ``text`` is not one."""
  m = _MATCH_ID.fullmatch(text)
  return (int(m.group(1)), m.group(2) == "dup") if m else None


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelConfig:
  """One model configuration that fills a team."""

  kind: ModelKind | str = KIND_OPENROUTER
  slug: str = ""
  provider: dict[str, Any] | None = None
  model_options: dict[str, Any] = dataclasses.field(default_factory=dict)
  api_options: dict[str, Any] = dataclasses.field(default_factory=dict)
  base_url: str | None = None
  label: str = ""
  max_reprompts: int = 1

  @classmethod
  def from_entry(cls, entry: Mapping[str, Any], *,
                 max_reprompts: int | None = None) -> ModelConfig:
    """Build a config from a models-file entry, CLI values, or a ``to_dict()`` record."""
    slug = entry.get("slug") or ""
    kind = entry.get("kind")
    prefix, sep, rest = slug.partition(":")
    if sep and prefix in SLUG_PREFIX_KINDS and kind in (None, prefix):
      kind, slug = prefix, rest
    if not kind:
      kind = slug.lower() if slug.lower() in BOT_KINDS else KIND_OPENROUTER
    if max_reprompts is None:
      max_reprompts = entry.get("max_reprompts")
    if max_reprompts is None:
      max_reprompts = 1
    if kind in BOT_KINDS:
      return cls(kind=kind, label=entry.get("label") or kind, max_reprompts=max_reprompts)
    return cls(
        kind=kind, slug=slug, provider=entry.get("provider"),
        model_options=dict(entry.get("model_options") or {}),
        api_options=dict(entry.get("api_options") or {}),
        base_url=entry.get("base_url"), label=entry.get("label") or "",
        max_reprompts=max_reprompts,
    )

  @property
  def display(self) -> str:
    return self.label or (self.kind if self.kind in BOT_KINDS else self.slug)

  def to_dict(self) -> dict[str, Any]:
    return {**dataclasses.asdict(self), "display": self.display}

  def to_dict_no_display(self) -> dict[str, Any]:
    return dataclasses.asdict(self)

  def build_model(self) -> model_generation.Model | Any:
    """The model behind an LLM or decision config; raises ``ValueError`` for a bot."""
    import models as truco_models  # pylint: disable=import-outside-toplevel

    if self.kind == KIND_ANTHROPIC:
      return truco_models.AnthropicModel(
          self.slug, model_options=dict(self.model_options),
          api_options=dict(self.api_options), base_url=self.base_url)
    if self.kind in DIRECT_CHAT_KINDS:
      return truco_models.DirectChatModel(
          self.kind, self.slug, model_options=dict(self.model_options),
          api_options=dict(self.api_options), base_url=self.base_url)
    if self.kind == KIND_KBENCH:
      return truco_models.KbenchModel(
          self.slug, model_options=dict(self.model_options),
          api_options=dict(self.api_options))
    options = dict(self.model_options)
    if self.provider is not None:
      options["provider"] = self.provider
    kwargs = {"base_url": self.base_url} if self.base_url else {}
    if self.kind == KIND_DECISION:
      return truco_models.DecisionModel(
          self.slug, model_options=options, api_options=dict(self.api_options), **kwargs)
    if self.kind == KIND_OPENROUTER:
      return truco_models.OpenRouterModel(
          self.slug, model_options=options, api_options=dict(self.api_options), **kwargs)
    raise ValueError(f"Model kind {self.kind!r} has no model")

  def build_agent(self):
    from runner import agents as truco_agents  # pylint: disable=import-outside-toplevel

    if self.kind == KIND_RANDOM:
      return truco_agents.RandomBotAgent()
    if self.kind == KIND_HEURISTIC:
      return truco_agents.HeuristicBotAgent()
    if self.kind == KIND_DECISION:
      return truco_agents.DecisionAgent(self.build_model(), self.display,
                                        max_reprompts=self.max_reprompts)
    if self.kind in LLM_KINDS:
      return truco_agents.LLMAgent(self.build_model(), self.display,
                                   max_reprompts=self.max_reprompts)
    raise ValueError(f"Unknown model kind {self.kind!r}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class MatchSpec:
  """One scheduled match (seed, swap, team configs, output directory)."""

  match_id: str
  seed: int
  num_players: int = 4
  team_a: ModelConfig
  team_b: ModelConfig
  swap: bool = False
  out_dir: str | None = None

  def config_for_team(self, team: str) -> ModelConfig:
    assert team in TEAMS
    return (self.team_b if self.swap else self.team_a) if team == "A" else (
        self.team_a if self.swap else self.team_b)

  def seat_configs(self) -> dict[int, ModelConfig]:
    return {s: self.config_for_team(team_of(s)) for s in range(self.num_players)}


# ------------------------------------------------------------------ code version

def source_sha256(root: str) -> str:
  """Hash the Python source files under :data:`PACKAGE_FILES`."""
  root = os.path.abspath(root)
  files: list[tuple[str, str]] = []
  for entry in PACKAGE_FILES:
    path = os.path.join(root, entry)
    if os.path.isdir(path):
      for directory, dirs, names in os.walk(path):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
          if name.endswith(".py"):
            full = os.path.join(directory, name)
            files.append((os.path.relpath(full, root).replace(os.sep, "/"), full))
    elif os.path.isfile(path) and path.endswith(".py"):
      files.append((os.path.relpath(path, root).replace(os.sep, "/"), path))
  digest = hashlib.sha256()
  for rel, full in sorted(files):
    with open(full, "rb") as f:
      digest.update(f"{rel}\0{hashlib.sha256(f.read()).hexdigest()}\n".encode("utf-8"))
  return digest.hexdigest()


def _git_output(root: str, args: list[str]) -> str | None:
  try:
    if not os.path.isdir(os.path.join(root, ".git")):
      return None
    res = subprocess.run(["git", *args], cwd=root, timeout=5, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else None
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _game_arena_commit() -> str | None:
  try:
    raw = importlib.metadata.distribution("game-arena").read_text("direct_url.json")
    vcs = (json.loads(raw) if raw else {}).get("vcs_info")
    commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
    return commit if isinstance(commit, str) and commit else None
  except Exception:  # pylint: disable=broad-exception-caught
    return None


def _empty_version() -> dict[str, Any]:
  return {
      "source_sha256": None, "git_commit": None, "git_dirty": None,
      "packages": {"truco-eval": None, "kaggle-benchmarks": None, "game-arena": None},
      "game_arena_commit": None,
  }


def _code_version(root: str) -> dict[str, Any]:
  res = _empty_version()
  try:
    res["source_sha256"] = source_sha256(root)
  except Exception:  # pylint: disable=broad-exception-caught
    pass
  res["git_commit"] = _git_output(root, ["rev-parse", "HEAD"]) or None
  status = _git_output(root, ["status", "--porcelain", "--", *PACKAGE_FILES])
  res["git_dirty"] = bool(status) if status is not None else None
  for pkg in res["packages"]:
    try:
      res["packages"][pkg] = importlib.metadata.version(pkg)
    except Exception:  # pylint: disable=broad-exception-caught
      pass
  res["game_arena_commit"] = _game_arena_commit()
  return res


@lru_cache(maxsize=1)
def code_version() -> dict[str, Any]:
  """Return the cached version record for this checkout or installed wheel."""
  try:
    return _code_version(os.path.dirname(os.path.dirname(os.path.abspath(runner.__file__))))
  except Exception:  # pylint: disable=broad-exception-caught
    return _empty_version()
