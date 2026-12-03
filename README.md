# Truco Eval

Reproducible LLM-vs-LLM benchmark for **Truco Paulista** (4-player partnership
trick-taking, 40-card deck, first to 12 points) — a game of hidden information,
escalating stakes (`TRUCO` → `SEIS` → `NOVE` → `DOZE`), bluffing, table talk,
and special 11-point endgame rules (*mão de onze* and *mão de ferro*).

## How it works

1. **Deterministic pure-Python engine (`truco/`).** The deal of hand *k* depends
   only on `(seed, k)`. Every match writes `engine_events.jsonl`, which
   `runner.cli replay` re-drives and verifies byte for byte.
2. **Duplicate pairs eliminate seat bias and deal luck.** Every seed is played
   twice: `seed{N}_orig` and `seed{N}_dup` deal the exact same cards with the
   two teams swapped across seats. Even seats lead hand 1 (winning ~52–56% of
   matches), so only complete `orig + dup` pairs are seat-fair.
3. **Strict information isolation.** Each seat sees only
   `TrucoMatch.observation(seat)` and its legal action list — never hidden
   hands. Every prompt is checked against hidden cards (`check_isolation`), and
   any leak aborts the match before it can be logged.
4. **Stateless single-turn prompts & fixed illegal-action policy.** Prompts
   carry the full public history of the hand, table talk, and past hand results,
   so no chat history accumulates. An illegal reply gets exactly one re-prompt
   quoting its previous reply; a second illegal reply falls back to a uniformly
   random legal action drawn from a separate seed-derived stream (so fallbacks
   never alter future deals).
5. **Schedule-adjusted ratings.** Tournaments fit Bradley–Terry Elo ratings
   (anchored at `0` on the deterministic `heuristic` bot once it has ≥20
   complete pairs against every opponent), least-squares margin strength per
   duplicate pair, 95% confidence intervals from 1,000 whole-seed bootstrap
   resamples, and statistically separated tiers (≥95% separation across
   resamples).

## Architecture

Dependencies only point downward:

| Layer | Files | Purpose |
|---|---|---|
| Game engine | `truco/cards.py`, `truco/match.py` | Standalone deterministic Truco Paulista engine with an OpenSpiel-flavored interface. Stdlib only — no LLM or harness imports. |
| Model layers | `model_common.py`, `openrouter_model.py`, `kbench_model.py`, `anthropic_model.py`, `decision_model.py` | Provider adapters for OpenRouter chat, Kaggle Model Proxy, Anthropic Messages API, and OpenRouter's Decisions API. `model_common.py` centralizes the shared `max_tokens` default (`16384`), non-retryable 4xx policy, thought splitting, and cost/provider readers. |
| Orchestrator | `runner/` | Prompt rendering, information-isolation checks, soft action parser, custom Game Arena sampler, deterministic `heuristic` / `random` bots, JSONL logging, aggregate stats, Bradley–Terry ratings, resumable round-robin tournaments, replay verifier, and CLI. |
| Kaggle tasks & ops | `kaggle_task/` | Kaggle Benchmarks task template (`truco_cheap_rr.py`) and automated daily driver (`daily.py`) that collects completed runs, merges leaderboards, and schedules the next seeds. |

`AMBIGUITIES.md` documents every rule edge case left open by the Truco Paulista
specification and the exact resolution implemented by the engine and runner.

---

## Benchmark results

Three separate benchmark studies have been run to date. Because each uses its
own roster, provider, or prompt track (chat LLMs vs. decision models), their
results are reported separately and are not merged into a single Elo scale.

### 1. Kaggle cheap-model round-robin (1,540 matches, Nov 2026)

Five low-cost models on Kaggle's Model Proxy plus the deterministic `heuristic`
baseline, merged across 17 runs (`v1`–`v17`, 770 complete duplicate pairs; 10
unpaired matches excluded, 67 superseded by later re-runs; `$134.60` total
proxy spend). Interactive view: [`docs/truco-eval-leaderboard.html`](docs/truco-eval-leaderboard.html).

#### Standings

| Tier | Model | Matches | Wins | Win rate (95% CI) | BT Elo (95% CI) | Margin/pair | Net/hand | Illegal | $/match |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `heuristic` *(anchor)* | 502 | 422 | 0.841 [0.80, 0.87] | **+0** [+0, +0] | +0.0 | +0.563 | n/a | n/a |
| 2 | `gemini-3.5-flash-lite` | 616 | 344 | 0.558 [0.53, 0.59] | **−215** [−261, −172] | −7.8 | +0.111 | 0.00% | $0.082 |
| 2 | `gemini-3.1-flash-lite` | 616 | 320 | 0.519 [0.49, 0.55] | **−239** [−294, −190] | −8.7 | +0.052 | 0.05% | $0.065 |
| 3 | `qwen3-next-80b` | 362 | 165 | 0.456 [0.42, 0.50] | **−303** [−362, −253] | −11.5 | −0.066 | 0.16% | $0.049 |
| 4 | `gpt-oss-20b` | 368 | 127 | 0.345 [0.30, 0.39] | **−374** [−438, −315] | −16.4 | −0.474 | 2.23% | $0.033 |
| 4 | `gpt-5.4-nano` | 616 | 162 | 0.263 [0.23, 0.30] | **−403** [−459, −353] | −16.5 | −0.366 | 0.07% | $0.024 |

*Ratings: Bradley–Terry Elo anchored at `heuristic = 0` (+0.5 pseudo-wins per side per pairing); 95% CIs from 1,000 whole-seed bootstrap resamples. Tiers require ≥95% bootstrap separation; within-tier order is not statistically separated (`gemini-3.5-flash-lite` beats `gemini-3.1-flash-lite` in 94.6% of resamples; `gpt-oss-20b` beats `gpt-5.4-nano` in 89.4%).*

#### Head-to-head win rate (row beats column, matches in parentheses)

| | `heuristic` | `gemini-3.5-flash-lite` | `gemini-3.1-flash-lite` | `qwen3-next-80b` | `gpt-oss-20b` | `gpt-5.4-nano` |
|---|---:|---:|---:|---:|---:|---:|
| **`heuristic`** | — | 0.82 (134) | 0.85 (134) | 0.66 (50) | 0.80 (50) | 0.93 (134) |
| **`gemini-3.5-flash-lite`** | 0.18 (134) | — | 0.50 (162) | 0.65 (78) | 0.76 (80) | 0.78 (162) |
| **`gemini-3.1-flash-lite`** | 0.15 (134) | 0.50 (162) | — | 0.51 (78) | 0.70 (80) | 0.76 (162) |
| **`qwen3-next-80b`** | 0.34 (50) | 0.35 (78) | 0.49 (78) | — | 0.55 (78) | 0.51 (78) |
| **`gpt-oss-20b`** | 0.20 (50) | 0.24 (80) | 0.30 (80) | 0.45 (78) | — | 0.49 (80) |
| **`gpt-5.4-nano`** | 0.07 (134) | 0.22 (162) | 0.24 (162) | 0.49 (78) | 0.51 (80) | — |

#### Key findings

* **The deterministic heuristic still beats every cheap LLM by >200 Elo**, winning 84.1% of its matches overall (and 66%–93% against individual models).
* **Raising aggressively does not automatically pay off:** `qwen3-next-80b` calls a raise on 46.9% of legal opportunities (nearly 4× the heuristic's 12.3%) and scores the highest gross points per hand (1.41), but gives back even more and nets −0.07 points/hand.
* **Passivity is equally exploitable:** `gpt-5.4-nano` calls a raise on only 1.2% of chances while accepting 75.2% of opponent raises, finishing last at −403 Elo.
* **Long reasoning traces hurt reliability:** `gpt-oss-20b` averages ~125k output tokens per match (vs. ~8–9k for the Gemini Flash Lite models) and produces 2.23% illegal responses (over 10× higher than any other model in the pool).

---

### 2. OpenRouter 200-match head-to-head: `deepseek-v4.1-flash` vs. `glm-5.3-flash` (Sep 2026)

200 matches (100 complete duplicate pairs) on OpenRouter with pinned providers
(`Novita` for DeepSeek, `SiliconFlow` for GLM). Interactive explainer and
hand-by-hand walkthrough: [`docs/inside-truco-eval.html`](docs/inside-truco-eval.html).

| Model | Wins | Win rate (95% CI) | Pair record (W–S–L) | Net/hand | Illegal | Fallback | Raise call | Accept / Decline | Output tok/match | $/match | Total cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepseek-v4.1-flash` | 103 / 200 | 0.515 [0.46, 0.57] | 19–65–16 | +0.022 | 20.8% | 4.4% | 18.9% | 27.2% / 60.4% | 355.6k | $0.420 | $83.95 |
| `glm-5.3-flash` | 97 / 200 | 0.485 [0.43, 0.54] | 16–65–19 | −0.022 | 12.0% | 1.9% | 17.5% | 42.9% / 42.2% | 262.7k | $0.142 | $28.49 |

* **Statistically dead-even strength, 3× cost gap:** 65 of 100 duplicate pairs split 1–1, leaving the two models statistically tied (BT Elo difference +10, 95% CI spanning zero), while `glm-5.3-flash` cost roughly one-third as much per match (`$0.142` vs. `$0.420`).
* **Reasoning-overflow failures:** Both models spent >96% of completion tokens on internal reasoning (350k and 254k reasoning tokens/match), frequently hitting the `max_tokens` ceiling before emitting `Final Answer:` — driving 20.8% and 12.0% illegal-action rates.
* **Contrasting risk appetites:** Faced with a raise, `deepseek-v4.1-flash` declined 60.4% of the time (accepting 27.2%), while `glm-5.3-flash` accepted 42.9% and declined 42.2%.

---

### 3. Decision models vs. heuristic & Claude 5.5 pilot (Oct 2026)

#### Decision-model track: 10 models vs. `heuristic` (200 matches)

Each decision model played 20 matches (10 complete duplicate pairs) against the
`heuristic` baseline via OpenRouter's Decisions API (`runner/decision_prompts.py`).
Because decision models return a probability distribution directly over the
legal options rather than free-form text, every model achieved **0.0% illegal
actions** at sub-cent cost per match.

| Decision model | Wins vs. heuristic | Win rate | Pair record (W–S–L) | Margin/pair | Net/hand | Illegal | Raise call | Accept | $/match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pplx-decider-flash-v1.2` | 7 / 20 | 0.35 | 1–5–4 | −3.0 | −0.14 | 0.0% | 38% | 32% | $0.0012 |
| `microsoft-decision-1` | 7 / 20 | 0.35 | 1–5–4 | −5.8 | −0.42 | 0.0% | 46% | 84% | $0.0040 |
| `pplx-decider-v1.2` | 6 / 20 | 0.30 | 1–4–5 | −7.9 | −0.34 | 0.0% | 19% | 54% | $0.0029 |
| `jev-1.14` | 5 / 20 | 0.25 | 0–5–5 | −5.5 | −0.32 | 0.0% | 20% | 80% | $0.0058 |
| `clef-flash` | 4 / 20 | 0.20 | 0–4–6 | −10.7 | −0.79 | 0.0% | 49% | 49% | $0.0024 |
| `d1` | 1 / 20 | 0.05 | 0–1–9 | −17.0 | −0.84 | 0.0% | 0% | 78% | $0.0033 |
| `mercury-decide` | 1 / 20 | 0.05 | 0–1–9 | −23.5 | −0.94 | 0.0% | 3% | 16% | $0.0021 |
| `gpt-6-luna-decisions` | 0 / 20 | 0.00 | 0–0–10 | −17.2 | −0.82 | 0.0% | 1% | 76% | $0.0174 |
| `clef` | 0 / 20 | 0.00 | 0–0–10 | −23.1 | −0.85 | 0.0% | 1% | 7% | $0.0120 |
| `solar-decide` | 0 / 20 | 0.00 | 0–0–10 | −19.0 | −1.42 | 0.0% | 78% | 74% | $0.0033 |

The top decision models (`pplx-decider-flash-v1.2` and `microsoft-decision-1`)
matched `qwen3-next-80b`'s 34% win rate against the heuristic from the Kaggle
study while costing roughly **$0.001–$0.004 per match** (10–40× cheaper than
the cheapest chat LLMs).

#### Claude 5.5 + top decision models + heuristic mini round-robin *(pilot, 42 matches)*

A small 7-player round-robin (1 duplicate pair / 2 matches per pairing, 12
matches per player) comparing Claude 5.5 via the Anthropic API against the top
three decision models and `heuristic`. *Sample sizes are small (1 pair per
pairing); treat these numbers as directional pilot data rather than final
ratings.*

| Player | Track | Wins | Win rate | Net/hand | Illegal | $/match |
|---|---|---:|---:|---:|---:|---:|
| `claude-sonnet-5.5` | Anthropic LLM | 11 / 12 | 0.917 | +0.67 | 0.0% | $0.4625 |
| `heuristic` | Rule-based bot | 10 / 12 | 0.833 | +0.37 | n/a | n/a |
| `claude-haiku-5.5` | Anthropic LLM | 7 / 12 | 0.583 | +0.35 | 0.0% | $0.0350 |
| `claude-opus-5.5` | Anthropic LLM | 6 / 12 | 0.500 | −0.04 | 0.0% | $0.8462 |
| `microsoft-decision-1` | Decision model | 4 / 12 | 0.333 | −0.37 | 0.0% | $0.0042 |
| `pplx-decider-flash-v1.2` | Decision model | 2 / 12 | 0.167 | −0.86 | 0.0% | $0.0011 |
| `jev-1.14` | Decision model | 2 / 12 | 0.167 | −0.66 | 0.0% | $0.0055 |

In this pilot, `claude-sonnet-5.5` was the only LLM to split its pair with
`heuristic` (1–1) while sweeping every other opponent (10–0), and all three
Claude 5.5 models finished with 0.0% illegal replies and beat the decision
models head-to-head overall (`17–1` combined).

---

### Interactive visual snapshots

Self-contained HTML files in `docs/` embed their data directly and open in any
browser without a server:

| File | Contents |
|---|---|
| [`docs/truco-eval-leaderboard.html`](docs/truco-eval-leaderboard.html) | Interactive Kaggle round-robin leaderboard (`v1`–`v17`, 1,540 matches): Elo intervals, tier boundaries, head-to-head matrix, play-style bars, pipeline diagram, and an annotated real prompt/reply example. |
| [`docs/inside-truco-eval.html`](docs/inside-truco-eval.html) | Diagram-led explainer of Truco Paulista, a step-through of one full hand (`seed0_orig`), the harness architecture, and an analysis of the 200-match `deepseek-v4.1-flash` vs. `glm-5.3-flash` study. |

---

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/). Python 3.11+ is
required by the Game Arena harness; `.python-version` pins 3.12.

```bash
uv sync                               # creates .venv, installs harness (pinned commit) and dev tools
export OPENROUTER_API_KEY=sk-or-...   # needed for OpenRouter chat and decision models
export ANTHROPIC_API_KEY=sk-ant-...   # needed only for direct Anthropic API runs
```

Game Arena is declared in `pyproject.toml` as a git dependency pinned to a
specific commit (`[tool.uv.sources]`), so `uv.lock` makes the harness version
reproducible. It is used as a dependency only (samplers, parsers, model
interface, retry decorator, prompt-generation conventions); it is not forked
and Truco is not registered as an OpenSpiel game. To inspect or step through
the harness source locally:

```bash
git clone https://github.com/google-deepmind/game_arena vendor/game_arena
```

(`vendor/` is git-ignored; to develop against that local clone, switch the
source in `pyproject.toml` to `game_arena = { path = "vendor/game_arena", editable = true }`
and re-run `uv sync`.)

Run the test suite (~15 seconds, no network required, includes a 10,000-match
determinism and isolation property test) and linter:

```bash
uv run pytest
uv run ruff check .
```

Without uv: create a Python 3.11+ virtualenv, install
`pip install "game_arena @ git+https://github.com/google-deepmind/game_arena" absl-py anthropic requests tenacity pytest`,
and substitute `python` for `uv run python` below.

---

## Quickstart

### 1. Free local smoke check (bots only, no API key)

```bash
uv run python -m runner.cli run \
  --team-a heuristic \
  --team-b random \
  --seeds 2 --duplicate --out /tmp/truco-smoke

# Re-drive the engine from seed + logged actions and verify byte-identical events
uv run python -m runner.cli replay /tmp/truco-smoke/seed0_orig/engine_events.jsonl
```

### 2. Running LLM or decision-model matches

Two OpenRouter model slugs, one per team (even seats vs. odd seats), one seed
plus its duplicate:

```bash
uv run python -m runner.cli run \
  --team-a openai/gpt-5-mini \
  --team-b deepseek/deepseek-chat-v3.1 \
  --seeds 1 --duplicate --out runs/demo
```

Useful `run` flags (every `--team-a-*` flag has a `--team-b-*` twin; JSON
arguments may also be paths to JSON files):

| Flag | Meaning |
|---|---|
| `--team-a <slug>` | OpenRouter model slug, `anthropic:<model>`, `decision:<slug>`, `heuristic`, or `random`. Both teams may use the same slug (labels get `#A` / `#B` suffixes). |
| `--team-a-options '{"temperature":0.7,"max_tokens":8000,"reasoning":{"effort":"low"}}'` | Forwarded to the request body (`temperature`, `top_p`, `top_k`, `max_tokens`, `reasoning`, ...). Default `max_tokens` is `16384` so reasoning models have headroom. |
| `--team-a-provider '{"order":["OpenAI"],"allow_fallbacks":false}'` | OpenRouter provider pinning, sent verbatim as the `provider` object. The provider that actually served each request is logged. |
| `--team-a-api-options '{"timeout":300}'` | Client settings: `timeout` (seconds, default `600`), `referer` and `title` (attribution headers), `include_usage` (default `true`). |
| `--team-a-label mini` | Display label used in tables, logs, and ratings. |
| `--seeds N --start-seed S` | Play seeds `S .. S+N-1`. |
| `--duplicate / --no-duplicate` | Also play each seed with teams swapped across seats. Default on. |
| `--num-players {2,4,6}` | Default `4`. |
| `--parallel K` | Play `K` matches concurrently. |
| `--max-reprompts M` | Re-prompts after an illegal reply before falling back to a random legal action. Default `1` (the benchmark rule). |
| `--base-url URL` | Override the chat-completions URL (vLLM, Ollama, self-hosted OpenAI-compatible server) or the Decisions API URL. |
| `--verbose` | Print every decision as it is applied. |
| `--no-isolation-check` | Skip the runtime hidden-card check on prompts. For debugging only — never use for benchmark runs. |

---

## Baselines and model backends

### The heuristic baseline (`heuristic`)

`heuristic` (`runner/heuristic.py`) is a deterministic rule-based player that
sees only what an LLM sees. It scores its hand (manilha `3`, `3` → `2`, `2` →
`1.5`, `A` → `1`, `K` → `0.5`, plus/minus `2` per trick won/lost), calls and
answers raises by comparing that score to fixed thresholds that rise with the
stake, never folds voluntarily, plays the lowest winning card (or lowest card
when its partner is already winning), leads its middle card in trick 1 and its
strongest later, and decides *mão de onze* from the average card value of its
team's hands. Its thresholds are versioned because it serves as the Elo rating
anchor once it has at least 20 complete pairs against every opponent.

### Claude through the Anthropic API (`anthropic:<model>`)

Use `anthropic:<model>` (or `"kind": "anthropic"` in a models file) to call
Claude directly via the official `anthropic` SDK (`anthropic_model.py`) with
`ANTHROPIC_API_KEY`:

```bash
ANTHROPIC_API_KEY=sk-ant-... uv run python -m runner.cli run \
  --team-a anthropic:claude-haiku-5-5 --team-b heuristic --seeds 1 --out runs/claude_pilot/haiku
```

* Prompts, illegal-action policy, and stats are identical to other LLM tracks.
  The rules system instruction is marked `cache_control: {"type": "ephemeral"}`
  so subsequent turns bill as cache reads (caching affects price only, never output).
* Adaptive thinking stays enabled (`display: "summarized"`) and summaries are
  logged. `--team-a-options '{"reasoning":{"effort":"high"}}'` configures
  `output_config.effort`; sampling flags (`temperature`, `top_p`, `top_k`) are
  not sent.
* Refusals yield an empty reply and follow the normal re-prompt + random
  fallback policy rather than falling back to another model.
* Cost is computed from `anthropic_model.PRICES_USD_PER_MTOK` (Opus 5.5, Sonnet
  5.5, Haiku 5.5); models missing from the table report cost as `n/a`.

### Decision models (`decision:<slug>`)

Decision models (TypeSafe's Jev, Cloudflare's Clef, Perplexity's pplx-decider,
Microsoft Decision 1, etc.) take a `state` and typed `questions` instead of
generating text, returning the top option and a probability distribution over
all options in one forward pass via OpenRouter's `POST /api/alpha/decisions`
endpoint (`decision_model.py`, `OPENROUTER_API_KEY`). Select one with
`--team-a decision:cloudflare/clef` or `"kind": "decision"` in a models file.

* `runner/decision_prompts.py` sends a two-part `state`: the rendered game
  situation + legal actions first, followed by the full rules text (so provider
  truncation can never cut the live game state), plus one `choice` question
  whose options are the exact legal actions with one-line descriptions.
* The seat plays the model's top option (`choice`). Any reply outside the legal
  list is retried once and then replaced by the seeded random fallback.
* Decision models never emit table talk. Each `response` event in
  `transcript.jsonl` records `answers` with every option's probability.
* `runner/decision_prompts.py` defines the decision-model track independently
  of the LLM prompt templates.

---

## Round-robin tournaments

`tournament` plays every pairing of a roster and is resumable: matches with an
existing `summary.json` are skipped, so a run can be stopped, resumed, extended
with more seeds, or repaired after failures. On resume, every existing
`summary.json` is checked against the current match identity and team settings
(slug, provider, model/API options, max reprompts, label), refusing to start on
any mismatch.

```bash
uv run python -m runner.cli tournament \
  --models-file models.json --seeds 100 --duplicate \
  --parallel 20 --out runs/rr [--exclude labelA/labelB] [--no-preflight]
```

`models.json` is a JSON array of objects with keys `slug` (required), `label`,
`kind`, `provider`, `model_options`, `api_options`, and `base_url`:

```json
[
  {"slug": "heuristic"},
  {"slug": "google/gemini-2.5-flash", "label": "gemini-flash"},
  {"kind": "anthropic", "slug": "claude-haiku-5-5", "label": "claude-haiku-5.5"},
  {"kind": "decision", "slug": "perplexity/pplx-decider-flash-v1.2", "label": "pplx-decider-flash"}
]
```

`--start-seed`, `--num-players`, `--parallel`, and `--max-reprompts` work as in
`run`. `--no-resume` replays completed matches. Before starting, a one-request
preflight runs for every non-bot model (disable with `--no-preflight`).

With `--duplicate`, each `orig + dup` pair executes as a unit on one worker
(duplicate starts only after its original finishes). The Kaggle `Budget` helper
likewise admits pairs atomically; matches refused by budget are listed under
`skipped` in `tournament.json` rather than `failures`.

---

## Outputs, ratings, and prompt auditing

### Output files

A `run` directory contains one subdirectory per match (`seed0_orig/`,
`seed0_dup/`, ...) plus `aggregate.json`. A `tournament` directory nests
pairings (`<modelA>__vs__<modelB>/seed0_orig/...`) and writes `tournament.json`.

| File | Contents |
|---|---|
| `transcript.jsonl` | Every event in order. Engine events (`source: engine`): `hand_start` (full deal & vira), `mao_de_onze`, `mao_de_ferro`, `action` (with talk), `card_played`, `trick_result`, `raise_called` / `raise_accepted` / `raise_declined`, `hand_result`, `match_end`. Runner events (`source: runner`): `match_config` (including `code_version` and system instruction), `prompt`, `response` (reply, reasoning, served provider, token usage, cost, latency, plus `answers` for decision models), `illegal_action`, `fallback_action`, `decision`, and `match_error` on failure. |
| `engine_events.jsonl` | Engine events only, no timestamps. Byte-identical for a given `(seed, actions)`. Verified by `uv run python -m runner.cli replay <file>`. |
| `replay.txt` | Human-readable match log: deals, actions, table talk, trick/hand outcomes, illegal replies, and fallbacks. |
| `summary.json` | Winner, scores, hand-by-hand history, per-team and per-seat counters (decisions, illegal responses, fallbacks, folds, raise calls/opportunities, accept/decline/raise-back, *mão de onze* choices, tokens, cost, served providers), and `code_version`. |

`aggregate.json` and the printed summary report per configuration: match win
rate, net points per hand, hands per match, illegal-action rate, fallback rate,
fold rate, raise-call rate, accept/decline/raise-back rates, *mão de onze*
forfeit rate, talk rate, tokens and requests per match, priced-response
coverage, and extrapolated USD cost per match.

### Ratings (`runner/ratings.py`)

* **Bradley–Terry Elo** is fitted to match wins via safeguarded Newton
  iteration with `+0.5` pseudo-wins per side per played pairing (so sweeps stay
  finite). `heuristic` anchors the scale at `0` once it has ≥20 complete
  duplicate pairs against every other rated model; otherwise ratings are
  mean-zero.
* **Margin strength** is a least-squares fit of total points per duplicate pair
  (`orig` + `dup` margins summed).
* **Bootstrap 95% CIs** use 1,000 resamples of whole seeds across pairings with
  a fixed RNG seed (deterministic reports; `orig` and `dup` of a seed always
  move together). Disconnected win/pair graphs are redrawn up to 100 times;
  non-convergent or disconnected fits suppress the affected estimates rather
  than publishing partial numbers.
* **Tiers** draw a boundary between adjacent models only when the upper group
  outranks the lower group in ≥95% of joint BT Elo bootstrap replicates.

### Auditing prompts and information isolation

Prompts are stateless single turns: the system instruction is the Truco
Paulista rules text minus §13 plus the answer format; the user message is the
rendered `TrucoMatch.observation(seat)` plus the exact legal action list. The
soft parser reads the last `Final Answer:` line and accepts canonical Unicode
(`PLAY K♦`), ASCII (`KD`), or words (`K of diamonds`, `Q de espadas`) as long
as it matches exactly one legal action.

Every prompt is checked against `TrucoMatch.hidden_cards(seat)` (after
redacting public table talk and the model's own quoted reply) and raises
`IsolationViolation` if any hidden card leaks. The check runs after the seat's
decision returns, stopping the match before the prompt is logged or the action
applied so no aggregate ever counts a leaking match.
`tests/test_runner_match.py::test_every_prompt_is_information_isolated`
independently replays transcripts against a fresh engine to verify every prompt.

---

## Kaggle Benchmarks

The same round-robin also runs on Kaggle's Model Proxy using its daily quota:

* **Model layer (`kbench_model.py`):** `KbenchModel` (`kind: "kbench"`) wraps
  the Kaggle Model Proxy and reports USD cost and provider in the same shape as
  OpenRouter.
* **Task (`kaggle_task/truco_cheap_rr.py`):** Runs every pairing in `MODELS`
  over `SEEDS` with duplicates. `runner.kbench_task.quick_preflight` drops
  overloaded models (e.g. HTTP 429) with a short probe rather than stalling on
  long retries, and `runner.kbench_task.Budget` caps spend while admitting
  `orig + dup` pairs atomically.
* **Wheel packaging:** Kaggle executes prebuilt wheels from the
  `lfpmb1/truco-eval-wheels` dataset (`kaggle_task/dataset/`). Code changes
  reach Kaggle only after rebuilding wheels (`uv build --wheel` +
  `pip wheel --no-deps` for the pinned `game_arena` commit) and pushing a new
  dataset version.
* **Daily driver (`kaggle_task/daily.py`):** Polls Kaggle status, downloads
  completed runs into `runs/kaggle_cheap_rr_v<N>/`, rebuilds the merged
  leaderboard (`runs/kaggle_cheap_rr_leaderboard.txt` and
  `runs/kaggle_cheap_rr_merged_tournament.json`), retries incomplete seeds via
  a bounded queue, and schedules the next batch once daily quota refills.

```bash
uv run python kaggle_task/daily.py --dry-run  # inspect Kaggle status only
uv run python kaggle_task/daily.py --merge    # rebuild merged leaderboard from local runs/

# Zero-cost local dry run of the Kaggle task (bots in place of proxy models);
# run from a scratch directory because it writes truco_runs/ and *.json locally:
REPO=$PWD; mkdir -p /tmp/truco-kaggle-dry && cd /tmp/truco-kaggle-dry && \
  TRUCO_DRY_RUN=1 uv run --project "$REPO" python "$REPO/kaggle_task/truco_cheap_rr.py"
```

---

## Reproducibility

* Deals for hand *k* are derived strictly from `(seed, k)`, independent of
  earlier play; random fallbacks draw from an independent seed-derived stream.
* `TrucoMatch` is fully deterministic given `(seed, actions)`. Bot-only runs
  produce byte-identical `transcript.jsonl`, `engine_events.jsonl`, and
  `replay.txt`. LLM sampling is non-deterministic even at temperature 0, so
  verify logged matches with `runner.cli replay`.
* Every `match_config`, `summary.json`, and `tournament.json` stamps
  `code_version` (`source_sha256` of packaged modules, Git commit/dirty status,
  and installed package versions).

---

## Engine API (OpenSpiel-flavored)

```python
from truco import TrucoMatch

m = TrucoMatch(seed=0, num_players=4)
while not m.is_terminal():
  seat = m.current_actor()        # includes raise responses and mão de onze deciders
  legal = m.legal_actions(seat)   # exact strings: "PLAY Q♠", "TRUCO", "ACCEPT", "MAO_PLAY", ...
  obs = m.observation(seat)       # only what §12 allows this seat to see
  m.apply_action(seat, legal[0], talk="optional ≤200-char table talk")
print(m.returns(), m.scores, m.serialize_events())
```

`current_actor()` returns `-4` (`TERMINAL_PLAYER`, matching OpenSpiel's
terminal player id) once the match ends. `random_legal_action(seat)` draws from
the seeded fallback stream. Testing hooks: `initial_scores={"A": 11, "B": 6}`
and `scripted_deals=[Deal(...)]`.

---

## Repository layout

```text
pyproject.toml        uv project config, pinned game_arena harness commit, pytest and ruff config
uv.lock               locked dependency graph
truco/                cards.py (ranks, manilhas, strength), match.py (TrucoMatch, tricks, hands)
model_common.py       shared model-layer policy (max_tokens default, retry codes, cost/provider)
openrouter_model.py   OpenRouter chat completions model layer
kbench_model.py       Kaggle Model Proxy model layer
anthropic_model.py    Anthropic Messages API model layer (Claude)
decision_model.py     OpenRouter Decisions API model layer
runner/               rules_text.py, prompts.py, decision_prompts.py, render.py, parsers.py,
                      sampler.py, agents.py, heuristic.py, config.py, match_log.py,
                      match_runner.py, stats.py, ratings.py, tournament.py, replay.py,
                      kbench_task.py, version.py, cli.py
kaggle_task/          truco_cheap_rr.py (Kaggle Benchmarks task), daily.py (automated runner)
tests/                engine, model-layer (mock HTTP/SDK), parser, sampler, orchestrator, CLI tests
docs/                 self-contained HTML snapshots (truco-eval-leaderboard.html, inside-truco-eval.html)
AMBIGUITIES.md        rule edge cases and the exact resolutions implemented
AGENTS.md             contributor & coding-agent guide (invariants, conventions, commands)
```
