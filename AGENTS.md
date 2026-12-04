# truco-eval

- Use `uv run` (`uv run pytest`, `uv run ruff check .`); do not run `ruff format`.
- Automated checks (`pyproject.toml`, `tests/test_repo_conventions.py`) enforce style, layer boundaries, and benchmark-version golden hashes.
- Never delete, move, or modify `runs/` (paid data; `runs/kaggle_*` is managed by launchd `com.lfpmb.truco-kaggle-daily`).
- Ask before paid API runs (OpenRouter, Anthropic, OpenAI, DeepSeek, Kimi, Kaggle push/`daily.py`) or git commit/push/dataset upload.
- Kaggle runs wheels from `lfpmb1/truco-eval-wheels`, not this tree; edit `kaggle_task/truco_cheap_rr.py`, not rendered copies.
