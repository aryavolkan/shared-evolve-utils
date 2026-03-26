# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Shared Python utility library for Godot-based evolutionary training projects (used by `evolve` and `chess-evolve`). Manages Godot subprocess launching, W&B experiment tracking, metrics polling, and multi-worker orchestration.

## Tech Stack

- **Language**: Python 3.10+
- **Dependencies**: wandb (experiment tracking), stdlib (subprocess, json, pathlib)

## Build, Test, Lint

```bash
# Lint
ruff check .
ruff format --check .

# Test
python -m pytest tests/ -q
```

No build step — library is imported or symlinked by consuming projects.

## Architecture

Two modules:

### `godot_wandb.py` (low-level training utilities)
- `godot_user_dir()` — platform-aware Godot data directory paths (Darwin/Windows/Linux)
- `write_config()` / `read_metrics()` — JSON config/metrics I/O
- `SweepWorker` — per-worker isolated state for parallel sweeps (unique UUID-based IDs)
- `launch_godot()` — spawn Godot subprocess with config
- `poll_metrics()` — incremental JSONL tailing + W&B logging
- `run_training()` — full training pipeline (config -> launch -> poll -> summarize)
- `create_or_join_sweep()` / `run_sweep_agent()` — W&B sweep management

### `worker_monitor.py` (high-level orchestration)
- `WorkerConfig` — dataclass for per-project settings (paths, W&B config, spawn args)
- `auto_max_workers()` — CPU/memory-aware worker limit
- `monitor_once()` — single monitoring pass with optional auto-spawn
- `spawn_worker()` — nohup background worker spawning
- `build_whatsapp_report()` — NanoClaw IPC status reporting

### Extension points
- `metric_transform` callback for project-specific derived metrics
- `create_sweep_fn` callback for custom sweep creation

## CI

GitHub Actions (`.github/workflows/ci.yml`): ruff check + ruff format + pytest.
