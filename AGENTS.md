# AI Agent Development Guide

This file provides guidance to AI agents working with code in this repository.
It covers tooling, conventions, and workflows needed to contribute effectively.

## How to use this document

### When to read this file

- First time working on this repository
- Before making any code changes or commits
- When unsure about code conventions or tooling

## AI Skills

This project uses Claude Skills. Use the `skill` tool to load `write-code`, `write-docstrings`, `write-tests`, `write-method-docs`, and `cleanup-code` for detailed instructions on conventions, formatting, tests, and git workflows. Do not make code changes without consulting the relevant skills.

## When in doubt

- Check the skills loaded via the `skill` tool
- Run individual tools to identify issues
- Ask user for clarification on ambiguous requirements

## Repository overview

Purpose: train and benchmark graph-free transformer MLIPs with sparse per-atom mixture-of-experts
feed-forward layers (see README.md)

Structure:

- `sparse_moe_mlip/` - source code (this is a flat layout)
- `tests/` - test suite
- `.github/workflows/` - CI/CD (test)
- `.claude/skills/` - coding conventions
- `configs/` - one YAML file per training run
- `scripts/slurm/` - self-resubmitting job scripts for MIT Engaging and the AMD HPC Fund cluster

Python Version: >=3.12

Key configuration files:

- `pyproject.toml` - project metadata, dependencies, all tool configuration (ruff, pytest, coverage)
- `prek.toml` - Prek hook configuration
- `.editorconfig` - editor formatting settings

## Claude Code integration

### Auto-formatting hooks

Claude is configured with PostToolUse hooks that run automatically after Edit or Write operations:

1. `pixi run fmt` - Formats all code
2. `pixi run lint` - Applies auto-fixable linting corrections

File edits trigger automatic formatting — no manual `pixi run fmt` needed. Pre-commit checks still run on commit.

Project defaults live in `.claude/settings.json` (tracked by git); machine-specific overrides
belong in `.claude/settings.local.json` (gitignored).
