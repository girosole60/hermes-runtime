"""
Hermes Runtime — Agent Runtime Middleware

A pluggable runtime layer that sits between any AI agent (Hermes, Claude Code,
OpenHands, Codex) and the LLM, providing:

  - Intent Router (RuleChain → LLM fallback)
  - Adaptive Policy Engine (score-based budget management)
  - Context Compiler + Optimizer (multi-pass prompt assembly)
  - Request Planner (capability-based execution DAG)
  - Metrics Store (SQLite-backed usage telemetry)
  - Runtime Health Score (single-number quality metric)
  - Auto Tuning (historical data → policy refinement)
  - Complexity Estimator (text + fanout + external resources)
  - Tool Registry (capability-grouped tool management)
  - Memory Router (layer-based memory injection)
  - Observability Panel (per-request breakdown)
"""

from __future__ import annotations

__version__ = "0.1.0"
__author__ = "girosole60"
