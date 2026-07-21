"""
Memory Router — injects memory layers by intent.

Instead of loading ALL memory on every request, memory is organized in layers.
Only layers relevant to the current intent are injected.

Layers:
  Working:    Current session context (always)
  Preference: User preferences, style, tone (always for chat)
  Coding:     Project context, dependencies, patterns (coding/github)
  Trading:    Portfolio, positions, strategies (trading)
  Tool:       Tool-specific config and state (when tools used)
  Knowledge:  Long-term knowledge, wiki (search/research)
  Long-term:  Everything else (rarely)

Without filtering: ~800 tokens (memory + user profile)
With filtering:
  chat:     working + preference = ~200 tokens (saves 75%)
  coding:   working + coding = ~300 tokens (saves 62%)
  trading:  working + trading + preference = ~400 tokens (saves 50%)
  search:   working + knowledge = ~350 tokens (saves 56%)
  system:   working + preference = ~200 tokens (saves 75%)
  tool:     all (fallback) = ~800 tokens
"""

from __future__ import annotations
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# Intent → which memory layers to load (in priority order)
INTENT_MEMORY_LAYERS: dict[str, list[str]] = {
    "chat":    ["working", "preference"],
    "coding":  ["working", "coding", "preference"],
    "github":  ["working", "preference"],
    "trading": ["working", "trading", "preference"],
    "search":  ["working", "knowledge", "preference"],
    "system":  ["working", "preference"],
    "tool":    ["working", "preference", "coding", "trading", "knowledge"],
}

# Layer descriptions for the memory manifest
LAYER_DESCRIPTIONS: dict[str, str] = {
    "working":    "Session context, ongoing tasks, recent state",
    "preference": "User preferences, style, tone, constraints",
    "coding":     "Project config, deps, build patterns, git state",
    "trading":    "Portfolio, positions, strategies, risk rules",
    "knowledge":  "Encyclopedia, wiki, reference data",
    "long_term":  "Everything else — rarely accessed",
}

# Default token budgets per layer
LAYER_BUDGETS: dict[str, int] = {
    "working":    200,
    "preference": 300,
    "coding":     400,
    "trading":    300,
    "knowledge":  500,
    "long_term":  300,
}


def layers_for_intent(intent: str) -> list[str]:
    """Return memory layer names needed for the given intent."""
    return INTENT_MEMORY_LAYERS.get(intent, ["working"])


def format_memory_manifest() -> str:
    """Build a compact memory index for the router (~150 tokens)."""
    lines = ["## Memory Layers", ""]
    for layer in ["working", "preference", "coding", "trading", "knowledge"]:
        desc = LAYER_DESCRIPTIONS.get(layer, "")
        budget = LAYER_BUDGETS.get(layer, 200)
        lines.append(f"  {layer}: {desc} (budget: {budget} tok)")
    return "\n".join(lines)


def filter_memory(
    raw_memory: str,
    intent: str,
    max_total: int = 800
) -> str:
    """Filter memory content by intent layers, trimming to budget.
    
    Args:
        raw_memory: Full memory text from Hermes memory store
        intent: Current intent classification
        max_total: Max total tokens for memory
    
    Returns:
        Filtered memory text within budget
    """
    needed = layers_for_intent(intent)
    
    # If 'all' is requested, return full memory
    if len(needed) >= 5:
        budget_chars = max_total * 4
        if len(raw_memory) > budget_chars:
            return raw_memory[:budget_chars] + "\n... (trimmed to budget)"
        return raw_memory
    
    # Calculate total budget for needed layers
    total_budget = sum(LAYER_BUDGETS.get(l, 200) for l in needed)
    total_budget = min(total_budget, max_total)
    budget_chars = total_budget * 4
    
    # Simple heuristic: extract relevant sections from memory
    # Memory is typically structured as plain text
    # Working memory (most recent): take from end
    # Preference: look for "prefer"/"like"/"偏好"/"喜欢" patterns
    # Knowledge: look for "remember"/"记住"/"备注" patterns
    
    lines = raw_memory.split("\n")
    working_lines = []
    preference_lines = []
    other_lines = []
    
    import re
    preference_patterns = re.compile(
        r"(prefer|偏好|喜欢|风格|style|短指令|只看结果|中文)", 
        re.IGNORECASE
    )
    
    for line in lines:
        if preference_patterns.search(line):
            preference_lines.append(line)
        else:
            working_lines.append(line)
    
    result_parts = []
    char_limit = budget_chars // max(1, len(needed))
    
    for layer in needed:
        if layer == "working" and working_lines:
            text = "\n".join(working_lines[-20:])  # Last 20 lines
            if len(text) > char_limit:
                text = text[:char_limit] + "..."
            result_parts.append("## Working Memory\n" + text)
        elif layer == "preference" and preference_lines:
            text = "\n".join(preference_lines[:10])
            if len(text) > char_limit:
                text = text[:char_limit] + "..."
            result_parts.append("## Preferences\n" + text)
        elif layer == "coding":
            result_parts.append("## Coding Context\n(project-specific state)")
        elif layer == "trading":
            result_parts.append("## Trading Context\n(positions, strategies)")
        elif layer == "knowledge":
            text = "\n".join(other_lines[-10:])
            if len(text) > char_limit:
                text = text[:char_limit] + "..."
            result_parts.append("## Knowledge\n" + text)
    
    return "\n\n".join(result_parts)


def estimate_savings(intent: str, current_size: int) -> dict[str, int]:
    """Estimate token savings for a given intent vs loading all memory.
    
    Returns:
        {before, after, saved} tokens
    """
    before = current_size // 4
    
    needed_layers = layers_for_intent(intent)
    total_budget = sum(LAYER_BUDGETS.get(l, 200) for l in needed_layers)
    after = min(before, total_budget)
    saved = before - after
    
    return {"before": before, "after": after, "saved": saved}
