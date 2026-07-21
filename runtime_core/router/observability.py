"""
Observability — prints a per-request summary panel with intent, complexity, policy, compiler stats, and LLM usage.

Example output:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 Intent         coding (0.98)
 Complexity     0.73
 Conversation   LOCKED (12)
 Policy
   Budget       7600
   History      4
   Memory       full
   Tools        File + Terminal
 Compiler
   Before       11820
   After        7310
   Saved        4510 (38%)
 LLM
   Tool Calls   2
   Retry        0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

LINE = "━" * 37


def render_panel(
    intent: str = "",
    confidence: float = 0.0,
    complexity: float = 0.0,
    locked: bool = False,
    lock_turns: int = 0,
    policy: dict = None,
    compiler_before: int = 0,
    compiler_after: int = 0,
    tool_calls: int = 0,
    retries: int = 0,
) -> str:
    """Build a per-request observability panel."""
    if policy is None:
        policy = {}
    
    lines = [LINE]
    
    # Intent line
    conf_pct = int(confidence * 100)
    lock_str = " LOCKED (%d)" % lock_turns if locked else ""
    lines.append(" %-15s %s%s" % ("Intent", intent, lock_str))
    lines.append(" %-15s %d%%" % ("Confidence", conf_pct))
    lines.append(" %-15s %.2f" % ("Complexity", complexity))
    
    # Policy
    lines.append(" Policy")
    lines.append("   %-12s %s" % ("Budget", policy.get("budget", "?")))
    lines.append("   %-12s %s" % ("History", policy.get("history", "?")))
    lines.append("   %-12s %s" % ("Memory", policy.get("memory", "?")))
    tools_val = policy.get("tools", "?")
    lines.append("   %-12s %s" % ("Tools", tools_val))
    
    # Compiler
    if compiler_after > 0:
        saved = compiler_before - compiler_after
        saved_pct = int(saved / compiler_before * 100) if compiler_before > 0 else 0
        lines.append(" Compiler")
        lines.append("   %-12s %d" % ("Before", compiler_before))
        lines.append("   %-12s %d" % ("After", compiler_after))
        lines.append("   %-12s %d (%d%%)" % ("Saved", saved, saved_pct))
    
    # LLM
    lines.append(" LLM")
    lines.append("   %-12s %d" % ("Tool Calls", tool_calls))
    lines.append("   %-12s %d" % ("Retry", retries))
    
    lines.append(LINE)
    return "\n".join(lines)
