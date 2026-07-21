"""
Prompt Profiler — tracks token usage per component and generates reports.

Every request, the profiler records:
  - system: system prompt size
  - history: conversation history
  - memory: memory/user profile
  - skills: skill descriptions
  - tools: tool schemas
  - mcp: MCP server schemas
  - planner: planning/thought tokens (if applicable)
  - reflection: reflection tokens
  - router: router overhead (if applicable)

Reports can be generated in text or ASCII bar-chart format.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class ProfileEntry:
    """A single profile measurement."""
    timestamp: float
    intent: str
    components: dict[str, int]  # component → tokens
    total: int
    saved: int  # tokens saved vs baseline


class PromptProfiler:
    """Tracks token usage per component over time."""
    
    BASELINE_FULL = 16000  # Estimated baseline: everything loaded
    
    def __init__(self, max_entries: int = 100):
        self.entries: list[ProfileEntry] = []
        self.max_entries = max_entries
        self._current: dict[str, int] = {}
    
    def record_component(self, name: str, tokens: int) -> None:
        """Record token usage for a component."""
        self._current[name] = tokens
    
    def snapshot(self, intent: str) -> ProfileEntry:
        """Take a snapshot of current measurements and reset."""
        total = sum(self._current.values())
        saved = self.BASELINE_FULL - total
        
        entry = ProfileEntry(
            timestamp=time.time(),
            intent=intent,
            components=dict(self._current),
            total=total,
            saved=saved,
        )
        
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries.pop(0)
        
        self._current = {}
        return entry
    
    def last_report(self) -> Optional[str]:
        """Generate a text report for the last entry."""
        if not self.entries:
            return None
        return self._format_report(self.entries[-1])
    
    def summary(self, n: int = 10) -> str:
        """Generate a summary of the last N entries."""
        recent = self.entries[-n:]
        if not recent:
            return "No profile data."
        
        lines = [
            "=== Prompt Profiler Summary (last %d requests) ===" % len(recent),
            "",
        ]
        
        avg_total = sum(e.total for e in recent) / len(recent)
        avg_saved = sum(e.saved for e in recent) / len(recent)
        lines.append("Average per request:")
        lines.append("  Total: %d tokens" % int(avg_total))
        lines.append("  Saved: %d tokens (%.0f%% vs baseline %d)" % (
            int(avg_saved), avg_saved / self.BASELINE_FULL * 100, self.BASELINE_FULL
        ))
        lines.append("")
        
        # Component averages
        comps: dict[str, list[int]] = {}
        for e in recent:
            for name, val in e.components.items():
                comps.setdefault(name, []).append(val)
        
        lines.append("Components:")
        for name in sorted(comps.keys()):
            vals = comps[name]
            avg = sum(vals) / len(vals)
            pct = avg / avg_total * 100 if avg_total > 0 else 0
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            lines.append("  %-12s %5d tok %5.0f%% %s" % (name, int(avg), pct, bar))
        
        return "\n".join(lines)
    
    def _format_report(self, entry: ProfileEntry) -> str:
        """Format a single profile entry as a text report."""
        lines = [
            "=== Prompt Profile ===",
            "  Intent: %s" % entry.intent,
            "  Total:  %d tokens" % entry.total,
            "  Saved:  %d tokens (%.0f%% reduction)" % (
                entry.saved, entry.saved / self.BASELINE_FULL * 100
            ),
            "",
            "  Components:",
        ]
        
        for name, val in sorted(entry.components.items(), key=lambda x: -x[1]):
            pct = val / entry.total * 100 if entry.total > 0 else 0
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            lines.append("    %-12s %5d tok %5.0f%% %s" % (name, val, pct, bar))
        
        return "\n".join(lines)
    
    @staticmethod
    def estimate_string_tokens(text: str) -> int:
        """Estimate tokens for a string (rough: chars / 4)."""
        return len(text) // 4 + 1
