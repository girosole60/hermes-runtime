"""
Complexity Estimator — estimates request complexity from input and predicted tool count.

Factors:
  - Text length (chars)
  - Code blocks (```)
  - URLs
  - File paths
  - Shell commands
  - Predicted tool fanout (how many tools the request likely needs)
"""

from __future__ import annotations
import re
import math


class ComplexityEstimator:
    """Estimates how complex a user request is."""

    _CODE_BLOCK_RE = re.compile(r"```")
    _URL_RE = re.compile(r"https?://\S+")
    _PATH_RE = re.compile(r"(?:^|\s)(~/|/[\w/]+|\.[\w/]+)")
    _SHELL_RE = re.compile(r"(?:^|\s)(brew|pip|npm|pnpm|cargo|docker|git|make)\s")

    # Patterns that suggest multi-tool workflows
    _MULTI_TOOL_RE = re.compile(
        r"(并且|然后|再|同时|and then|then|also|plus|plus\s+send|之后)"
    )
    _TOOL_VERBS = re.compile(
        r"(提交|发|发到|生成|画|编译|部署|commit|push|deploy|send|"
        r"email|slack|merge|release|publish|deploy|build)"
    )

    @classmethod
    def estimate(cls, text: str, conversation_length: int = 0) -> float:
        """Return complexity score 0.0–1.0."""
        if not text:
            return 0.0
        
        score = 0.0
        
        # Text length (0 → 0, 500 chars → 0.3, 5000+ chars → 0.8)
        length_factor = min(len(text) / 5000, 1.0) * 0.3
        score += length_factor
        
        # Code blocks (0 → 0, 3+ → 0.2)
        code_blocks = len(cls._CODE_BLOCK_RE.findall(text)) // 2
        score += min(code_blocks / 3, 1.0) * 0.15
        
        # URLs (0 → 0, 5+ → 0.1)
        urls = len(cls._URL_RE.findall(text))
        score += min(urls / 5, 1.0) * 0.1
        
        # File paths (0 → 0, 3+ → 0.1)
        paths = len(cls._PATH_RE.findall(text))
        score += min(paths / 3, 1.0) * 0.1
        
        # Shell commands
        shells = len(cls._SHELL_RE.findall(text.lower()))
        score += min(shells / 3, 1.0) * 0.05
        
        # Tool fanout: multi-step requests (and then, also, then send)
        fanout = min(cls._estimate_tool_fanout(text) / 4, 1.0) * 0.2
        score += fanout
        
        # Conversation length (deep context = more complex)
        score += min(conversation_length / 20, 1.0) * 0.1
        
        return min(score, 1.0)
    
    @classmethod
    def _estimate_tool_fanout(cls, text: str) -> int:
        """Predict how many tools this request will need."""
        count = 1  # At least 1
        
        # Multi-step connectors
        count += len(cls._MULTI_TOOL_RE.findall(text))
        
        # Tool verbs
        count += len(cls._TOOL_VERBS.findall(text.lower()))
        
        return count
    
    @classmethod
    def budget_from_complexity(cls, complexity: float, base_budget: int) -> int:
        """Scale budget by complexity."""
        if complexity <= 0.05:
            return max(800, base_budget // 4)
        scale = 0.3 + 1.5 * complexity
        return int(base_budget * scale)

    @classmethod
    def history_from_complexity(cls, complexity: float) -> int:
        if complexity < 0.1: return 2
        if complexity < 0.4: return 4
        if complexity < 0.7: return 6
        return 10
    
    @classmethod
    def memory_from_complexity(cls, complexity: float) -> str:
        if complexity < 0.1: return "none"
        if complexity < 0.3: return "light"
        return "full"

    @classmethod
    def tools_from_complexity(cls, complexity: float) -> str:
        if complexity < 0.1: return "none"
        if complexity < 0.5: return "filtered"
        return "all"
