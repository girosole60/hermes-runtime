"""
Context Compiler — compiles prompt components into a budget-constrained final prompt.

Architecture:
  ContextIR → Optimizer → Compiler

  1. ContextIR: intermediate representation (what's needed)
  2. Optimizer: applies policy + budget constraints (trims oversize)
  3. Compiler: renders final prompt string (no logic)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable
import hashlib
import logging

logger = logging.getLogger(__name__)

# Budgets per component
DEFAULT_BUDGETS = {
    "system": 2000,
    "history": 2000,
    "memory": 800,
    "skills": 600,
    "tools": 1500,
    "mcp": 1000,
    "route": 250,
}

TOTAL_BUDGET = 8000

# Compile cache
_COMPILE_CACHE: dict[str, str] = {}
_COMPILE_CACHE_MAX = 50


@dataclass
class ContextIR:
    """Intermediate Representation — what the prompt needs."""
    system: str = ""
    history: list[str] = field(default_factory=list)
    memory: str = ""
    skills_manifest: str = ""
    skill_bodies: dict[str, str] = field(default_factory=dict)
    tool_schemas: dict[str, str] = field(default_factory=dict)
    mcp_schemas: dict[str, str] = field(default_factory=dict)
    intent: str = "chat"
    categories: list[str] = field(default_factory=list)
    budget: int = TOTAL_BUDGET
    budgets: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_BUDGETS))
    # Policy overrides
    policy_history: int = 6
    policy_memory: str = "light"
    policy_tools: str = "filtered"


@dataclass
class BudgetReport:
    components: dict[str, int] = field(default_factory=dict)
    total: int = 0
    budget: int = TOTAL_BUDGET
    optimized: list[str] = field(default_factory=list)

    def __str__(self):
        lines = ["=== Context Budget Report ==="]
        lines.append("  Budget: %d tokens" % self.budget)
        lines.append("  Used:   %d tokens" % self.total)
        for name, used in sorted(self.components.items(), key=lambda x: -x[1]):
            pct = (used / self.budget * 100) if self.budget > 0 else 0
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            lines.append("  %-12s %5d tok %5.0f%% %s" % (name, used, pct, bar))
        if self.optimized:
            lines.append("\n  Optimizations:")
            for o in self.optimized:
                lines.append("    - " + o)
        return "\n".join(lines)


class ContextOptimizer:
    """Applies policy + budget trimming to ContextIR.
    
    Returns optimized ContextIR.
    """

    def __init__(self, ir: ContextIR):
        self.ir = ir
        self.optimizations: list[str] = []

    def optimize(self) -> ContextIR:
        """Apply all optimization passes to the IR."""
        ir = self.ir
        
        # Pass 1: Trim history by policy
        if ir.policy_history < 999 and len(ir.history) > ir.policy_history:
            ir.history = ir.history[-ir.policy_history:]
            self.optimizations.append(
                "history: %d → %d turns" % (
                    len(ir.history) + ir.policy_history, len(ir.history)
                ) if False else
                "history: %d turns" % len(ir.history)
            )
        
        # Pass 2: Apply memory policy
        if ir.policy_memory == "none":
            ir.memory = ""
            self.optimizations.append("memory: removed (policy=none)")
        elif ir.policy_memory == "light" and ir.memory:
            # Keep only first 200 chars of memory
            if len(ir.memory) > 200:
                ir.memory = ir.memory[:200] + "..."
                self.optimizations.append("memory: trimmed to 200 chars")
        
        # Pass 3: Apply tools policy
        if ir.policy_tools == "none":
            ir.tool_schemas = {}
            ir.mcp_schemas = {}
            self.optimizations.append("tools: removed (policy=none)")
        
        # Pass 4: Budget trim — if total exceeds budget, trim largest components
        total = self._estimate_tokens(ir)
        if total > ir.budget:
            ir = self._budget_trim(ir, total)
        
        return ir

    def _estimate_tokens(self, ir: ContextIR) -> int:
        t = 0
        t += len(ir.system) // 4 + 1
        t += sum(len(m) // 4 + 1 for m in ir.history)
        t += len(ir.memory) // 4 + 1
        t += len(ir.skills_manifest) // 4 + 1
        t += sum(len(s) // 4 for s in ir.tool_schemas.values())
        t += sum(len(s) // 4 for s in ir.mcp_schemas.values())
        return t

    def _budget_trim(self, ir: ContextIR, total: int) -> ContextIR:
        """Trim largest components until under budget."""
        excess = total - ir.budget
        if excess <= 0:
            return ir
        
        # Order components by size
        components = [
            ("skills", len(ir.skills_manifest) // 4 + 1,
             lambda: setattr(ir, 'skills_manifest', '')),
            ("tools", sum(len(s) // 4 for s in ir.tool_schemas.values()),
             lambda: ir.tool_schemas.clear()),
            ("mcp", sum(len(s) // 4 for s in ir.mcp_schemas.values()),
             lambda: ir.mcp_schemas.clear()),
            ("history", sum(len(m) // 4 + 1 for m in ir.history),
             lambda: setattr(ir, 'history', ir.history[-3:])),
            ("memory", len(ir.memory) // 4 + 1,
             lambda: setattr(ir, 'memory', '')),
        ]
        components.sort(key=lambda x: -x[1])
        
        for name, size, trim_fn in components:
            if excess <= 0:
                break
            if size > 0:
                trim_fn()
                self.optimizations.append("budget trim: removed %s (%d tok)" % (name, size))
                excess -= size
        
        return ir


class ContextCompiler:
    """Compiles prompt components into a budget-constrained final prompt.
    
    Usage:
        compiler = ContextCompiler()
        compiler.add_system("...")
        compiler.set_intent("chat", [])
        prompt = compiler.compile()
    """
    
    def __init__(self, budgets: Optional[dict[str, int]] = None):
        self.ir = ContextIR()
        self.budgets = budgets or dict(DEFAULT_BUDGETS)
        self.ir.budgets = self.budgets
        self._profiler = None
    
    def add_system(self, text: str):
        self.ir.system = text
    
    def add_history(self, messages: list[str]):
        self.ir.history = messages
    
    def add_memory(self, text: str):
        self.ir.memory = text
    
    def add_skill_manifest(self, manifest: str):
        self.ir.skills_manifest = manifest
    
    def add_skill_body(self, name: str, body: str):
        self.ir.skill_bodies[name] = body
    
    def add_tool_schema(self, name: str, schema: str):
        self.ir.tool_schemas[name] = schema
    
    def add_mcp_schema(self, server: str, schema: str):
        self.ir.mcp_schemas[server] = schema
    
    def set_profiler(self, profiler):
        self._profiler = profiler
    
    def set_intent(self, intent: str, categories: list[str]):
        self.ir.intent = intent
        self.ir.categories = categories
        
        # Apply policy from intent
        from router.intent import RouterPolicy
        policy = RouterPolicy.for_intent(intent)
        self.ir.policy_history = policy.history
        self.ir.policy_memory = policy.memory
        self.ir.policy_tools = policy.tools
        self.ir.budget = policy.budget
    
    def set_policy(self, memory: str = "light", tools: str = "filtered",
                   history: int = 6, budget: int = 8000):
        """Override policy (called from Intent Router with LLM policy)."""
        self.ir.policy_memory = memory
        self.ir.policy_tools = tools
        self.ir.policy_history = history
        self.ir.budget = budget
    
    def compile(self) -> str:
        """Compile IR → Optimizer → Render."""
        # 1: Optimize
        optimizer = ContextOptimizer(self.ir)
        optimized = optimizer.optimize()
        
        # 2: Render
        parts = []
        
        # Intent hint
        parts.insert(0, "<!-- intent: %s, cats: %s -->" % (
            optimized.intent, ",".join(optimized.categories) or "all"))
        
        # System
        parts.append(optimized.system)
        
        # Skills (if not chat or skills explicitly requested)
        if optimized.intent != "chat" and optimized.skills_manifest:
            skill_budget = optimized.budgets.get("skills", 600)
            if optimized.categories and "all" not in optimized.categories:
                filtered = []
                in_cat = False
                for line in optimized.skills_manifest.split("\n"):
                    if line.startswith("  ") and not line.startswith("    "):
                        cat_name = line.split(":")[0].split()[-1]
                        in_cat = cat_name in optimized.categories
                        if in_cat:
                            filtered.append(line)
                    elif in_cat:
                        filtered.append(line)
                skill_section = ["## Skills"] + filtered
            else:
                skill_section = ["## Skills", "", optimized.skills_manifest]
            
            skill_text = "\n".join(skill_section)
            if len(skill_text) > skill_budget * 4:
                skill_text = skill_text[:skill_budget * 4] + "\n... (trimmed)"
            parts.append(skill_text)
        
        # Memory (policy-aware)
        if optimized.memory and optimized.policy_memory != "none":
            parts.append("## Context\n" + optimized.memory)
        
        # Tools (policy-aware)
        if optimized.policy_tools != "none" and optimized.tool_schemas:
            tool_budget = optimized.budgets.get("tools", 1500)
            tool_lines = ["## Tools"]
            used = 0
            for name, schema in optimized.tool_schemas.items():
                cost = len(schema) // 4 + 1
                if used + cost <= tool_budget:
                    tool_lines.append("### " + name + "\n" + schema)
                    used += cost
            parts.append("\n".join(tool_lines))
        
        # History (policy-aware)
        if optimized.history and optimized.policy_history > 0:
            max_turns = optimized.policy_history
            recent = optimized.history[-max_turns:]
            parts.append("## History\n" + "\n".join(recent))
        
        # 2: Render — check compile cache
        cache_key = self._cache_key(optimized)
        built = _COMPILE_CACHE.get(cache_key)
        if built is None:
            built = "\n\n".join(parts)
            _COMPILE_CACHE[cache_key] = built
            if len(_COMPILE_CACHE) > _COMPILE_CACHE_MAX:
                oldest = next(iter(_COMPILE_CACHE))
                del _COMPILE_CACHE[oldest]
        
        # Build CompilerFeedback
        feedback = {
            "system_tokens": len(optimized.system) // 4 + 1,
            "history_tokens": sum(len(m) // 4 + 1 for m in optimized.history),
            "memory_tokens": len(optimized.memory) // 4 + 1,
            "skills_tokens": len(optimized.skills_manifest) // 4 + 1,
            "tools_tokens": sum(len(s) // 4 for s in optimized.tool_schemas.values()),
            "total_tokens": len(built) // 4 + 1,
            "budget": optimized.budget,
        }
        self._last_feedback = feedback
        
        # Record profiler
        if self._profiler:
            for name, text in [
                ("system", optimized.system),
                ("history", "\n".join(optimized.history)),
                ("memory", optimized.memory),
                ("skills", optimized.skills_manifest),
                ("tools", str(optimized.tool_schemas)),
            ]:
                if text:
                    self._profiler.record_component(name, len(text) // 4 + 1)
            self._profiler.record_component("intent", 30)
        
        return built
    
    def get_last_feedback(self) -> Optional[dict]:
        """Return Compiler feedback for Adaptive Policy Engine."""
        return getattr(self, '_last_feedback', None)
    
    def _cache_key(self, ir) -> str:
        """Generate cache key from IR contents for compile cache."""
        h = hashlib.md5()
        h.update(ir.system.encode())
        h.update(ir.skills_manifest.encode())
        h.update(ir.memory.encode())
        h.update(str(ir.history[-5:] if ir.history else []).encode())
        h.update(str(sorted(ir.tool_schemas.keys())).encode())
        h.update(ir.intent.encode())
        h.update(str(ir.budget).encode())
        return h.hexdigest()[:16]
    
    def get_budget_report(self) -> BudgetReport:
        """Return budget report with optimization notes."""
        report = BudgetReport(budget=self.ir.budget)
        
        if self.ir.system:
            report.components["system"] = len(self.ir.system) // 4
        if self.ir.history:
            report.components["history"] = sum(len(m) // 4 + 1 for m in self.ir.history)
        if self.ir.memory:
            report.components["memory"] = len(self.ir.memory) // 4
        if self.ir.skills_manifest:
            report.components["skills"] = len(self.ir.skills_manifest) // 4
        if self.ir.tool_schemas:
            report.components["tools"] = sum(len(s) // 4 for s in self.ir.tool_schemas.values())
        if self.ir.mcp_schemas:
            report.components["mcp"] = sum(len(s) // 4 for s in self.ir.mcp_schemas.values())
        
        report.total = sum(v for k, v in report.components.items() if not k.startswith("_"))
        return report
